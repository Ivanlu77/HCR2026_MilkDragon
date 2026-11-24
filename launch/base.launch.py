"""
Start the robot description, the omni drive, and the odometry EKF.

This is the hardware half of the navigation stack and is included by
both ``mapping.launch.py`` and ``navigation.launch.py``. It owns the
``odom -> base_link`` transform through ``robot_localization``, so
nothing else may publish it.

The drive node runs under the workspace venv Python because the Feetech
``scservo_sdk`` is installed there, not in the ROS system Python.
"""

import os
from pathlib import Path
import signal
from typing import List
from uuid import uuid4

from ament_index_python.packages import (
    get_package_prefix,
    get_package_share_directory,
)
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    OpaqueFunction,
    RegisterEventHandler,
)
from launch.conditions import IfCondition
from launch.event_handlers import OnShutdown
from launch.substitutions import (
    Command,
    LaunchConfiguration,
    PathJoinSubstitution,
    PythonExpression,
)
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


# odom:=<mode> -> the EKF file that fuses those sources. The mice and wheel
# nodes run in every mode (so RViz can show each one's own track); the mode
# only decides what the filter listens to.
ODOM_MODES = {
    'mice': 'ekf_mice.yaml',                    # two floor mice
    'mouse_compass': 'ekf_mouse_compass.yaml',  # centre mouse + phone compass
    'mouse_bno': 'ekf_mouse_bno.yaml',          # centre mouse + BNO08x board
    'mouse_wheel': 'ekf_mouse_wheelyaw.yaml',   # centre mouse + wheel yaw
    'wheel': 'ekf_wheel.yaml',                  # wheel encoders
    'wheel_gyro': 'ekf_wheel_gyro.yaml',        # wheels + OAK-D gyro
    'wheel_bno': 'ekf_wheel_bno.yaml',          # wheels + BNO08x board
    'fused': 'ekf.yaml',                        # all of them
}
# Modes whose filter needs the phone compass node.
COMPASS_MODES = ('mouse_compass', 'fused')
# Modes whose filter needs the BNO08x board's node.
BNO_MODES = ('mouse_bno', 'wheel_bno')


def check_odom_mode(context):
    mode = LaunchConfiguration('odom').perform(context)
    if mode not in ODOM_MODES:
        raise RuntimeError(
            f"odom:={mode} is not one of {', '.join(ODOM_MODES)}"
        )
    return []


def generate_launch_description():
    """Declare arguments and start the base, description, and EKF."""
    package_prefix = Path(get_package_prefix('mlkdrg_control'))
    share = Path(get_package_share_directory('mlkdrg_control'))
    # The workspace uses colcon's isolated install layout.
    venv_python = package_prefix.parent.parent / 'venv' / 'bin' / 'python'
    terminal_helper = share / 'scripts' / 'teleop_terminal.sh'
    keyboard_pid_file = Path('/tmp') / f'mlkdrg_keyboard_{uuid4().hex}.pid'

    def stop_keyboard(_context):
        try:
            pid = int(keyboard_pid_file.read_text())
            command = Path(f'/proc/{pid}/cmdline').read_bytes()
            if b'keyboard_teleop' in command:
                os.kill(pid, signal.SIGINT)
        except (FileNotFoundError, PermissionError, ProcessLookupError,
                ValueError):
            pass
        keyboard_pid_file.unlink(missing_ok=True)
        return []

    robot_description = ParameterValue(
        Command([
            'xacro ', str(share / 'urdf' / 'mlkdrg.urdf.xacro'),
            ' base_height:=', LaunchConfiguration('base_height'),
            ' base_radius:=', LaunchConfiguration('base_radius'),
            ' wheel_radius:=', LaunchConfiguration('wheel_radius'),
            ' mast_height:=', LaunchConfiguration('cam_pos_z'),
        ]),
        value_type=str,
    )

    state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[{'robot_description': robot_description}],
    )

    drive = Node(
        package='mlkdrg_control',
        executable='omni_drive',
        prefix=LaunchConfiguration('venv_python'),
        output='screen',
        parameters=[{
            'enable_hardware': ParameterValue(
                LaunchConfiguration('enable_hardware'), value_type=bool
            ),
            'port': LaunchConfiguration('port'),
            'wheel_ids': ParameterValue(
                LaunchConfiguration('wheel_ids'), value_type=List[int]
            ),
            'wheel_signs': ParameterValue(
                LaunchConfiguration('wheel_signs'), value_type=List[int]
            ),
            'encoder_signs': ParameterValue(
                LaunchConfiguration('encoder_signs'), value_type=List[int]
            ),
            'wheel_radius': ParameterValue(
                LaunchConfiguration('wheel_radius'), value_type=float
            ),
            'base_radius': ParameterValue(
                LaunchConfiguration('base_radius'), value_type=float
            ),
            'max_raw_speed': ParameterValue(
                LaunchConfiguration('max_raw_speed'), value_type=int
            ),
            'control_rate_hz': ParameterValue(
                LaunchConfiguration('control_rate_hz'), value_type=float
            ),
            'odom_source': LaunchConfiguration('odom_source'),
            # Wheel speed error as a fraction of speed (plus a floor at
            # rest). Far above the mouse's 2 %, so the EKF takes
            # translation from the mouse and uses the wheels only while
            # the mouse is silent. See config/ekf.yaml.
            'odom_linear_stddev': 0.5,
            'odom_topic': '/wheel/odom',
            # The EKF owns odom -> base_link; without it the drive does.
            'publish_odom_tf': ParameterValue(
                PythonExpression([
                    'not ', "'", LaunchConfiguration('use_ekf'), "'",
                    ".lower() in ('true', '1')",
                ]),
                value_type=bool,
            ),
        }],
    )

    # Fuses wheel/mouse translation, phone heading and the OAK-D gyro.
    ekf = Node(
        package='robot_localization',
        executable='ekf_node',
        name='ekf_filter_node',
        condition=IfCondition(LaunchConfiguration('use_ekf')),
        output='screen',
        parameters=[PathJoinSubstitution([
            str(share / 'config'),
            # A file named in ekf_config wins over the odom mode's own.
            PythonExpression([
                "'", LaunchConfiguration('ekf_config'), "' or ",
                repr(ODOM_MODES), "['", LaunchConfiguration('odom'), "']",
            ]),
        ])],
        remappings=[('odometry/filtered', '/odometry/filtered')],
    )

    # Optical floor mice: wheel-slip-free translation and yaw rate for the EKF.
    mouse = Node(
        package='mlkdrg_control',
        executable='mouse_odom',
        condition=IfCondition(LaunchConfiguration('use_mouse')),
        output='screen',
        parameters=[
            str(share / 'config' / 'odometry_sensors.yaml'),
            {'device': LaunchConfiguration('mouse_device'),
             'second_device': LaunchConfiguration('second_mouse_device')},
        ],
    )

    # Phone compass over Wi-Fi: drift-free heading for the EKF.
    compass = Node(
        package='mlkdrg_control',
        executable='phone_compass',
        # auto: only in the odometry modes that fuse the compass.
        condition=IfCondition(PythonExpression([
            "'", LaunchConfiguration('use_compass'),
            "'.lower() in ('true', '1') or ('",
            LaunchConfiguration('use_compass'), "'.lower() == 'auto' and '",
            LaunchConfiguration('odom'), "' in ", repr(COMPASS_MODES), ')',
        ])),
        output='screen',
        parameters=[
            str(share / 'config' / 'odometry_sensors.yaml'),
            {'phone_ip': LaunchConfiguration('phone_ip')},
        ],
    )

    # BNO08x board on a USB ESP32-C3: gyro-fused, drift-free heading.
    bno = Node(
        package='mlkdrg_control',
        executable='esp32_imu',
        # auto: only in the odometry modes that fuse the board.
        condition=IfCondition(PythonExpression([
            "'", LaunchConfiguration('use_bno'),
            "'.lower() in ('true', '1') or ('",
            LaunchConfiguration('use_bno'), "'.lower() == 'auto' and '",
            LaunchConfiguration('odom'), "' in ", repr(BNO_MODES), ')',
        ])),
        output='screen',
        parameters=[str(share / 'config' / 'odometry_sensors.yaml')],
    )

    # One line per odometry source for RViz: where each would put the
    # robot on its own.
    paths = Node(
        package='mlkdrg_control',
        executable='odom_paths',
        condition=IfCondition(LaunchConfiguration('odom_paths')),
        output='screen',
    )

    keyboard = Node(
        # W/S, A/D and Q/E, as the debug console's keyboard drive.
        package='mlkdrg_control',
        executable='keyboard_teleop',
        condition=IfCondition(LaunchConfiguration('teleop')),
        prefix=(
            f'gnome-terminal --wait -- {terminal_helper} '
            f'{keyboard_pid_file}'
        ),
        output='screen',
        parameters=[{
            'speed': ParameterValue(
                LaunchConfiguration('linear_speed'), value_type=float
            ),
            'turn': ParameterValue(
                LaunchConfiguration('angular_speed'), value_type=float
            ),
        }],
        remappings=[('cmd_vel', LaunchConfiguration('teleop_topic'))],
    )

    return LaunchDescription([
        DeclareLaunchArgument('venv_python', default_value=str(venv_python)),
        DeclareLaunchArgument('enable_hardware', default_value='false'),
        DeclareLaunchArgument(
            'port',
            default_value=(
                '/dev/serial/by-id/'
                'usb-1a86_USB_Single_Serial_58CD176774-if00'
            ),
        ),
        # The drive rejects [0, 0, 0] when enable_hardware is true, so the
        # real servo IDs must always be supplied for a live run.
        DeclareLaunchArgument('wheel_ids', default_value='[0, 0, 0]'),
        DeclareLaunchArgument('wheel_signs', default_value='[1, 1, 1]'),
        # 0 means "same direction as the drive sign for that wheel".
        DeclareLaunchArgument('encoder_signs', default_value='[0, 0, 0]'),
        # Tape-measured 2026-11-06: wheels read 1.346 m for 1.30 m.
        DeclareLaunchArgument('wheel_radius', default_value='0.0483'),
        # Measured by the base-odometry branch's spin calibration.
        DeclareLaunchArgument('base_radius', default_value='0.12781'),
        DeclareLaunchArgument('base_height', default_value='0.05'),
        DeclareLaunchArgument('cam_pos_z', default_value='1.0'),
        DeclareLaunchArgument('max_raw_speed', default_value='3000'),
        DeclareLaunchArgument('control_rate_hz', default_value='50.0'),
        DeclareLaunchArgument('odom_source', default_value='encoder'),
        # false: skip robot_localization and let omni_drive publish
        # odom -> base_link from the wheel encoders alone.
        DeclareLaunchArgument('use_ekf', default_value='true'),
        DeclareLaunchArgument('use_mouse', default_value='true'),
        DeclareLaunchArgument(
            'mouse_device',
            # By its USB name, so any port on any computer will do.
            default_value=(
                '/dev/input/by-id/'
                'usb-PixArt_HP_USB_Optical_Mouse-event-mouse'
            ),
        ),
        DeclareLaunchArgument(
            'second_mouse_device',
            # The robot carries one mouse. For the two-mouse modes
            # (odom:=mice or fused) name the second one's device here.
            default_value='',
        ),
        # Which sources the EKF fuses into /odometry/filtered:
        #   mice           the two floor mice
        #   mouse_compass  centre mouse + phone compass
        #   mouse_bno      centre mouse + BNO08x board
        #   mouse_wheel    centre mouse (translation) + wheel yaw rate
        #   wheel          wheel encoders
        #   wheel_gyro     wheel encoders + OAK-D gyro
        #   wheel_bno      wheel encoders + BNO08x board
        #   fused          wheels, mice, gyro and compass together
        # mouse_wheel: the one mouse fitted gives the position, the wheels
        # only the yaw rate (mice needs the second mouse, no longer fitted).
        DeclareLaunchArgument('odom', default_value='mouse_wheel'),
        # Empty: the file of the odom mode. A file name from config/ here
        # replaces it.
        DeclareLaunchArgument('ekf_config', default_value=''),
        # auto: on in the odom modes that fuse the compass.
        DeclareLaunchArgument('use_compass', default_value='auto'),
        # auto: on in the odom modes that fuse the BNO08x board.
        DeclareLaunchArgument('use_bno', default_value='auto'),
        DeclareLaunchArgument('odom_paths', default_value='true'),
        OpaqueFunction(function=check_odom_mode),
        # Empty accepts compass packets from any sender.
        DeclareLaunchArgument('phone_ip', default_value=''),
        DeclareLaunchArgument('teleop', default_value='false'),
        # navigation.launch.py sends the keyboard through twist_mux.
        DeclareLaunchArgument('teleop_topic', default_value='/cmd_vel'),
        DeclareLaunchArgument('linear_speed', default_value='0.15'),
        DeclareLaunchArgument('angular_speed', default_value='0.8'),
        RegisterEventHandler(OnShutdown(
            on_shutdown=[OpaqueFunction(function=stop_keyboard)]
        )),
        state_publisher,
        drive,
        ekf,
        mouse,
        compass,
        bno,
        paths,
        keyboard,
    ])
