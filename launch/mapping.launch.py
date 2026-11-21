"""
Drive the robot manually while RTAB-Map builds the navigation map.

This runs the base (drive + EKF + description) together with the OAK-D
SLAM stack in mapping mode, and opens a keyboard teleop window so the
area can be surveyed. The EKF fuses wheel and mouse translation with
phone compass heading and the OAK-D gyro. A standalone costmap displays
obstacle inflation without starting navigation controllers.

With ``console:=true`` the browser debug console (http://127.0.0.1:8090) starts too: its
"Keyboard drive" switch drives the base with W/S, A/D and Q/E, as an
alternative to the keyboard window. It is off by default;
``teleop:=false`` leaves the keyboard window out.

Use ``navigation.launch.py`` afterwards to localize in the saved map and
drive to a goal.

``map:=<name>`` chooses the map set the survey is saved as (see
``config/map_sets.yaml``). Without it the active set is used.

Every survey starts from nothing: a map the set already has is moved to
``~/HCR_ws/map_sets/.old/<name>_<date>_<time>/`` with its waypoints, and
the map's origin is where the robot stands now. ``fresh:=false`` extends
the set's map instead. The map is saved when the launch is stopped with
Ctrl+C.
"""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from mlkdrg_control import map_sets


def _include(launch_file, arguments, condition=None):
    path = Path(get_package_share_directory('mlkdrg_control')) / 'launch'
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(path / launch_file)),
        launch_arguments=arguments.items(),
        condition=condition,
    )


def generate_launch_description():
    """Start the base with teleop and RTAB-Map in mapping mode."""
    base = _include('base.launch.py', {
        'enable_hardware': LaunchConfiguration('enable_hardware'),
        'port': LaunchConfiguration('port'),
        'wheel_ids': LaunchConfiguration('wheel_ids'),
        'wheel_signs': LaunchConfiguration('wheel_signs'),
        'encoder_signs': LaunchConfiguration('encoder_signs'),
        'wheel_radius': LaunchConfiguration('wheel_radius'),
        'base_radius': LaunchConfiguration('base_radius'),
        'base_height': LaunchConfiguration('base_height'),
        'cam_pos_z': LaunchConfiguration('cam_pos_z'),
        'max_raw_speed': LaunchConfiguration('max_raw_speed'),
        'teleop': LaunchConfiguration('teleop'),
        'use_ekf': LaunchConfiguration('use_ekf'),
        'use_mouse': LaunchConfiguration('use_mouse'),
        'mouse_device': LaunchConfiguration('mouse_device'),
        'second_mouse_device': LaunchConfiguration('second_mouse_device'),
        'use_compass': LaunchConfiguration('use_compass'),
        'use_bno': LaunchConfiguration('use_bno'),
        'odom': LaunchConfiguration('odom'),
        'ekf_config': LaunchConfiguration('ekf_config'),
        'phone_ip': LaunchConfiguration('phone_ip'),
        'linear_speed': LaunchConfiguration('linear_speed'),
        'angular_speed': LaunchConfiguration('angular_speed'),
    })

    slam = _include('oakd_slam.launch.py', {
        'localization': 'false',
        'database_path': LaunchConfiguration('database_path'),
        'odom_source': 'wheel',
        'odom_topic': PythonExpression([
            "'/odometry/filtered' if '", LaunchConfiguration('use_ekf'),
            "'.lower() in ('true', '1') else '/wheel/odom'",
        ]),
        'map_topic': '/map',
        'base_height': LaunchConfiguration('base_height'),
        'cam_pos_x': LaunchConfiguration('cam_pos_x'),
        'cam_pos_y': LaunchConfiguration('cam_pos_y'),
        'cam_pos_z': LaunchConfiguration('cam_pos_z'),
        'cam_pitch': LaunchConfiguration('cam_pitch'),
        'rtabmap_viz': LaunchConfiguration('rtabmap_viz'),
        'rviz': 'false',
    })

    costmap = _include(
        'mapping_costmap.launch.py', {},
        condition=IfCondition(LaunchConfiguration('mapping_costmap')),
    )

    # Map, trajectory, odometry and TF while surveying. Not named 'rviz':
    # that would be overwritten by the include's own rviz:=false argument.
    rviz_config = (
        Path(get_package_share_directory('mlkdrg_control'))
        / 'config' / 'mapping.rviz'
    )
    rviz = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', str(rviz_config)],
        condition=IfCondition(LaunchConfiguration('mapping_rviz')),
        output='log',
    )

    # Device and module status, and driving from the browser.
    console = Node(
        package='mlkdrg_control',
        executable='debug_console',
        condition=IfCondition(LaunchConfiguration('console')),
        output='screen',
        parameters=[{
            'host': LaunchConfiguration('console_host'),
            'port': ParameterValue(
                LaunchConfiguration('console_port'), value_type=int
            ),
            'wheel_port': LaunchConfiguration('port'),
            'mouse_device': LaunchConfiguration('mouse_device'),
            'waypoint_file': LaunchConfiguration('waypoint_file'),
        }],
    )

    return LaunchDescription([
        DeclareLaunchArgument('enable_hardware', default_value='true'),
        DeclareLaunchArgument(
            'port',
            default_value=(
                '/dev/serial/by-id/'
                'usb-1a86_USB_Single_Serial_58CD176774-if00'
            ),
        ),
        DeclareLaunchArgument('wheel_ids', default_value='[7, 8, 9]'),
        DeclareLaunchArgument('wheel_signs', default_value='[1, 1, 1]'),
        DeclareLaunchArgument('encoder_signs', default_value='[0, 0, 0]'),
        # Tape-measured 2026-11-06: wheels read 1.346 m for 1.30 m.
        DeclareLaunchArgument('wheel_radius', default_value='0.0483'),
        # Measured by the base-odometry branch's spin calibration.
        DeclareLaunchArgument('base_radius', default_value='0.12781'),
        DeclareLaunchArgument('base_height', default_value='0.05'),
        DeclareLaunchArgument('max_raw_speed', default_value='2500'),
        DeclareLaunchArgument('cam_pos_x', default_value='0.0'),
        DeclareLaunchArgument('cam_pos_y', default_value='0.0'),
        DeclareLaunchArgument('cam_pos_z', default_value='1.0'),
        DeclareLaunchArgument('cam_pitch', default_value='0.5323'),
        # Which map set to save the survey as; empty: the active one.
        DeclareLaunchArgument('map', default_value=''),
        # true: set the map this set already has aside and start an empty
        # one. false: extend it.
        DeclareLaunchArgument('fresh', default_value='true'),
        # Empty: the set's map.db. A path here overrides the set's.
        DeclareLaunchArgument('database_path', default_value=''),
        DeclareLaunchArgument('teleop', default_value='true'),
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
        # Odometry sources for the EKF: mice, mouse_compass, mouse_bno,
        # mouse_wheel, wheel, wheel_gyro, wheel_bno or fused. See
        # base.launch.py.
        DeclareLaunchArgument('odom', default_value='mouse_compass'),
        DeclareLaunchArgument('ekf_config', default_value=''),
        DeclareLaunchArgument('use_compass', default_value='auto'),
        # The BNO08x board's node; auto: in the odom modes that fuse it.
        DeclareLaunchArgument('use_bno', default_value='auto'),
        # Empty accepts any sender: a phone acting as the Wi-Fi hotspot
        # sends from a different address than its hotspot IP.
        DeclareLaunchArgument('phone_ip', default_value=''),
        # Survey slowly: motion blur and fast turns are what break
        # visual place recognition later.
        DeclareLaunchArgument('linear_speed', default_value='0.12'),
        DeclareLaunchArgument('angular_speed', default_value='0.6'),
        DeclareLaunchArgument('rtabmap_viz', default_value='true'),
        DeclareLaunchArgument('mapping_rviz', default_value='true'),
        DeclareLaunchArgument('mapping_costmap', default_value='true'),
        DeclareLaunchArgument('console', default_value='false'),
        # 0.0.0.0 opens the console to other machines on the network.
        DeclareLaunchArgument('console_host', default_value='127.0.0.1'),
        DeclareLaunchArgument('console_port', default_value='8090'),
        OpaqueFunction(function=map_sets.launch_actions),
        base,
        slam,
        costmap,
        rviz,
        console,
    ])
