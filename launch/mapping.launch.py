"""
Drive the robot manually while RTAB-Map builds the navigation map.

This runs the base (drive + EKF + description) together with the OAK-D
SLAM stack in mapping mode, and opens a keyboard teleop window so the
area can be surveyed. The EKF uses mouse translation while connected and
wheel translation otherwise, with phone heading and OAK-D gyro. A costmap
displays
obstacle inflation without starting navigation controllers.

Use ``navigation.launch.py`` afterwards to localize in the saved map and
drive to a goal.
"""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def _include(launch_file, arguments, condition=None):
    path = Path(get_package_share_directory('mlkdrg_control')) / 'launch'
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(path / launch_file)),
        launch_arguments=arguments.items(),
        condition=condition,
    )


def generate_launch_description():
    """Start the base with teleop and RTAB-Map in mapping mode."""
    default_database = str(Path.home() / '.ros' / 'mlkdrg_oakd_map.db')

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
        'use_compass': LaunchConfiguration('use_compass'),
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
        DeclareLaunchArgument('database_path', default_value=default_database),
        DeclareLaunchArgument('teleop', default_value='true'),
        DeclareLaunchArgument('use_ekf', default_value='true'),
        DeclareLaunchArgument('use_mouse', default_value='true'),
        DeclareLaunchArgument(
            'mouse_device',
            default_value=(
                '/dev/input/by-id/'
                'usb-PixArt_HP_USB_Optical_Mouse-event-mouse'
            ),
        ),
        DeclareLaunchArgument('use_compass', default_value='true'),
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
        base,
        slam,
        costmap,
        rviz,
    ])
