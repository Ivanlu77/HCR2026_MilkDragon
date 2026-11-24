"""
Navigate to goals with Nav2, in a saved map or while mapping.

``mapping:=false`` (default) localizes in the saved map;
``mapping:=true`` keeps RTAB-Map building the map while Nav2 drives.
``map:=<name>`` chooses the map set (see ``config/map_sets.yaml``);
without it the active set is used.

Pipeline:

    OAK-D ─┬─> RTAB-Map (localization) ─> /map  and  map -> odom
           └─> /oak/rgbd/points ─> obstacles_detection ─> /obstacles
    mouse ──> /mouse/odom (position) ─┬─> EKF ─> /odometry/filtered,
    wheels ─> /wheel/odom (yaw rate) ─┘          odom -> base_link

    Nav2 ─> cmd_vel_nav ─> velocity_smoother ─> cmd_vel_smoothed
         ─> collision_monitor ─> /cmd_vel_nav_safe ──┐
    keyboard (teleop:=true) ─> /cmd_vel_teleop ──────┴> twist_mux
         ─> /cmd_vel ─> omni_drive      (keyboard has priority)

Nav2 is started through ``navigation_launch.py``, not
``bringup_launch.py``: there is no AMCL and no map_server, because
RTAB-Map already supplies ``/map`` and the ``map -> odom`` correction.
Running nav2's localization half as well would put two publishers on
``map -> odom``.

Motor writes are off by default. Bring the stack up with
``enable_hardware:=false`` first, confirm the plan and ``/cmd_vel`` look
sane, then relaunch with ``enable_hardware:=true``.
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
from mlkdrg_control import map_sets


def _include(package, launch_file, arguments):
    path = Path(get_package_share_directory(package)) / 'launch' / launch_file
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(path)),
        launch_arguments=arguments.items(),
    )


def generate_launch_description():
    """Start the base, SLAM localization, obstacle detection, and Nav2."""
    share = Path(get_package_share_directory('mlkdrg_control'))

    base = _include('mlkdrg_control', 'base.launch.py', {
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
        'teleop_topic': '/cmd_vel_teleop',
        # auto: position always from the floor mouse. In a saved map its
        # heading comes from the wheels' yaw rate (mouse_wheel); while
        # building one, from the phone compass (mouse_compass).
        'odom': PythonExpression([
            "'", LaunchConfiguration('odom'), "' if '",
            LaunchConfiguration('odom'), "' != 'auto' else ('mouse_compass'"
            " if '", LaunchConfiguration('mapping'),
            "'.lower() in ('true', '1') else 'mouse_wheel')",
        ]),
        'ekf_config': LaunchConfiguration('ekf_config'),
        'use_compass': LaunchConfiguration('use_compass'),
        'use_bno': LaunchConfiguration('use_bno'),
        'phone_ip': LaunchConfiguration('phone_ip'),
        'linear_speed': LaunchConfiguration('linear_speed'),
        'angular_speed': LaunchConfiguration('angular_speed'),
    })

    slam = _include('mlkdrg_control', 'oakd_slam.launch.py', {
        'localization': PythonExpression([
            "'false' if '", LaunchConfiguration('mapping'),
            "'.lower() in ('true', '1') else 'true'",
        ]),
        'database_path': LaunchConfiguration('database_path'),
        'odom_source': 'wheel',
        'odom_topic': '/odometry/filtered',
        'map_topic': '/map',
        'base_height': LaunchConfiguration('base_height'),
        'cam_pos_x': LaunchConfiguration('cam_pos_x'),
        'cam_pos_y': LaunchConfiguration('cam_pos_y'),
        'cam_pos_z': LaunchConfiguration('cam_pos_z'),
        'cam_pitch': LaunchConfiguration('cam_pitch'),
        'rtabmap_viz': LaunchConfiguration('rtabmap_viz'),
        'rviz': 'false',
    })

    # Segments the live cloud into ground and obstacles using surface
    # normals. A plain height threshold does not work on a camera pitched
    # 30 degrees down: distant floor would be marked as an obstacle.
    obstacles = Node(
        package='rtabmap_util',
        executable='obstacles_detection',
        name='obstacles_detection',
        output='screen',
        parameters=[{
            # Ground reference. base_footprint is on the floor, so every
            # height below is floor-relative. This node only reads TF.
            'frame_id': 'base_footprint',
            'map_frame_id': 'map',
            'wait_for_transform': 0.2,
            'Grid/Sensor': '0',
            'Grid/NormalsSegmentation': 'true',
            'Grid/MaxGroundAngle': '45',
            'Grid/NormalK': '20',
            'Grid/MaxGroundHeight': '0.06',
            'Grid/MinGroundHeight': '-0.10',
            'Grid/MaxObstacleHeight': '1.60',
            'Grid/RangeMin': '0.3',
            'Grid/RangeMax': '4.0',
            'Grid/CellSize': '0.05',
            # Same stricter noise filter as the SLAM grid.
            'Grid/MinClusterSize': '20',
            'Grid/ClusterRadius': '0.1',
            'Grid/NoiseFilteringRadius': '0.05',
            'Grid/NoiseFilteringMinNeighbors': '8',
            'Grid/FootprintLength': '0.45',
            'Grid/FootprintWidth': '0.45',
            'Grid/FootprintHeight': '1.60',
        }],
        remappings=[
            ('cloud', '/oak/rgbd/points'),
            ('obstacles', '/obstacles'),
            ('ground', '/ground'),
        ],
    )

    # Keyboard (priority) and Nav2 share the wheels through twist_mux.
    mux = Node(
        package='twist_mux',
        executable='twist_mux',
        output='screen',
        parameters=[str(share / 'config' / 'twist_mux.yaml')],
        remappings=[('cmd_vel_out', '/cmd_vel')],
    )

    nav2 = _include('nav2_bringup', 'navigation_launch.py', {
        'use_sim_time': 'false',
        'autostart': 'true',
        'params_file': str(share / 'config' / 'nav2.yaml'),
        'use_composition': 'False',
        'use_respawn': 'False',
    })

    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        # Not named 'rviz': the SLAM include's rviz:=false would override it.
        condition=IfCondition(LaunchConfiguration('nav_rviz')),
        # Live 2D + 3D map, camera, trajectory, Nav2 plan and goal tool.
        arguments=['-d', str(share / 'config' / 'nav_mapping.rviz')],
        output='log',
    )

    return LaunchDescription([
        DeclareLaunchArgument('enable_hardware', default_value='false'),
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
        DeclareLaunchArgument('max_raw_speed', default_value='3000'),
        DeclareLaunchArgument('cam_pos_x', default_value='0.0'),
        DeclareLaunchArgument('cam_pos_y', default_value='0.0'),
        DeclareLaunchArgument('cam_pos_z', default_value='1.0'),
        DeclareLaunchArgument('cam_pitch', default_value='0.5323'),
        # Which map set to navigate in; empty: the active one.
        DeclareLaunchArgument('map', default_value=''),
        # Empty: the set's map.db. A path here overrides the set's.
        DeclareLaunchArgument('database_path', default_value=''),
        # RTAB-Map's own viewer: camera with features, 3D map, loop closures.
        DeclareLaunchArgument('rtabmap_viz', default_value='true'),
        DeclareLaunchArgument('nav_rviz', default_value='true'),
        # true: keep building the map while navigating (no saved map
        # needed); false: localize in the saved database_path map.
        DeclareLaunchArgument('mapping', default_value='false'),
        # With mapping:=true, start an empty map: the set's old one is
        # moved aside. fresh:=false extends it. No effect when localizing.
        DeclareLaunchArgument(
            'fresh', default_value=LaunchConfiguration('mapping')
        ),
        # Keyboard window; keys override Nav2 while pressed.
        DeclareLaunchArgument('teleop', default_value='false'),
        # Odometry sources for the EKF: mice, mouse_compass, mouse_bno,
        # mouse_wheel, wheel, wheel_gyro, wheel_bno or fused (see
        # base.launch.py). auto: wheel,
        # or mouse_compass with mapping:=true.
        DeclareLaunchArgument('odom', default_value='auto'),
        DeclareLaunchArgument('ekf_config', default_value=''),
        DeclareLaunchArgument('use_compass', default_value='auto'),
        # The BNO08x board's node; auto: in the odom modes that fuse it.
        DeclareLaunchArgument('use_bno', default_value='auto'),
        DeclareLaunchArgument('phone_ip', default_value=''),
        DeclareLaunchArgument('linear_speed', default_value='0.06'),
        DeclareLaunchArgument('angular_speed', default_value='0.3'),
        OpaqueFunction(function=map_sets.launch_actions),
        base,
        slam,
        obstacles,
        nav2,
        mux,
        rviz,
    ])
