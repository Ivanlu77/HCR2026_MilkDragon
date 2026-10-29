"""Map or localize with an OAK-D RGB-D camera and its IMU."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def _include(package, launch_file, arguments):
    path = Path(get_package_share_directory(package)) / 'launch' / launch_file
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(path)),
        launch_arguments=arguments.items(),
    )


def generate_launch_description():
    control_share = Path(get_package_share_directory('mlkdrg_control'))
    default_database = str(Path.home() / '.ros' / 'mlkdrg_oakd_map.db')

    arguments = [
        DeclareLaunchArgument('localization', default_value='false'),
        DeclareLaunchArgument('database_path', default_value=default_database),
        DeclareLaunchArgument('cam_pos_x', default_value='0.0'),
        DeclareLaunchArgument('cam_pos_y', default_value='0.0'),
        DeclareLaunchArgument('cam_pos_z', default_value='1.0'),
        # ROS pitch is radians around +Y; positive pitch points +X downward.
        DeclareLaunchArgument('cam_pitch', default_value='0.5323'),
        DeclareLaunchArgument('rtabmap_viz', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='false'),
    ]

    camera = _include(
        'depthai_ros_driver_v3',
        'driver.launch.py',
        {
            'name': 'oak',
            'camera_model': 'OAK-D',
            'override_cam_model': 'true',
            'parent_frame': 'base_link',
            'cam_pos_x': LaunchConfiguration('cam_pos_x'),
            'cam_pos_y': LaunchConfiguration('cam_pos_y'),
            'cam_pos_z': LaunchConfiguration('cam_pos_z'),
            'cam_pitch': LaunchConfiguration('cam_pitch'),
            'imu_from_descr': 'true',
            'pointcloud.enable': 'true',
            'params_file': str(control_share / 'config' / 'oakd_slam.yaml'),
        },
    )

    # This BW1098OBC+BNO086 reports raw vectors in the axes measured during
    # the earlier live tilt test. The driver's generic OAK-D IMU URDF axes
    # differ. Leave its TF alone and publish a distinct corrected IMU frame.
    corrected_imu_tf = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='oak_imu_corrected_tf',
        arguments=[
            '--x', '0', '--y', '0', '--z', '0',
            '--qx', '0.5', '--qy', '0.5', '--qz', '0.5', '--qw', '0.5',
            '--frame-id', 'oak', '--child-frame-id', 'oak_imu_corrected',
        ],
    )

    imu_relay = Node(
        package='mlkdrg_control',
        executable='oakd_imu_relay',
        output='screen',
    )

    imu_filter = Node(
        package='imu_filter_madgwick',
        executable='imu_filter_madgwick_node',
        name='oak_imu_filter',
        parameters=[{
            'use_mag': False,
            'publish_tf': False,
            'world_frame': 'enu',
            'orientation_stddev': 0.05,
        }],
        remappings=[
            ('imu/data_raw', '/oak/imu/corrected_raw'),
            ('imu/data', '/oak/imu/data_filtered'),
        ],
        output='screen',
    )

    slam = _include(
        'rtabmap_launch',
        'rtabmap.launch.py',
        {
            'localization': LaunchConfiguration('localization'),
            # Recheck the saved map while stationary. RTAB-Map otherwise skips
            # new visual comparisons until base_link moves 0.1 m or 0.1 rad.
            'args': PythonExpression([
                "'--RGBD/LinearUpdate 0 --RGBD/AngularUpdate 0' if '",
                LaunchConfiguration('localization'),
                "' == 'true' else ''",
            ]),
            'database_path': LaunchConfiguration('database_path'),
            'frame_id': 'base_link',
            'map_frame_id': 'map',
            'vo_frame_id': 'odom',
            'rgb_topic': '/oak/rgb/image_raw',
            'depth_topic': '/oak/stereo/image_raw',
            'camera_info_topic': '/oak/rgb/camera_info',
            'imu_topic': '/oak/imu/data_filtered',
            'approx_sync': 'true',
            'wait_imu_to_init': 'true',
            'qos': '2',
            'visual_odometry': 'true',
            'rtabmap_viz': LaunchConfiguration('rtabmap_viz'),
            'rviz': LaunchConfiguration('rviz'),
        },
    )

    return LaunchDescription(
        arguments + [camera, corrected_imu_tf, imu_relay, imu_filter, slam]
    )
