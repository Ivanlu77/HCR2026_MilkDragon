"""
Open one viewer window on a running robot: RTAB-Map's or RViz.

``window:=rtabmap_viz`` starts rtabmap_viz with the settings that
``oakd_slam.launch.py`` would give it through ``rtabmap.launch.py``
(namespace ``rtabmap``, the OAK-D topics, ``/odometry/filtered``).
``window:=rviz`` starts RViz with ``config/nav_mapping.rviz``.

The debug console's switches start and stop these, so ``start.sh`` can
bring the robot up without windows (``rtabmap_viz:=false
nav_rviz:=false``) and the windows can be opened later from the page.
"""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

WINDOWS = ('rtabmap_viz', 'rviz')


def _viewer(context):
    window = LaunchConfiguration('window').perform(context)
    if window not in WINDOWS:
        raise RuntimeError(f"window:={window} is not one of {', '.join(WINDOWS)}")
    if window == 'rviz':
        share = Path(get_package_share_directory('mlkdrg_control'))
        return [Node(
            package='rviz2', executable='rviz2', name='rviz2',
            arguments=['-d', str(share / 'config' / 'nav_mapping.rviz')],
            output='log',
        )]
    # Same parameters as rtabmap.launch.py with the arguments that
    # oakd_slam.launch.py passes (RGB-D, qos 2, wheel odometry).
    return [Node(
        package='rtabmap_viz', executable='rtabmap_viz', name='rtabmap_viz',
        namespace='rtabmap',
        parameters=[{
            'subscribe_depth': True,
            'subscribe_rgbd': False,
            'subscribe_rgb': True,
            'subscribe_stereo': False,
            'subscribe_scan': False,
            'subscribe_scan_cloud': False,
            'subscribe_user_data': False,
            'subscribe_odom_info': False,
            'frame_id': 'base_link',
            'odom_frame_id': '',
            'wait_for_transform': 0.2,
            'approx_sync': True,
            'topic_queue_size': 10,
            'sync_queue_size': 10,
            'qos_image': 2,
            'qos_scan': 2,
            'qos_odom': 2,
            'qos_camera_info': 2,
            'qos_user_data': 2,
            'odometry_node_name': 'rgbd_odometry',
        }],
        remappings=[
            ('rgb/image', '/oak/rgb/image_raw'),
            ('depth/image', '/oak/stereo/image_raw'),
            ('rgb/camera_info', '/oak/rgb/camera_info'),
            ('odom', LaunchConfiguration('odom_topic')),
        ],
        arguments=['~/.ros/rtabmap_gui.ini'],
        output='log',
    )]


def generate_launch_description():
    """Declare the arguments and start the chosen viewer."""
    return LaunchDescription([
        DeclareLaunchArgument('window', default_value='rtabmap_viz'),
        DeclareLaunchArgument('odom_topic', default_value='/odometry/filtered'),
        OpaqueFunction(function=_viewer),
    ])
