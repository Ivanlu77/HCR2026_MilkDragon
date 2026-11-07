"""Compute coloured collision costs during manual mapping."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    """Start obstacle segmentation and a standalone lifecycle costmap."""
    share = Path(get_package_share_directory('mlkdrg_control'))
    obstacles = Node(
        package='rtabmap_util',
        executable='obstacles_detection',
        name='mapping_obstacles_detection',
        output='screen',
        parameters=[{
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
            ('obstacles', '/mapping/obstacles'),
            ('ground', '/mapping/ground'),
        ],
    )
    costmap = Node(
        package='nav2_costmap_2d',
        executable='nav2_costmap_2d',
        name='costmap',
        namespace='mapping_costmap',
        parameters=[str(share / 'config' / 'mapping_costmap.yaml')],
        output='screen',
    )
    manager = Node(
        package='nav2_lifecycle_manager',
        executable='lifecycle_manager',
        name='mapping_costmap_lifecycle_manager',
        parameters=[{
            'autostart': True,
            'node_names': ['/mapping_costmap/costmap'],
        }],
        output='screen',
    )
    return LaunchDescription([obstacles, costmap, manager])
