"""
Start the arm station on the arm Jetson.

    ros2 launch arm_station arm_station.launch.py
    ros2 launch arm_station arm_station.launch.py config_file:=/path/to.yaml
    ros2 launch arm_station arm_station.launch.py monitor:=false

With it jetson_monitor publishes this Jetson's CPU, memory, GPU,
temperatures, power and link on /arm_jetson/system, for the laptop's
console (its Jetson page).

Needs the same ROS_DOMAIN_ID as the main Jetson (set_ros_domain_10.bash).
"""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    """Start arm_station with its settings file."""
    share = Path(get_package_share_directory('arm_station'))
    return LaunchDescription([
        DeclareLaunchArgument(
            'config_file',
            default_value=str(share / 'config' / 'arm_station.yaml')),
        DeclareLaunchArgument('monitor', default_value='true'),
        Node(
            package='arm_station',
            executable='jetson_monitor',
            condition=IfCondition(LaunchConfiguration('monitor')),
            output='screen',
        ),
        Node(
            package='arm_station',
            executable='arm_station',
            output='screen',
            parameters=[{'config_file': LaunchConfiguration('config_file')}],
        ),
    ])
