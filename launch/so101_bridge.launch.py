"""Start the SO-101 observation and action bridge, with optional arm access."""

from pathlib import Path
from typing import List

from ament_index_python.packages import get_package_prefix
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    package_prefix = Path(get_package_prefix('mlkdrg_control'))
    venv_python = package_prefix.parent.parent / 'venv' / 'bin' / 'python'

    bridge = Node(
        package='mlkdrg_control',
        executable='so101_bridge',
        prefix=LaunchConfiguration('venv_python'),
        output='screen',
        parameters=[{
            'use_arm': ParameterValue(
                LaunchConfiguration('use_arm'), value_type=bool),
            'enable_hardware': ParameterValue(
                LaunchConfiguration('enable_hardware'), value_type=bool),
            'port': LaunchConfiguration('port'),
            'robot_id': LaunchConfiguration('robot_id'),
            'wrist_camera': LaunchConfiguration('wrist_camera'),
            'prefer_oak': ParameterValue(LaunchConfiguration('prefer_oak'), value_type=bool),
            'head_camera_fallback': LaunchConfiguration(
                'head_camera_fallback'),
            'wrist_camera_fallback': LaunchConfiguration(
                'wrist_camera_fallback'),
            'mock_joint_positions': ParameterValue(
                LaunchConfiguration('mock_joint_positions'),
                value_type=List[float]),
            'observation_hz': ParameterValue(
                LaunchConfiguration('observation_hz'), value_type=float),
            'control_hz': ParameterValue(
                LaunchConfiguration('control_hz'), value_type=float),
            'trajectory_points': ParameterValue(
                LaunchConfiguration('trajectory_points'), value_type=int),
            'trajectory_timeout_s': ParameterValue(
                LaunchConfiguration('trajectory_timeout_s'),
                value_type=float),
            'rtc_max_latency_s': ParameterValue(
                LaunchConfiguration('rtc_max_latency_s'),
                value_type=float),
            'joint_min': ParameterValue(
                LaunchConfiguration('joint_min'), value_type=List[float]),
            'joint_max': ParameterValue(
                LaunchConfiguration('joint_max'), value_type=List[float]),
            'max_step': ParameterValue(
                LaunchConfiguration('max_step'), value_type=float),
            'max_speed': ParameterValue(
                LaunchConfiguration('max_speed'), value_type=float),
            'max_gripper_torque': ParameterValue(
                LaunchConfiguration('max_gripper_torque'), value_type=int),
        }],
    )

    return LaunchDescription([
        DeclareLaunchArgument('venv_python', default_value=str(venv_python)),
        DeclareLaunchArgument('use_arm', default_value='true'),
        DeclareLaunchArgument('enable_hardware', default_value='false'),
        DeclareLaunchArgument(
            'port', default_value=(
                '/dev/serial/by-id/'
                'usb-1a86_USB_Single_Serial_58CD176748-if00')),
        DeclareLaunchArgument('robot_id', default_value='my_follower'),
        DeclareLaunchArgument('prefer_oak', default_value='true'),
        DeclareLaunchArgument(
            'wrist_camera', default_value=(
                '/dev/v4l/by-path/'
                'pci-0000:04:00.3-usb-0:2.2:1.0-video-index0')),
        DeclareLaunchArgument(
            'head_camera_fallback', default_value='/dev/video0'),
        DeclareLaunchArgument(
            'wrist_camera_fallback', default_value='/dev/video2'),
        DeclareLaunchArgument(
            'mock_joint_positions',
            default_value='[0.0,0.0,0.0,0.0,0.0,0.0]'),
        DeclareLaunchArgument('observation_hz', default_value='30.0'),
        DeclareLaunchArgument('control_hz', default_value='30.0'),
        DeclareLaunchArgument('trajectory_points', default_value='15'),
        DeclareLaunchArgument('trajectory_timeout_s', default_value='0.6'),
        DeclareLaunchArgument('rtc_max_latency_s', default_value='0.6'),
        DeclareLaunchArgument(
            'joint_min',
            default_value='[0.0]'),
        DeclareLaunchArgument(
            'joint_max',
            default_value='[0.0]'),
        DeclareLaunchArgument('max_step', default_value='2.0'),
        DeclareLaunchArgument('max_speed', default_value='60.0'),
        DeclareLaunchArgument('max_gripper_torque', default_value='500'),
        bridge,
    ])
