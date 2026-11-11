"""Start keyboard teleop and the omni drive controller together."""

import os
from pathlib import Path
import signal
from typing import List
from uuid import uuid4

from ament_index_python.packages import get_package_prefix
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    OpaqueFunction,
    RegisterEventHandler,
    Shutdown,
)
from launch.event_handlers import OnShutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    # The workspace uses colcon's isolated install layout.
    package_prefix = Path(get_package_prefix('mlkdrg_control'))
    venv_python = package_prefix.parent.parent / 'venv' / 'bin' / 'python'
    terminal_helper = (
        package_prefix / 'share' / 'mlkdrg_control' /
        'scripts' / 'teleop_terminal.sh'
    )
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

    motor = Node(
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
            'max_raw_speed': ParameterValue(
                LaunchConfiguration('max_raw_speed'), value_type=int
            ),
            'control_rate_hz': ParameterValue(
                LaunchConfiguration('control_rate_hz'), value_type=float
            ),
        }],
        on_exit=[Shutdown(reason='Omni drive exited')],
    )

    keyboard = Node(
        # W/S, A/D and Q/E, as the debug console's keyboard drive.
        package='mlkdrg_control',
        executable='keyboard_teleop',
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
        remappings=[('cmd_vel', '/cmd_vel')],
        on_exit=[Shutdown(reason='Keyboard teleop exited')],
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
        DeclareLaunchArgument('wheel_ids', default_value='[0, 0, 0]'),
        DeclareLaunchArgument('max_raw_speed', default_value='2500'),
        DeclareLaunchArgument('control_rate_hz', default_value='50.0'),
        DeclareLaunchArgument('linear_speed', default_value='0.25'),
        DeclareLaunchArgument('angular_speed', default_value='1.6'),
        RegisterEventHandler(OnShutdown(
            on_shutdown=[OpaqueFunction(function=stop_keyboard)]
        )),
        motor,
        keyboard,
    ])
