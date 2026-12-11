r"""
Run YOLO object detection with depth on the stack's camera images.

Start it next to the mapping, navigation or robot launch (any of them
starts the OAK-D driver this reads from):

    ros2 launch mlkdrg_control object_depth.launch.py
    ros2 launch mlkdrg_control object_depth.launch.py target:=bottle \
        model:=$HOME/HCR_ws/models/<name>_best.pt

The node needs PyTorch and ultralytics. They are in the workspace venv
(``~/HCR_ws/venv``), whose PyTorch is the CUDA build: it uses the GPU
where there is one and the CPU elsewhere. A separate
``~/HCR_ws/yolo_venv``, if present, is used instead. See
mlkdrg_control/object_depth.py and README.md#setup-and-run.
"""

from pathlib import Path

from ament_index_python.packages import (
    get_package_prefix,
    get_package_share_directory,
)
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from mlkdrg_control import align_slots


def generate_launch_description():
    """Declare arguments and start the object_depth node."""
    workspace = Path(get_package_prefix('mlkdrg_control')).parent.parent
    yolo_python = workspace / 'yolo_venv' / 'bin' / 'python'
    if not yolo_python.exists():
        yolo_python = workspace / 'venv' / 'bin' / 'python'
    default_model = workspace / 'models' / 'yolov8n.pt'
    share = get_package_share_directory('mlkdrg_control')
    # One model per task when slots_file is given (config/align_slots.yaml).
    slots = {
        'slots_file': LaunchConfiguration('slots_file'),
        'model_dirs': align_slots.model_folders(share, workspace),
    }

    node = Node(
        package='mlkdrg_control',
        executable='object_depth',
        prefix=LaunchConfiguration('yolo_python'),
        output='screen',
        parameters=[{
            'model': LaunchConfiguration('model'),
            'target': LaunchConfiguration('target'),
            'min_confidence': ParameterValue(
                LaunchConfiguration('min_confidence'), value_type=float),
            'rate_hz': ParameterValue(
                LaunchConfiguration('rate_hz'), value_type=float),
            'center_fraction': ParameterValue(
                LaunchConfiguration('center_fraction'), value_type=float),
            'start_awake': ParameterValue(
                LaunchConfiguration('start_awake'), value_type=bool),
            **slots,
        }],
    )

    # Slow controller back to the saved object pose (keyboard c / v).
    approach = Node(
        package='mlkdrg_control',
        executable='object_approach',
        condition=IfCondition(LaunchConfiguration('controller')),
        output='screen',
        parameters=[{'target': LaunchConfiguration('target'), **slots}],
    )

    return LaunchDescription([
        DeclareLaunchArgument('yolo_python', default_value=str(yolo_python)),
        # Stock 80-class YOLOv8n; a custom model is a YOLOv8 .pt as well.
        DeclareLaunchArgument('model', default_value=str(default_model)),
        # Class name to report; '' reports every class.
        DeclareLaunchArgument('target', default_value='bottle'),
        DeclareLaunchArgument('min_confidence', default_value='0.5'),
        DeclareLaunchArgument('rate_hz', default_value='5.0'),
        # Depth is the median over this central share of each box.
        DeclareLaunchArgument('center_fraction', default_value='0.3'),
        DeclareLaunchArgument('controller', default_value='true'),
        # false: no images taken until a fine positioning wakes it.
        DeclareLaunchArgument('start_awake', default_value='true'),
        # Empty: the one `model` / `target` above.
        DeclareLaunchArgument('slots_file', default_value=''),
        node,
        approach,
    ])
