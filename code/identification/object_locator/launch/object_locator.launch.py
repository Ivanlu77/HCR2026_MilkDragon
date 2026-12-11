"""Start the object_locator node with the workspace venv's Python."""

from pathlib import Path

from ament_index_python.packages import get_package_prefix
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    # colcon's isolated layout: <ws>/install/object_locator
    workspace = Path(get_package_prefix('object_locator')).parent.parent
    venv_python = workspace / 'venv' / 'bin' / 'python'

    def arg(name, value_type=None):
        config = LaunchConfiguration(name)
        if value_type is None:
            return config
        return ParameterValue(config, value_type=value_type)

    node = Node(
        package='object_locator',
        executable='object_locator_node',
        name='object_locator',
        prefix=LaunchConfiguration('venv_python'),
        output='screen',
        parameters=[{
            'model': arg('model'),
            'fps': arg('fps', float),
            'min_confidence': arg('min_confidence', float),
            'save_dir': arg('save_dir'),
            'frame_id': arg('frame_id'),
            'photo_dir': arg('photo_dir'),
            'detections_dir': arg('detections_dir'),
            'live_fps': arg('live_fps', float),
            'live_target': arg('live_target'),
            'web_port': arg('web_port', int),
        }],
    )

    return LaunchDescription([
        DeclareLaunchArgument('venv_python', default_value=str(venv_python)),
        DeclareLaunchArgument(
            'model', default_value='auto',
            description="'auto' (installed custom model, else yolov6-nano), "
                        'a model zoo name, or an NN Archive path',
        ),
        DeclareLaunchArgument('fps', default_value='10.0'),
        DeclareLaunchArgument('min_confidence', default_value='0.5'),
        DeclareLaunchArgument(
            'save_dir', default_value='',
            description='Folder to save images from each call; empty = off',
        ),
        DeclareLaunchArgument('frame_id', default_value='oak'),
        DeclareLaunchArgument(
            'photo_dir', default_value=str(Path.home() / 'object_locator_photos'),
            description='Default folder for the capture service',
        ),
        DeclareLaunchArgument(
            'detections_dir',
            default_value=str(Path.home() / 'photos' / 'detections'),
            description='Frames where locate finds objects are saved in '
                        '<detections_dir>/<label>/; empty = off',
        ),
        DeclareLaunchArgument(
            'live_target', default_value='',
            description='Only show this class on ~/live_detections and '
                        '~/detections; empty = every class',
        ),
        DeclareLaunchArgument(
            'web_port', default_value='8080',
            description='Live view at http://localhost:<web_port>/; 0 = off',
        ),
        DeclareLaunchArgument(
            'live_fps', default_value='10.0',
            description='Live view rate on ~/live_image; 0 = off',
        ),
        node,
    ])
