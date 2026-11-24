"""
Map or localize with an OAK-D RGB-D camera and its IMU.

This launch starts the camera, the IMU correction chain, and RTAB-Map.
It can run two ways:

``odom_source:=visual``
    RTAB-Map's own ``rgbd_odometry`` provides ``odom -> base_link``. This
    is the standalone mode used for the camera checks in the README and
    needs no wheels.

``odom_source:=wheel``
    Odometry arrives on a topic from an external source, normally the
    ``robot_localization`` EKF started by ``base.launch.py``, which fuses
    wheel encoders with the IMU and owns ``odom -> base_link``. This is
    the mode used for mapping and navigation, because visual odometry
    alone drops out on blank walls and during fast turns.

RTAB-Map is constrained to the ground plane and tuned to emit a 2D
occupancy grid that Nav2 can consume as its static map.
"""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import LoadComposableNodes, Node
from launch_ros.descriptions import ComposableNode


def _include(package, launch_file, arguments):
    path = Path(get_package_share_directory(package)) / 'launch' / launch_file
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(path)),
        launch_arguments=arguments.items(),
    )


def _grid_arguments(base_height):
    """
    Return RTAB-Map occupancy grid settings for this robot.

    Heights are expressed in the ``frame_id`` frame, which is
    ``base_link``. ``base_link`` sits ``base_height`` metres above the
    floor, so every floor-relative threshold is shifted down by that much.
    Getting this wrong is the usual cause of a grid that is either solid
    obstacles or completely empty.
    """
    floor = -float(base_height)
    return {
        # Build the grid from the depth camera. In RTAB-Map 0.23 this is
        # 1; 0 means laser scan, which this robot lacks (empty grid).
        'Grid/Sensor': '1',
        # A 2D grid is all Nav2's static layer needs, and it is far
        # cheaper to assemble than a full 3D occupancy map.
        'Grid/3D': 'false',
        'Grid/CellSize': '0.05',
        # Beyond about 4 m the OAK-D's stereo depth is too noisy to
        # trust as an obstacle measurement.
        'Grid/RangeMin': '0.3',
        'Grid/RangeMax': '4.0',
        # Segment ground by surface normal rather than by a flat height
        # cut. The camera is pitched down, so a height cut alone turns
        # distant floor into phantom obstacles.
        'Grid/NormalsSegmentation': 'true',
        'Grid/MaxGroundAngle': '45',
        'Grid/NormalK': '20',
        'Grid/MaxGroundHeight': f'{floor + 0.06:.3f}',
        'Grid/MinGroundHeight': f'{floor - 0.10:.3f}',
        'Grid/MaxObstacleHeight': f'{floor + 1.60:.3f}',
        'Grid/ClusterRadius': '0.1',
        # Stricter than before: isolated depth-noise points became black
        # specks, and Nav2's inflation turned each into a no-go bubble.
        'Grid/MinClusterSize': '20',
        'Grid/NoiseFilteringRadius': '0.05',
        'Grid/NoiseFilteringMinNeighbors': '8',
        # Ray tracing marks the space between the camera and each
        # obstacle as free. Without it the grid only ever gains
        # obstacles and never clears them, and Nav2 cannot plan.
        'Grid/RayTracing': 'true',
        # Ignore returns from the robot's own chassis and mast.
        'Grid/FootprintLength': '0.45',
        'Grid/FootprintWidth': '0.45',
        'Grid/FootprintHeight': f'{floor + 1.60:.3f}',
        # GridGlobal/* stays at RTAB-Map's defaults so the assembled map is
        # permanent: a mapped obstacle is only removed once it is clearly
        # seen free again. (Weaker hits plus path clearing used to erase
        # obstacles that had been mapped.)
    }


def _slam_arguments(context):
    """Build the RTAB-Map command-line parameter string."""
    localization = LaunchConfiguration('localization').perform(context)
    base_height = LaunchConfiguration('base_height').perform(context)

    settings = {
        # Constrain the pose graph to the floor plane. Without these the
        # robot's estimate pitches and floats, which smears the projected
        # 2D grid and makes Nav2's static map unusable.
        'Reg/Force3DoF': 'true',
        'Optimizer/Slam2D': 'true',
        # Add a map node every 10 cm or 10 degrees while mapping, so a
        # stationary robot does not pile up redundant nodes.
        'RGBD/LinearUpdate': '0.1',
        'RGBD/AngularUpdate': '0.1',
        'RGBD/ProximityBySpace': 'true',
        'RGBD/OptimizeMaxError': '3.0',
        'Rtabmap/DetectionRate': '1.0',
        'Mem/STMSize': '30',
    }
    settings.update(_grid_arguments(base_height))

    if localization.lower() in ('true', '1'):
        # Re-check the saved map while stationary. RTAB-Map otherwise
        # skips new visual comparisons until base_link moves.
        settings['RGBD/LinearUpdate'] = '0'
        settings['RGBD/AngularUpdate'] = '0'

    return ' '.join(f'--{key} {value}' for key, value in settings.items())


def _launch_setup(context, *args, **kwargs):
    control_share = Path(get_package_share_directory('mlkdrg_control'))
    odom_source = LaunchConfiguration('odom_source').perform(context)
    if odom_source not in ('wheel', 'visual'):
        raise RuntimeError("odom_source must be 'wheel' or 'visual'")
    use_visual_odometry = odom_source == 'visual'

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

    # The arm's head picture as a JPEG made inside the driver's process
    # (/oak/rgb/head/compressed, read by arm_head_camera): the raw 770 KB
    # pictures reached other processes at 5 Hz, with gaps over 1 s, while
    # the driver made 28 Hz; these arrive at 29 Hz (47 KB, gaps < 0.4 s).
    # Lazy: it compresses only while subscribed.
    head_jpeg = LoadComposableNodes(
        target_container='/oak_container',
        composable_node_descriptions=[ComposableNode(
            package='image_transport',
            plugin='image_transport::Republisher',
            name='oak_head_jpeg',
            parameters=[{'in_transport': 'raw', 'out_transport': 'compressed'}],
            # image_transport makes the topic `out/compressed`: remapping
            # `out` alone leaves it on /out/compressed.
            remappings=[('in', '/oak/rgb/image_raw'),
                        ('out/compressed', '/oak/rgb/head/compressed')],
        )],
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
            'args': _slam_arguments(context),
            'database_path': LaunchConfiguration('database_path'),
            'frame_id': 'base_link',
            'map_frame_id': 'map',
            # Absolute topic names: rtabmap.launch.py runs its nodes in the
            # "rtabmap" namespace, so a relative name here would resolve to
            # /rtabmap/map and Nav2's static layer would never find it.
            'map_topic': LaunchConfiguration('map_topic'),
            'odom_topic': LaunchConfiguration('odom_topic'),
            'vo_frame_id': 'odom',
            'rgb_topic': '/oak/rgb/image_raw',
            'depth_topic': '/oak/stereo/image_raw',
            'camera_info_topic': '/oak/rgb/camera_info',
            'imu_topic': '/oak/imu/data_filtered',
            'approx_sync': 'true',
            'wait_imu_to_init': 'true' if use_visual_odometry else 'false',
            'qos': '2',
            'visual_odometry': 'true' if use_visual_odometry else 'false',
            # With wheel odometry the EKF owns odom -> base_link; RTAB-Map
            # must only publish map -> odom or TF gains a second parent.
            'publish_tf_odom': 'true' if use_visual_odometry else 'false',
            'rtabmap_viz': LaunchConfiguration('rtabmap_viz'),
            'rviz': LaunchConfiguration('rviz'),
        },
    )

    return [camera, head_jpeg, corrected_imu_tf, imu_relay, imu_filter, slam]


def generate_launch_description():
    """Declare the launch arguments and start the SLAM stack."""
    default_database = str(Path.home() / '.ros' / 'mlkdrg_oakd_map.db')

    arguments = [
        DeclareLaunchArgument('localization', default_value='false'),
        DeclareLaunchArgument('database_path', default_value=default_database),
        DeclareLaunchArgument('cam_pos_x', default_value='0.0'),
        DeclareLaunchArgument('cam_pos_y', default_value='0.0'),
        DeclareLaunchArgument('cam_pos_z', default_value='1.0'),
        # ROS pitch is radians around +Y; positive pitch points +X downward.
        DeclareLaunchArgument('cam_pitch', default_value='0.5323'),
        # Height of base_link above the floor; must match the URDF.
        DeclareLaunchArgument('base_height', default_value='0.05'),
        # 'visual' keeps this launch self-contained for camera checks.
        # base.launch.py based stacks pass 'wheel'.
        DeclareLaunchArgument('odom_source', default_value='visual'),
        DeclareLaunchArgument('odom_topic', default_value='/odom'),
        DeclareLaunchArgument('map_topic', default_value='/map'),
        DeclareLaunchArgument('rtabmap_viz', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='false'),
    ]

    return LaunchDescription(
        arguments + [OpaqueFunction(function=_launch_setup)]
    )
