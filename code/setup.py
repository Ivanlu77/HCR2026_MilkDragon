from glob import glob
from os.path import join

from setuptools import find_packages, setup

package_name = 'mlkdrg_control'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    package_data={
        package_name: ['*.html'],
        package_name + '.console_app': ['*.html', '*.css', 'js/*.js'],
        package_name + '.console_skin': [
            '*.css', '*.js', '*.bin', 'fonts/*.woff2',
        ],
    },
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (join('share', package_name, 'config'), glob('config/*.yaml')),
        (join('share', package_name, 'urdf'), glob('urdf/*.xacro')),
        (join('share', package_name, 'config'), glob('config/*.rviz')),
        (join('share', package_name, 'config'), glob('config/*.rules')),
        (join('share', package_name, 'config'), glob('config/*.json')),
        (join('share', package_name, 'config'), glob('config/*.xml')),
        # Models for config/align_slots.yaml that are kept in the repository.
        (join('share', package_name, 'models'),
            glob('identification/models/*.pt')),
        (join('share', package_name, 'scripts'),
            ['scripts/teleop_terminal.sh',
             'scripts/fake_xvf_tracking.py',
             'scripts/robot_service.sh',
             'scripts/mlkdrg-robot.service']),
    ],
    install_requires=['setuptools', 'numpy', 'depthai>=3.6,<4'],
    zip_safe=True,
    maintainer='santos',
    maintainer_email='santosgarciavalls@gmail.com',
    description='MilkDragon omni drive, sensor fusion, RGB-D mapping and navigation',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'camera_subscriber = mlkdrg_control.camera_subscriber:main',
            'oakd_pointcloud = mlkdrg_control.oakd_pointcloud:main',
            'oakd_imu_relay = mlkdrg_control.oakd_imu_relay:main',
            'esp32_imu = mlkdrg_control.esp32_imu:main',
            'omni_drive = mlkdrg_control.omni_drive:main',
            'nav_goal = mlkdrg_control.nav_goal:main',
            'mouse_odom = mlkdrg_control.mouse_odom:main',
            'object_depth = mlkdrg_control.object_depth:main',
            'object_approach = mlkdrg_control.object_approach:main',
            'odom_paths = mlkdrg_control.odom_paths:main',
            'odom_select = mlkdrg_control.odom_select:main',
            'phone_compass = mlkdrg_control.phone_compass:main',
            'mouse_distance_test = mlkdrg_control.mouse_distance_test:main',
            'mouse_rotation_calibrate = '
            'mlkdrg_control.mouse_rotation_calibrate:main',
            'move_to_server = mlkdrg_control.move_to_server:main',
            'task_manager = mlkdrg_control.task_manager_node:main',
            'sim_robot = mlkdrg_control.sim_robot:main',
            'voice_node = mlkdrg_control.voice_node:main',
            'gaze_node = mlkdrg_control.gaze_node:main',
            'debug_console = mlkdrg_control.debug_console:main',
            'keyboard_teleop = mlkdrg_control.keyboard_teleop:main',
            'direction_calibrate = '
            'mlkdrg_control.direction_calibrate:main',
            'speaker_turn = mlkdrg_control.speaker_turn:main',
            'safety_stop = mlkdrg_control.safety_stop:main',
            'robot_state = mlkdrg_control.robot_state:main',
            'arm_head_camera = mlkdrg_control.arm_head_camera:main',
            'auto_photo = mlkdrg_control.auto_photo:main',
            'capture_gui = mlkdrg_control.capture_gui:main',
            'phone_bridge = mlkdrg_control.phone_bridge:main',
        ],
    },
)
