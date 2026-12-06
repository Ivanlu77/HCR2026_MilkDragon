from glob import glob
from os.path import join

from setuptools import find_packages, setup

package_name = 'arm_station'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test', 'commands']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (join('share', package_name, 'config'), glob('config/*.yaml')),
        # Run by the LeRobot Python, from the share folder
        # (python -m commands.mixed_rollout), not imported by the node.
        (join('share', package_name, 'commands'), glob('commands/*.py')),
        # ACT Multi's policy package and its task end-state ranges.
        (join('share', package_name, 'commands', 'act_multi'),
            glob('commands/act_multi/*.py')),
        (join('share', package_name, 'commands', 'end_state_ranges'),
            glob('commands/end_state_ranges/*.json')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='MilkDragon',
    maintainer_email='noreply@example.com',
    description='The arm Jetson: ACT / SmolVLA policies on two SO-101 arms',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'arm_station = arm_station.station_node:main',
            'teach_stow = arm_station.teach_stow:main',
            'jetson_monitor = arm_station.jetson_monitor:main',
        ],
    },
)
