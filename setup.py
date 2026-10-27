from glob import glob
from os.path import join

from setuptools import find_packages, setup

package_name = 'mlkdrg_control'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (join('share', package_name, 'scripts'),
            ['scripts/teleop_terminal.sh']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='santos',
    maintainer_email='santosgarciavalls@gmail.com',
    description='TODO: Package description',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'camera_subscriber = mlkdrg_control.camera_subscriber:main',
            'omni_drive = mlkdrg_control.omni_drive:main'
        ],
    },
)
