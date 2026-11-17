from glob import glob

from setuptools import find_packages, setup

package_name = 'object_locator'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/training', glob('training/*.ipynb')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='sachinator',
    maintainer_email='mineshsachin@gmail.com',
    description='Locate objects in 3D with an OAK-D on a service call.',
    license='MIT',
    extras_require={'test': ['pytest']},
    entry_points={
        'console_scripts': [
            'object_locator_node = object_locator.locator_node:main',
            'locate_object = object_locator.locate_client:main',
            'install_model = object_locator.install_model:main',
            'take_photo = object_locator.take_photo:main',
            'watch_objects = object_locator.watch_objects:main',
        ],
    },
)
