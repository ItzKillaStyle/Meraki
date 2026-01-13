from setuptools import find_packages, setup
from glob import glob
import os

package_name = 'meraki_bringup'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), 
            glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'videos'), glob('videos/*')),
        (os.path.join('share', package_name, 'urdf'), glob('urdf/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='vboxuser',
    maintainer_email='chatgptcarrito3000@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'camera_node = meraki_bringup.camera_node:main',
            'line_perception_node = meraki_bringup.line_perception_node:main',
            'lidar_perception_node = meraki_bringup.lidar_perception_node:main',
            'fusion_perception_node = meraki_bringup.fusion_perception_node:main',
            'meraki_mapper_node = meraki_bringup.meraki_mapper_node:main',
            'meraki_controller_node = meraki_bringup.meraki_controller_node:main',
            'esp32_bridge_node = meraki_bringup.esp32_bridge_node:main'
        ],
    },
)
