from glob import glob
from setuptools import setup

package_name = 'video_bridge'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'README.md']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/models/zerodce', glob('models/zerodce/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='you',
    maintainer_email='you@example.com',
    description='Offline video to ROS image bridge for RGB camera emulation.',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'video_to_ros_image = video_bridge.video_to_ros_image:main',
        ],
    },
)
