from glob import glob
from setuptools import setup

package_name = 'go2_offline_benchmark'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', [f'resource/{package_name}']),
        (f'share/{package_name}', ['package.xml']),
        (f'share/{package_name}/launch', glob('launch/*.launch.py')),
        (f'share/{package_name}/maps', glob('maps/*')),
        (f'share/{package_name}/rviz', glob('rviz/*.rviz')),
        (f'share/{package_name}/models/zerodce', glob('models/zerodce/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='xiaoya',
    maintainer_email='xiaoya@example.com',
    description='Offline ROS 2 benchmark package for Go2 navigation with video simulation and metrics.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'video_image_publisher = go2_offline_benchmark.video_image_publisher:main',
            'lighting_augmentor = go2_offline_benchmark.lighting_augmentor:main',
            'delay_injector = go2_offline_benchmark.delay_injector:main',
            'fake_base_node = go2_offline_benchmark.fake_base_node:main',
            'map_relay_node = go2_offline_benchmark.map_relay_node:main',
            'simple_map_server_node = go2_offline_benchmark.simple_map_server_node:main',
            'metrics_logger = go2_offline_benchmark.metrics_logger:main',
            'video_map_localizer = go2_offline_benchmark.video_map_localizer:main',
            'occupancy_grid_map_saver = go2_offline_benchmark.occupancy_grid_map_saver:main',
        ],
    },
)
