from glob import glob
from setuptools import setup

package_name = 'go2_research_suite'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', [f'resource/{package_name}']),
        (f'share/{package_name}', ['package.xml', 'README.md']),
        (f'share/{package_name}/launch', glob('launch/*.launch.py')),
        (f'share/{package_name}/rviz', glob('rviz/*')),
        (f'share/{package_name}/maps', glob('maps/*')),
        (f'share/{package_name}/benchmark', glob('benchmark/*.yaml')),
        (f'share/{package_name}/docs', glob('docs/*.md')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='xiaoya',
    maintainer_email='xiaoya@example.com',
    description='Offline research suite for Go2 navigation latency and perception corruption studies.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'delay_injector_node = go2_research_suite.delay_injector_node:main',
            'map_corruptor_node = go2_research_suite.map_corruptor_node:main',
            'metrics_logger_node = go2_research_suite.metrics_logger_node:main',
            'episode_runner_node = go2_research_suite.episode_runner_node:main',
            'plot_metrics = go2_research_suite.plot_metrics:main',
            'fake_base_node = go2_research_suite.fake_base_node:main',
            'map_relay_node = go2_research_suite.map_relay_node:main',
            'simple_map_server_node = go2_research_suite.simple_map_server_node:main',
            'generate_route_video = go2_research_suite.generate_route_video:main',
            'traversability_overlay_node = go2_research_suite.traversability_overlay_node:main',
            'global_path_mapper = go2_research_suite.global_path_mapper:main',
            'video_mosaic_recorder = go2_research_suite.video_mosaic_recorder:main',
            'trav_route_manager_node = go2_research_suite.trav_route_manager_node:main',
            'trav_map_overlay_node = go2_research_suite.trav_map_overlay_node:main',
            'sim_go2_camera_node = go2_research_suite.sim_go2_camera_node:main',
            'tf_odom_adapter_node = go2_research_suite.tf_odom_adapter_node:main',
        ],
    },
)
