from setuptools import setup

package_name = 'go2_research_suite'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/offline_research.launch.py']),
        ('share/' + package_name + '/rviz', ['rviz/offline_research.rviz']),
        ('share/' + package_name + '/maps', ['maps/simple.yaml', 'maps/simple.pgm']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='User',
    maintainer_email='user@example.com',
    description='Offline research suite',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'delay_injector_node = go2_research_suite.delay_injector_node:main',
            'map_corruptor_node = go2_research_suite.map_corruptor_node:main',
            'metrics_logger_node = go2_research_suite.metrics_logger_node:main',
            'episode_runner_node = go2_research_suite.episode_runner_node:main',
            'plot_metrics = go2_research_suite.plot_metrics:main',
            'map_relay_node = go2_research_suite.map_relay_node:main',
        ],
    },
)