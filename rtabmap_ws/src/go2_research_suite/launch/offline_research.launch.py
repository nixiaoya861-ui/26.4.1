import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration

def generate_launch_description():
    pkg_share = get_package_share_directory('go2_research_suite')
    map_file = os.path.join(pkg_share, 'maps', 'simple.yaml')
    rviz_file = os.path.join(pkg_share, 'rviz', 'offline_research.rviz')
    return LaunchDescription([
        DeclareLaunchArgument('enable_delay', default_value='false'),
        DeclareLaunchArgument('delay_ms', default_value='0.0'),
        DeclareLaunchArgument('jitter_ms', default_value='0.0'),
        DeclareLaunchArgument('drop_rate', default_value='0.0'),
        DeclareLaunchArgument('enable_corruptor', default_value='false'),
        DeclareLaunchArgument('fn_rate', default_value='0.0'),
        DeclareLaunchArgument('fp_rate', default_value='0.0'),
        DeclareLaunchArgument('region_mask', default_value=''),
        DeclareLaunchArgument('num_episodes', default_value='20'),
        DeclareLaunchArgument('seed', default_value='0'),
        DeclareLaunchArgument('out_dir', default_value='~/runs/go2_research'),
        DeclareLaunchArgument('rviz', default_value='true'),
        ExecuteProcess(
            cmd=['ros2', 'run', 'nav2_map_server', 'map_server', '--ros-args', '-p', f'yaml_filename:={map_file}'],
            output='screen'
        ),
        ExecuteProcess(
            cmd=['ros2', 'run', 'nav2_lifecycle_manager', 'lifecycle_manager', '--ros-args', '-p', 'node_names:=map_server', '-p', 'autostart:=true'],
            output='screen'
        ),
        ExecuteProcess(
            cmd=['ros2', 'run', 'go2_research_suite', 'map_relay_node'],
            output='screen'
        ),
        ExecuteProcess(
            cmd=['ros2', 'run', 'go2_research_suite', 'map_corruptor_node', '--ros-args', '-p', f'fn_rate:={LaunchConfiguration("fn_rate")}', '-p', f'fp_rate:={LaunchConfiguration("fp_rate")}', '-p', f'region_mask:={LaunchConfiguration("region_mask")}', '-p', f'seed:={LaunchConfiguration("seed")}'],
            condition=LaunchConfiguration('enable_corruptor'),
            output='screen'
        ),
        ExecuteProcess(
            cmd=['ros2', 'run', 'vision_obstacle_detection', 'fake_base'],
            output='screen'
        ),
        ExecuteProcess(
            cmd=['ros2', 'run', 'go2_research_suite', 'delay_injector_node', '--ros-args', '-p', f'delay_ms:={LaunchConfiguration("delay_ms")}', '-p', f'jitter_ms:={LaunchConfiguration("jitter_ms")}', '-p', f'drop_rate:={LaunchConfiguration("drop_rate")}', '-p', f'seed:={LaunchConfiguration("seed")}'],
            condition=LaunchConfiguration('enable_delay'),
            output='screen'
        ),
        ExecuteProcess(
            cmd=['ros2', 'run', 'vision_obstacle_detection', 'vision_obstacle_detection_node', '--ros-args', '-p', 'control_mode:=twist', '-p', 'cmd_vel_topic:=/cmd_vel', '-p', 'goal_topic:=/goal_pose', '-p', f'map_topic:=/rtabmap/grid_prob_map_corrupt' if LaunchConfiguration('enable_corruptor') else '/rtabmap/grid_prob_map', '-p', f'odom_topic:=/odom_delayed' if LaunchConfiguration('enable_delay') else '/odom', '-p', 'keyboard_enabled:=false', '-p', 'start_mode:=auto'],
            output='screen'
        ),
        ExecuteProcess(
            cmd=['ros2', 'run', 'go2_research_suite', 'metrics_logger_node', '--ros-args', '-p', f'out_dir:={LaunchConfiguration("out_dir")}', '-p', f'map_topic:=/rtabmap/grid_prob_map_corrupt' if LaunchConfiguration('enable_corruptor') else '/rtabmap/grid_prob_map', '-p', f'odom_topic:=/odom_delayed' if LaunchConfiguration('enable_delay') else '/odom'],
            output='screen'
        ),
        ExecuteProcess(
            cmd=['ros2', 'run', 'go2_research_suite', 'episode_runner_node', '--ros-args', '-p', f'num_episodes:={LaunchConfiguration("num_episodes")}', '-p', f'seed:={LaunchConfiguration("seed")}'],
            output='screen'
        ),
        ExecuteProcess(
            cmd=['rviz2', '-d', rviz_file],
            condition=LaunchConfiguration('rviz'),
            output='screen'
        ),
    ])