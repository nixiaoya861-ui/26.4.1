from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _find_repo_root() -> Path:
    candidates = [Path.cwd()] + list(Path(__file__).resolve().parents)
    for candidate in candidates:
        if (candidate / 'trav_mapping').exists() and (candidate / 'unitree_navigation').exists():
            return candidate
    return Path.cwd()


def generate_launch_description() -> LaunchDescription:
    repo_root = _find_repo_root()
    pkg_launch_dir = repo_root / 'unitree_navigation' / 'src' / 'go2_research_suite' / 'launch'
    default_cmd_log = repo_root / 'trav_mapping' / 'outputs' / 'sim_go2_command_log.csv'
    default_state_log = repo_root / 'trav_mapping' / 'outputs' / 'sim_go2_state_log.csv'

    args = [
        DeclareLaunchArgument('map_yaml', default_value=str(repo_root / 'trav_mapping' / 'outputs' / 'trav_map.yaml')),
        DeclareLaunchArgument('traj_csv', default_value=str(repo_root / 'trav_mapping' / 'outputs' / 'traj.csv')),
        DeclareLaunchArgument('overlay_png', default_value=str(repo_root / 'trav_mapping' / 'outputs' / 'global_map_sim_go2.png')),
        DeclareLaunchArgument('actual_path_csv', default_value=str(repo_root / 'trav_mapping' / 'outputs' / 'sim_go2_actual_path.csv')),
        DeclareLaunchArgument('summary_path', default_value=str(repo_root / 'trav_mapping' / 'outputs' / 'sim_go2_mission_summary.json')),
        DeclareLaunchArgument('command_log_csv', default_value=str(default_cmd_log)),
        DeclareLaunchArgument('state_log_csv', default_value=str(default_state_log)),
        DeclareLaunchArgument('control_mode', default_value='twist'),
        DeclareLaunchArgument('image_hz', default_value='12.0'),
        DeclareLaunchArgument('image_timeout_sec', default_value='2.0'),
        DeclareLaunchArgument('odom_timeout_sec', default_value='0.5'),
        DeclareLaunchArgument('shutdown_on_completion', default_value='true'),
        DeclareLaunchArgument('shutdown_delay_sec', default_value='0.5'),
        DeclareLaunchArgument('rviz', default_value='false'),
    ]

    nodes = [
        Node(
            package='go2_research_suite',
            executable='sim_go2_camera_node',
            name='sim_go2_camera',
            output='screen',
            parameters=[{
                'request_topic': '/api/sport/request',
                'odom_topic': '/utlidar/robot_odom',
                'image_topic': '/camera/color/image_raw',
                'camera_info_topic': '/camera/color/camera_info',
                'image_hz': LaunchConfiguration('image_hz'),
                'image_qos_lifespan_sec': ParameterValue(LaunchConfiguration('image_timeout_sec'), value_type=float),
                'odom_qos_lifespan_sec': ParameterValue(LaunchConfiguration('odom_timeout_sec'), value_type=float),
                'command_log_csv': LaunchConfiguration('command_log_csv'),
                'state_log_csv': LaunchConfiguration('state_log_csv'),
            }],
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(pkg_launch_dir / 'trav_mapping_go2.launch.py')),
            launch_arguments={
                'map_yaml': LaunchConfiguration('map_yaml'),
                'traj_csv': LaunchConfiguration('traj_csv'),
                'raw_odom_topic': '/utlidar/robot_odom',
                'image_topic': '/camera/color/image_raw',
                'control_mode': LaunchConfiguration('control_mode'),
                'keyboard_enabled': 'false',
                'start_mode': 'auto',
                'overlay_png': LaunchConfiguration('overlay_png'),
                'actual_path_csv': LaunchConfiguration('actual_path_csv'),
                'summary_path': LaunchConfiguration('summary_path'),
                'image_timeout_sec': LaunchConfiguration('image_timeout_sec'),
                'odom_timeout_sec': LaunchConfiguration('odom_timeout_sec'),
                'shutdown_on_completion': LaunchConfiguration('shutdown_on_completion'),
                'shutdown_delay_sec': LaunchConfiguration('shutdown_delay_sec'),
                'rviz': LaunchConfiguration('rviz'),
            }.items(),
        ),
    ]

    return LaunchDescription(args + nodes)
