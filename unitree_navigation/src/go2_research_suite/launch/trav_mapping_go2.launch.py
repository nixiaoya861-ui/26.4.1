from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, Shutdown
from launch.conditions import IfCondition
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
    pkg_share = repo_root / 'unitree_navigation' / 'src' / 'go2_research_suite'
    default_map_yaml = repo_root / 'trav_mapping' / 'outputs' / 'trav_map.yaml'
    default_traj_csv = repo_root / 'trav_mapping' / 'outputs' / 'traj.csv'
    default_overlay_png = repo_root / 'trav_mapping' / 'outputs' / 'global_map_go2.png'
    default_actual_csv = repo_root / 'trav_mapping' / 'outputs' / 'go2_actual_path.csv'
    default_summary = repo_root / 'trav_mapping' / 'outputs' / 'go2_mission_summary.json'
    rviz_cfg = pkg_share / 'rviz' / 'offline_research.rviz'

    args = [
        DeclareLaunchArgument('map_yaml', default_value=str(default_map_yaml)),
        DeclareLaunchArgument('traj_csv', default_value=str(default_traj_csv)),
        DeclareLaunchArgument('map_topic', default_value='/rtabmap/grid_prob_map'),
        DeclareLaunchArgument('raw_odom_topic', default_value='/utlidar/robot_odom'),
        DeclareLaunchArgument('aligned_odom_topic', default_value='/trav_nav/aligned_odom'),
        DeclareLaunchArgument('planned_path_topic', default_value='/trav_nav/planned_path'),
        DeclareLaunchArgument('actual_path_topic', default_value='/trav_nav/actual_path'),
        DeclareLaunchArgument('goal_topic', default_value='/goal_pose'),
        DeclareLaunchArgument('status_topic', default_value='/trav_nav/status'),
        DeclareLaunchArgument('overlay_topic', default_value='/trav_nav/global_map_overlay'),
        DeclareLaunchArgument('overlay_png', default_value=str(default_overlay_png)),
        DeclareLaunchArgument('actual_path_csv', default_value=str(default_actual_csv)),
        DeclareLaunchArgument('summary_path', default_value=str(default_summary)),
        DeclareLaunchArgument('image_topic', default_value='/camera/color/image_raw'),
        DeclareLaunchArgument('control_mode', default_value='unitree'),
        DeclareLaunchArgument('keyboard_enabled', default_value='false'),
        DeclareLaunchArgument('start_mode', default_value='auto'),
        DeclareLaunchArgument('publish_intermediate_goals', default_value='true'),
        DeclareLaunchArgument('waypoint_spacing_m', default_value='0.8'),
        DeclareLaunchArgument('waypoint_tolerance_m', default_value='0.35'),
        DeclareLaunchArgument('path_sample_dist_m', default_value='0.05'),
        DeclareLaunchArgument('goal_republish_sec', default_value='1.0'),
        DeclareLaunchArgument('shutdown_on_completion', default_value='true'),
        DeclareLaunchArgument('shutdown_delay_sec', default_value='0.5'),
        DeclareLaunchArgument('inflation_radius', default_value='0.20'),
        DeclareLaunchArgument('image_timeout_sec', default_value='0.5'),
        DeclareLaunchArgument('odom_timeout_sec', default_value='0.5'),
        DeclareLaunchArgument('rviz', default_value='false'),
    ]

    nodes = [
        LogInfo(msg=['trav_mapping map: ', LaunchConfiguration('map_yaml')]),
        LogInfo(msg=['trav_mapping route: ', LaunchConfiguration('traj_csv')]),
        Node(
            package='go2_research_suite',
            executable='simple_map_server_node',
            name='trav_map_server',
            output='screen',
            parameters=[{
                'yaml_filename': LaunchConfiguration('map_yaml'),
                'map_topic': '/map',
            }],
        ),
        Node(
            package='go2_research_suite',
            executable='map_relay_node',
            name='trav_map_relay',
            output='screen',
            parameters=[{
                'map_in': '/map',
                'map_out': LaunchConfiguration('map_topic'),
            }],
        ),
        Node(
            package='go2_research_suite',
            executable='trav_route_manager_node',
            name='trav_route_manager',
            output='screen',
            on_exit=Shutdown(reason='trav_mapping route manager exited.'),
            parameters=[{
                'traj_csv': LaunchConfiguration('traj_csv'),
                'raw_odom_topic': LaunchConfiguration('raw_odom_topic'),
                'aligned_odom_topic': LaunchConfiguration('aligned_odom_topic'),
                'planned_path_topic': LaunchConfiguration('planned_path_topic'),
                'actual_path_topic': LaunchConfiguration('actual_path_topic'),
                'goal_topic': LaunchConfiguration('goal_topic'),
                'status_topic': LaunchConfiguration('status_topic'),
                'waypoint_spacing_m': ParameterValue(LaunchConfiguration('waypoint_spacing_m'), value_type=float),
                'waypoint_tolerance_m': ParameterValue(LaunchConfiguration('waypoint_tolerance_m'), value_type=float),
                'path_sample_dist_m': ParameterValue(LaunchConfiguration('path_sample_dist_m'), value_type=float),
                'goal_republish_sec': ParameterValue(LaunchConfiguration('goal_republish_sec'), value_type=float),
                'publish_intermediate_goals': ParameterValue(LaunchConfiguration('publish_intermediate_goals'), value_type=bool),
                'shutdown_on_completion': ParameterValue(LaunchConfiguration('shutdown_on_completion'), value_type=bool),
                'shutdown_delay_sec': ParameterValue(LaunchConfiguration('shutdown_delay_sec'), value_type=float),
                'aligned_odom_qos_lifespan_sec': ParameterValue(LaunchConfiguration('odom_timeout_sec'), value_type=float),
                'summary_path': LaunchConfiguration('summary_path'),
                'actual_path_csv': LaunchConfiguration('actual_path_csv'),
            }],
        ),
        Node(
            package='vision_obstacle_detection',
            executable='vision_obstacle_detection_node',
            name='trav_a_star_controller',
            output='screen',
            parameters=[{
                'control_mode': LaunchConfiguration('control_mode'),
                'map_topic': LaunchConfiguration('map_topic'),
                'odom_topic': LaunchConfiguration('aligned_odom_topic'),
                'goal_topic': LaunchConfiguration('goal_topic'),
                'allow_unknown': False,
                'enable_simplify': True,
                'inflation_radius': ParameterValue(LaunchConfiguration('inflation_radius'), value_type=float),
                'keyboard_enabled': ParameterValue(LaunchConfiguration('keyboard_enabled'), value_type=bool),
                'start_mode': LaunchConfiguration('start_mode'),
                'rgb_topic': LaunchConfiguration('image_topic'),
                'image_timeout_sec': ParameterValue(LaunchConfiguration('image_timeout_sec'), value_type=float),
                'odom_timeout_sec': ParameterValue(LaunchConfiguration('odom_timeout_sec'), value_type=float),
            }],
        ),
        Node(
            package='go2_research_suite',
            executable='trav_map_overlay_node',
            name='trav_map_overlay',
            output='screen',
            parameters=[{
                'map_topic': LaunchConfiguration('map_topic'),
                'planned_path_topic': LaunchConfiguration('planned_path_topic'),
                'actual_path_topic': LaunchConfiguration('actual_path_topic'),
                'current_goal_topic': LaunchConfiguration('goal_topic'),
                'overlay_image_topic': LaunchConfiguration('overlay_topic'),
                'output_png': LaunchConfiguration('overlay_png'),
            }],
        ),
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            output='screen',
            arguments=['-d', str(rviz_cfg)],
            condition=IfCondition(LaunchConfiguration('rviz')),
        ),
    ]

    return LaunchDescription(args + nodes)
