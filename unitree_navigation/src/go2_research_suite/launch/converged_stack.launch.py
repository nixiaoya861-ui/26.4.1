from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, OpaqueFunction
from launch.conditions import IfCondition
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


def _rviz_node(repo_root: Path):
    rviz_cfg = repo_root / 'unitree_navigation' / 'src' / 'go2_research_suite' / 'rviz' / 'offline_research.rviz'
    return Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', str(rviz_cfg)],
        condition=IfCondition(LaunchConfiguration('rviz')),
    )


def _runtime_nodes(_context):
    repo_root = _find_repo_root()
    preset = LaunchConfiguration('preset')
    preset_value = _context.perform_substitution(preset).strip().lower()

    go2_launch_dir = repo_root / 'unitree_navigation' / 'src' / 'go2_research_suite' / 'launch'
    offline_launch = repo_root / 'unitree_navigation' / 'src' / 'go2_offline_benchmark' / 'launch' / 'offline_video_benchmark.launch.py'

    nodes = [LogInfo(msg=['converged preset: ', preset])]

    if preset_value == 'sim_trav':
        nodes.append(
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(go2_launch_dir / 'simulated_trav_mapping_go2.launch.py')),
                launch_arguments={
                    'map_yaml': LaunchConfiguration('map_yaml'),
                    'traj_csv': LaunchConfiguration('traj_csv'),
                    'control_mode': LaunchConfiguration('control_mode'),
                    'image_timeout_sec': LaunchConfiguration('image_timeout_sec'),
                    'odom_timeout_sec': LaunchConfiguration('odom_timeout_sec'),
                    'shutdown_on_completion': LaunchConfiguration('shutdown_on_completion'),
                    'shutdown_delay_sec': LaunchConfiguration('shutdown_delay_sec'),
                    'rviz': LaunchConfiguration('rviz'),
                }.items(),
            )
        )
        return nodes

    if preset_value == 'trav_real':
        nodes.append(
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(go2_launch_dir / 'trav_mapping_go2.launch.py')),
                launch_arguments={
                    'map_yaml': LaunchConfiguration('map_yaml'),
                    'traj_csv': LaunchConfiguration('traj_csv'),
                    'raw_odom_topic': LaunchConfiguration('raw_odom_topic'),
                    'goal_topic': LaunchConfiguration('goal_topic'),
                    'image_topic': LaunchConfiguration('image_topic'),
                    'control_mode': LaunchConfiguration('control_mode'),
                    'keyboard_enabled': LaunchConfiguration('keyboard_enabled'),
                    'start_mode': LaunchConfiguration('start_mode'),
                    'publish_intermediate_goals': LaunchConfiguration('publish_intermediate_goals'),
                    'waypoint_spacing_m': LaunchConfiguration('waypoint_spacing_m'),
                    'waypoint_tolerance_m': LaunchConfiguration('waypoint_tolerance_m'),
                    'inflation_radius': LaunchConfiguration('inflation_radius'),
                    'overlay_png': LaunchConfiguration('overlay_png'),
                    'actual_path_csv': LaunchConfiguration('actual_path_csv'),
                    'summary_path': LaunchConfiguration('summary_path'),
                    'image_timeout_sec': LaunchConfiguration('image_timeout_sec'),
                    'odom_timeout_sec': LaunchConfiguration('odom_timeout_sec'),
                    'shutdown_on_completion': LaunchConfiguration('shutdown_on_completion'),
                    'shutdown_delay_sec': LaunchConfiguration('shutdown_delay_sec'),
                    'rviz': LaunchConfiguration('rviz'),
                }.items(),
            )
        )
        return nodes

    if preset_value == 'offline_video_analysis':
        nodes.append(
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(offline_launch)),
                launch_arguments={
                    'video_path': LaunchConfiguration('video_path'),
                    'output_csv': LaunchConfiguration('output_csv'),
                    'goal_topic': LaunchConfiguration('goal_topic'),
                    'rviz': LaunchConfiguration('rviz'),
                    'enable_augmentor': LaunchConfiguration('enable_augmentor'),
                    'augmentor_mode': LaunchConfiguration('augmentor_mode'),
                    'enable_delay': LaunchConfiguration('enable_delay'),
                    'delay_target': LaunchConfiguration('delay_target'),
                    'delay_ms': LaunchConfiguration('delay_ms'),
                    'jitter_ms': LaunchConfiguration('jitter_ms'),
                    'drop_rate': LaunchConfiguration('drop_rate'),
                    'use_video_mapping': 'true',
                    'save_generated_map': 'true',
                    'generated_map_prefix': LaunchConfiguration('generated_map_prefix'),
                    'image_timeout_sec': LaunchConfiguration('image_timeout_sec'),
                    'odom_timeout_sec': LaunchConfiguration('odom_timeout_sec'),
                    'zero_dce_weights': LaunchConfiguration('zero_dce_weights'),
                    'zero_dce_device': LaunchConfiguration('zero_dce_device'),
                    'zero_dce_scale_factor': LaunchConfiguration('zero_dce_scale_factor'),
                    'zero_dce_blend_alpha': LaunchConfiguration('zero_dce_blend_alpha'),
                    'zero_dce_fallback_to_classic': LaunchConfiguration('zero_dce_fallback_to_classic'),
                }.items(),
            )
        )
        return nodes

    if preset_value == 'real_rtabmap':
        nodes.extend([
            LogInfo(msg='Preset real_rtabmap assumes the camera/odom sync and RTAB-Map mapper are already running externally.'),
            LogInfo(msg=['Expecting map on ', LaunchConfiguration('map_topic'),
                         ', raw odom on ', LaunchConfiguration('rtabmap_odom_topic'),
                         ', image on ', LaunchConfiguration('image_topic')]),
            Node(
                package='go2_research_suite',
                executable='tf_odom_adapter_node',
                name='tf_odom_adapter',
                output='screen',
                parameters=[{
                    'input_topic': LaunchConfiguration('rtabmap_odom_topic'),
                    'output_topic': LaunchConfiguration('nav_odom_topic'),
                    'target_frame': 'map',
                    'fallback_source_frame': 'odom',
                    'use_latest_tf': True,
                    'odom_qos_lifespan_sec': ParameterValue(LaunchConfiguration('odom_timeout_sec'), value_type=float),
                }],
            ),
            Node(
                package='vision_obstacle_detection',
                executable='vision_obstacle_detection_node',
                name='converged_a_star_controller',
                output='screen',
                parameters=[{
                    'control_mode': LaunchConfiguration('control_mode'),
                    'cmd_vel_topic': LaunchConfiguration('cmd_vel_topic'),
                    'map_topic': LaunchConfiguration('map_topic'),
                    'odom_topic': LaunchConfiguration('nav_odom_topic'),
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
            _rviz_node(repo_root),
        ])
        return nodes

    raise RuntimeError(
        f'Unknown converged preset "{preset_value}". Expected one of '
        'real_rtabmap, trav_real, sim_trav, offline_video_analysis.'
    )


def generate_launch_description() -> LaunchDescription:
    repo_root = _find_repo_root()
    default_map_yaml = repo_root / 'trav_mapping' / 'outputs' / 'trav_map.yaml'
    default_traj_csv = repo_root / 'trav_mapping' / 'outputs' / 'traj.csv'
    default_overlay_png = repo_root / 'trav_mapping' / 'outputs' / 'global_map_go2.png'
    default_actual_csv = repo_root / 'trav_mapping' / 'outputs' / 'go2_actual_path.csv'
    default_summary = repo_root / 'trav_mapping' / 'outputs' / 'go2_mission_summary.json'

    args = [
        DeclareLaunchArgument(
            'preset',
            default_value='sim_trav',
            description='One of: real_rtabmap, trav_real, sim_trav, offline_video_analysis',
        ),
        DeclareLaunchArgument('map_yaml', default_value=str(default_map_yaml)),
        DeclareLaunchArgument('traj_csv', default_value=str(default_traj_csv)),
        DeclareLaunchArgument('overlay_png', default_value=str(default_overlay_png)),
        DeclareLaunchArgument('actual_path_csv', default_value=str(default_actual_csv)),
        DeclareLaunchArgument('summary_path', default_value=str(default_summary)),
        DeclareLaunchArgument('control_mode', default_value='twist'),
        DeclareLaunchArgument('cmd_vel_topic', default_value='/cmd_vel'),
        DeclareLaunchArgument('goal_topic', default_value='/goal_pose'),
        DeclareLaunchArgument('image_topic', default_value='/camera/color/image_raw'),
        DeclareLaunchArgument('raw_odom_topic', default_value='/utlidar/robot_odom'),
        DeclareLaunchArgument('rtabmap_odom_topic', default_value='/robot_odom_fixed'),
        DeclareLaunchArgument('nav_odom_topic', default_value='/nav/odom_in_map'),
        DeclareLaunchArgument('map_topic', default_value='/rtabmap/grid_prob_map'),
        DeclareLaunchArgument('keyboard_enabled', default_value='false'),
        DeclareLaunchArgument('start_mode', default_value='auto'),
        DeclareLaunchArgument('publish_intermediate_goals', default_value='true'),
        DeclareLaunchArgument('waypoint_spacing_m', default_value='0.8'),
        DeclareLaunchArgument('waypoint_tolerance_m', default_value='0.35'),
        DeclareLaunchArgument('shutdown_on_completion', default_value='true'),
        DeclareLaunchArgument('shutdown_delay_sec', default_value='0.5'),
        DeclareLaunchArgument('inflation_radius', default_value='0.20'),
        DeclareLaunchArgument('image_timeout_sec', default_value='0.5'),
        DeclareLaunchArgument('odom_timeout_sec', default_value='0.5'),
        DeclareLaunchArgument('rviz', default_value='false'),
        DeclareLaunchArgument('video_path', default_value='/home/xiaoya/scenario.mp4'),
        DeclareLaunchArgument('output_csv', default_value='./runs/metrics.csv'),
        DeclareLaunchArgument('enable_augmentor', default_value='true'),
        DeclareLaunchArgument('augmentor_mode', default_value='classic'),
        DeclareLaunchArgument('enable_delay', default_value='false'),
        DeclareLaunchArgument('delay_target', default_value='image'),
        DeclareLaunchArgument('delay_ms', default_value='0.0'),
        DeclareLaunchArgument('jitter_ms', default_value='0.0'),
        DeclareLaunchArgument('drop_rate', default_value='0.0'),
        DeclareLaunchArgument('generated_map_prefix', default_value='./runs/generated_video_map'),
        DeclareLaunchArgument('zero_dce_weights', default_value=''),
        DeclareLaunchArgument('zero_dce_device', default_value='auto'),
        DeclareLaunchArgument('zero_dce_scale_factor', default_value='12'),
        DeclareLaunchArgument('zero_dce_blend_alpha', default_value='1.0'),
        DeclareLaunchArgument('zero_dce_fallback_to_classic', default_value='true'),
    ]
    return LaunchDescription(args + [OpaqueFunction(function=_runtime_nodes)])
