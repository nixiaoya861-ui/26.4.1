from datetime import datetime
import os

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, Shutdown
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    pkg_share = get_package_share_directory('go2_research_suite')
    map_yaml = os.path.join(pkg_share, 'maps', 'simple.yaml')
    rviz_cfg = os.path.join(pkg_share, 'rviz', 'offline_research.rviz')
    default_out_dir = os.path.join(
        os.path.expanduser('~'),
        'runs',
        'go2_research',
        datetime.now().strftime('%Y%m%d_%H%M%S'),
    )

    try:
        get_package_share_directory('nav2_map_server')
        get_package_share_directory('nav2_lifecycle_manager')
        has_nav2_map_server = True
    except PackageNotFoundError:
        has_nav2_map_server = False

    actual_map_topic = PythonExpression([
        "'/rtabmap/grid_prob_map_corrupt' if '", LaunchConfiguration('enable_corruptor'), "' in ['true','True','1'] else '/rtabmap/grid_prob_map'"
    ])
    actual_odom_topic = PythonExpression([
        "'/odom_delayed' if '", LaunchConfiguration('enable_delay'), "' in ['true','True','1'] else '/odom'"
    ])

    args = [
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
        DeclareLaunchArgument('goals_mode', default_value='random'),
        DeclareLaunchArgument('goals_file', default_value=''),
        DeclareLaunchArgument('benchmark_name', default_value='simple_benchmark'),
        DeclareLaunchArgument('out_dir', default_value=default_out_dir),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('enable_runner', default_value='true'),
        DeclareLaunchArgument('enable_video_bridge', default_value='true'),
        DeclareLaunchArgument('video_path', default_value='/home/xiaoya/scenario.mp4'),
        DeclareLaunchArgument('video_fps', default_value='10.0'),
        DeclareLaunchArgument('video_loop', default_value='true'),
        DeclareLaunchArgument('image_topic', default_value='/camera/color/image_raw'),
        DeclareLaunchArgument('camera_info_topic', default_value='/camera/color/camera_info'),
        DeclareLaunchArgument('frame_id', default_value='camera_link'),
        DeclareLaunchArgument('start_time_offset', default_value='0.0'),
        DeclareLaunchArgument('resize_width', default_value='1280'),
        DeclareLaunchArgument('resize_height', default_value='720'),
        DeclareLaunchArgument('augment_enable', default_value='false'),
        DeclareLaunchArgument('augment_method', default_value='classic'),
        DeclareLaunchArgument('augment_gamma', default_value='1.0'),
        DeclareLaunchArgument('augment_exposure', default_value='1.0'),
        DeclareLaunchArgument('augment_clahe', default_value='false'),
        DeclareLaunchArgument('zero_dce_weights', default_value=''),
        DeclareLaunchArgument('zero_dce_device', default_value='auto'),
        DeclareLaunchArgument('zero_dce_scale_factor', default_value='12'),
        DeclareLaunchArgument('zero_dce_blend_alpha', default_value='1.0'),
        DeclareLaunchArgument('zero_dce_fallback_to_classic', default_value='true'),
        DeclareLaunchArgument('image_timeout_sec', default_value='2.0'),
        DeclareLaunchArgument('odom_timeout_sec', default_value='0.5'),
        DeclareLaunchArgument('vision_min_quality', default_value='0.2'),
        DeclareLaunchArgument('vision_speed_sensitivity', default_value='0.8'),
        DeclareLaunchArgument('vision_yaw_sensitivity', default_value='0.6'),
        DeclareLaunchArgument('vision_stop_threshold', default_value='0.12'),
    ]

    nodes = [
        LogInfo(msg='Using nav2_map_server for /map publication.') if has_nav2_map_server else LogInfo(msg='nav2_map_server not found; falling back to go2_research_suite/simple_map_server_node.'),
    ]

    if has_nav2_map_server:
        nodes.extend([
            Node(
                package='nav2_map_server',
                executable='map_server',
                name='map_server',
                output='screen',
                parameters=[{'yaml_filename': map_yaml}],
            ),
            Node(
                package='nav2_lifecycle_manager',
                executable='lifecycle_manager',
                name='lifecycle_manager_map_server',
                output='screen',
                parameters=[{
                    'autostart': True,
                    'node_names': ['map_server'],
                }],
            ),
        ])
    else:
        nodes.append(
            Node(
                package='go2_research_suite',
                executable='simple_map_server_node',
                name='simple_map_server',
                output='screen',
                parameters=[{'yaml_filename': map_yaml, 'map_topic': '/map'}],
            )
        )

    nodes.extend([
        Node(
            package='video_bridge',
            executable='video_to_ros_image',
            name='video_to_ros_image',
            output='screen',
            condition=IfCondition(LaunchConfiguration('enable_video_bridge')),
            parameters=[{
                'video_path': LaunchConfiguration('video_path'),
                'fps': ParameterValue(LaunchConfiguration('video_fps'), value_type=float),
                'loop': ParameterValue(LaunchConfiguration('video_loop'), value_type=bool),
                'frame_id': LaunchConfiguration('frame_id'),
                'image_topic': LaunchConfiguration('image_topic'),
                'info_topic': LaunchConfiguration('camera_info_topic'),
                'image_qos_lifespan_sec': ParameterValue(LaunchConfiguration('image_timeout_sec'), value_type=float),
                'start_time_offset': ParameterValue(LaunchConfiguration('start_time_offset'), value_type=float),
                'resize_width': ParameterValue(LaunchConfiguration('resize_width'), value_type=int),
                'resize_height': ParameterValue(LaunchConfiguration('resize_height'), value_type=int),
                'augment.enable': ParameterValue(LaunchConfiguration('augment_enable'), value_type=bool),
                'augment.method': LaunchConfiguration('augment_method'),
                'augment.gamma': ParameterValue(LaunchConfiguration('augment_gamma'), value_type=float),
                'augment.exposure': ParameterValue(LaunchConfiguration('augment_exposure'), value_type=float),
                'augment.clahe': ParameterValue(LaunchConfiguration('augment_clahe'), value_type=bool),
                'augment.zero_dce_weights': LaunchConfiguration('zero_dce_weights'),
                'augment.zero_dce_device': LaunchConfiguration('zero_dce_device'),
                'augment.zero_dce_scale_factor': ParameterValue(LaunchConfiguration('zero_dce_scale_factor'), value_type=int),
                'augment.zero_dce_blend_alpha': ParameterValue(LaunchConfiguration('zero_dce_blend_alpha'), value_type=float),
                'augment.zero_dce_fallback_to_classic': ParameterValue(LaunchConfiguration('zero_dce_fallback_to_classic'), value_type=bool),
            }],
        ),
        Node(
            package='go2_research_suite',
            executable='map_relay_node',
            name='map_relay',
            output='screen',
            parameters=[{'map_in': '/map', 'map_out': '/rtabmap/grid_prob_map'}],
        ),
        Node(
            package='go2_research_suite',
            executable='map_corruptor_node',
            name='map_corruptor',
            output='screen',
            condition=IfCondition(LaunchConfiguration('enable_corruptor')),
            parameters=[{
                'map_in': '/rtabmap/grid_prob_map',
                'map_out': '/rtabmap/grid_prob_map_corrupt',
                'fn_rate': LaunchConfiguration('fn_rate'),
                'fp_rate': LaunchConfiguration('fp_rate'),
                'region_mask': LaunchConfiguration('region_mask'),
                'seed': LaunchConfiguration('seed'),
            }],
        ),
        Node(
            package='go2_research_suite',
            executable='fake_base_node',
            name='fake_base',
            output='screen',
            parameters=[{
                'cmd_vel_topic': '/cmd_vel',
                'odom_topic': '/odom',
                'odom_qos_lifespan_sec': ParameterValue(LaunchConfiguration('odom_timeout_sec'), value_type=float),
            }],
        ),
        Node(
            package='go2_research_suite',
            executable='delay_injector_node',
            name='delay_injector',
            output='screen',
            condition=IfCondition(LaunchConfiguration('enable_delay')),
            parameters=[{
                'odom_in': '/odom',
                'odom_out': '/odom_delayed',
                'delay_ms': LaunchConfiguration('delay_ms'),
                'jitter_ms': LaunchConfiguration('jitter_ms'),
                'drop_rate': LaunchConfiguration('drop_rate'),
                'seed': LaunchConfiguration('seed'),
                'odom_qos_lifespan_sec': ParameterValue(LaunchConfiguration('odom_timeout_sec'), value_type=float),
            }],
        ),
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='map_to_odom_tf',
            output='screen',
            arguments=['--x', '0', '--y', '0', '--z', '0', '--roll', '0', '--pitch', '0', '--yaw', '0', '--frame-id', 'map', '--child-frame-id', 'odom'],
        ),
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='base_to_camera_tf',
            output='screen',
            arguments=['--x', '0.2', '--y', '0.0', '--z', '0.15', '--qx', '0.0', '--qy', '0.0', '--qz', '0.0', '--qw', '1.0', '--frame-id', 'base_link', '--child-frame-id', LaunchConfiguration('frame_id')],
        ),
        Node(
            package='vision_obstacle_detection',
            executable='vision_obstacle_detection_node',
            name='a_star_node',
            output='screen',
            parameters=[{
                'control_mode': 'twist',
                'cmd_vel_topic': '/cmd_vel',
                'map_topic': actual_map_topic,
                'odom_topic': actual_odom_topic,
                'goal_topic': '/goal_pose',
                'keyboard_enabled': False,
                'start_mode': 'auto',
                'rgb_topic': LaunchConfiguration('image_topic'),
                'image_timeout_sec': ParameterValue(LaunchConfiguration('image_timeout_sec'), value_type=float),
                'odom_timeout_sec': ParameterValue(LaunchConfiguration('odom_timeout_sec'), value_type=float),
                'vision_min_quality': ParameterValue(LaunchConfiguration('vision_min_quality'), value_type=float),
                'vision_speed_sensitivity': ParameterValue(LaunchConfiguration('vision_speed_sensitivity'), value_type=float),
                'vision_yaw_sensitivity': ParameterValue(LaunchConfiguration('vision_yaw_sensitivity'), value_type=float),
                'vision_stop_threshold': ParameterValue(LaunchConfiguration('vision_stop_threshold'), value_type=float),
            }],
        ),
        Node(
            package='go2_research_suite',
            executable='metrics_logger_node',
            name='metrics_logger',
            output='screen',
            parameters=[{
                'odom_topic': actual_odom_topic,
                'map_topic': actual_map_topic,
                'goal_topic': '/goal_pose',
                'cmd_vel_topic': '/cmd_vel',
                'path_topic': '/a_star_path',
                'image_topic': LaunchConfiguration('image_topic'),
                'image_timeout_sec': ParameterValue(LaunchConfiguration('image_timeout_sec'), value_type=float),
                'out_dir': LaunchConfiguration('out_dir'),
                'delay_ms': LaunchConfiguration('delay_ms'),
                'jitter_ms': LaunchConfiguration('jitter_ms'),
                'drop_rate': LaunchConfiguration('drop_rate'),
                'fn_rate': LaunchConfiguration('fn_rate'),
                'fp_rate': LaunchConfiguration('fp_rate'),
                'seed': LaunchConfiguration('seed'),
                'enable_delay': LaunchConfiguration('enable_delay'),
                'enable_corruptor': LaunchConfiguration('enable_corruptor'),
                'goals_mode': LaunchConfiguration('goals_mode'),
                'goals_file': LaunchConfiguration('goals_file'),
                'benchmark_name': LaunchConfiguration('benchmark_name'),
                'video_path': LaunchConfiguration('video_path'),
                'video_fps': ParameterValue(LaunchConfiguration('video_fps'), value_type=float),
                'video_loop': ParameterValue(LaunchConfiguration('video_loop'), value_type=bool),
                'augment_enable': ParameterValue(LaunchConfiguration('augment_enable'), value_type=bool),
                'augment_method': LaunchConfiguration('augment_method'),
                'augment_gamma': ParameterValue(LaunchConfiguration('augment_gamma'), value_type=float),
                'augment_exposure': ParameterValue(LaunchConfiguration('augment_exposure'), value_type=float),
                'augment_clahe': ParameterValue(LaunchConfiguration('augment_clahe'), value_type=bool),
                'zero_dce_weights': LaunchConfiguration('zero_dce_weights'),
                'zero_dce_device': LaunchConfiguration('zero_dce_device'),
                'zero_dce_scale_factor': ParameterValue(LaunchConfiguration('zero_dce_scale_factor'), value_type=int),
                'zero_dce_blend_alpha': ParameterValue(LaunchConfiguration('zero_dce_blend_alpha'), value_type=float),
                'zero_dce_fallback_to_classic': ParameterValue(LaunchConfiguration('zero_dce_fallback_to_classic'), value_type=bool),
                'vision_min_quality': ParameterValue(LaunchConfiguration('vision_min_quality'), value_type=float),
                'vision_speed_sensitivity': ParameterValue(LaunchConfiguration('vision_speed_sensitivity'), value_type=float),
                'vision_yaw_sensitivity': ParameterValue(LaunchConfiguration('vision_yaw_sensitivity'), value_type=float),
                'vision_stop_threshold': ParameterValue(LaunchConfiguration('vision_stop_threshold'), value_type=float),
            }],
        ),
        Node(
            package='go2_research_suite',
            executable='episode_runner_node',
            name='episode_runner',
            output='screen',
            condition=IfCondition(LaunchConfiguration('enable_runner')),
            on_exit=Shutdown(reason='Offline research episodes finished.'),
            parameters=[{
                'num_episodes': LaunchConfiguration('num_episodes'),
                'seed': LaunchConfiguration('seed'),
                'goals_mode': LaunchConfiguration('goals_mode'),
                'goals_file': LaunchConfiguration('goals_file'),
                'benchmark_name': LaunchConfiguration('benchmark_name'),
                'goal_topic': '/goal_pose',
                'map_topic': actual_map_topic,
                'odom_topic': actual_odom_topic,
                'out_dir': LaunchConfiguration('out_dir'),
            }],
        ),
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            output='screen',
            arguments=['-d', rviz_cfg],
            condition=IfCondition(LaunchConfiguration('rviz')),
        ),
    ])
    return LaunchDescription(args + nodes)
