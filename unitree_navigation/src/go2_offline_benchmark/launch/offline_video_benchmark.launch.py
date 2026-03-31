import os

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _as_bool(value: str) -> bool:
    return str(value).lower() in ('true', '1', 'yes', 'on')


def _runtime_nodes(context, has_nav2: bool):
    image_topic = context.perform_substitution(LaunchConfiguration('image_topic'))
    camera_info_topic = context.perform_substitution(LaunchConfiguration('camera_info_topic'))
    augmented_image_topic = context.perform_substitution(LaunchConfiguration('augmented_image_topic'))
    delayed_image_topic = context.perform_substitution(LaunchConfiguration('delayed_image_topic'))
    delayed_odom_topic = context.perform_substitution(LaunchConfiguration('delayed_odom_topic'))
    delayed_cmd_vel_topic = context.perform_substitution(LaunchConfiguration('delayed_cmd_vel_topic'))
    vision_image_topic = context.perform_substitution(LaunchConfiguration('vision_image_topic'))
    enable_augmentor = _as_bool(context.perform_substitution(LaunchConfiguration('enable_augmentor')))
    enable_delay = _as_bool(context.perform_substitution(LaunchConfiguration('enable_delay')))
    delay_target = context.perform_substitution(LaunchConfiguration('delay_target'))
    rviz = _as_bool(context.perform_substitution(LaunchConfiguration('rviz')))
    use_video_mapping = _as_bool(context.perform_substitution(LaunchConfiguration('use_video_mapping')))
    save_generated_map = _as_bool(context.perform_substitution(LaunchConfiguration('save_generated_map')))

    image_after_aug = augmented_image_topic if enable_augmentor else image_topic
    pipeline_image_topic = delayed_image_topic if enable_delay and delay_target == 'image' else image_after_aug
    final_image_topic = pipeline_image_topic if vision_image_topic == '__auto__' else vision_image_topic
    final_odom_topic = delayed_odom_topic if enable_delay and delay_target == 'odom' else '/odom'
    fake_base_cmd_topic = delayed_cmd_vel_topic if enable_delay and delay_target == 'cmd_vel' else '/cmd_vel'
    metrics_cmd_topic = fake_base_cmd_topic

    if delay_target == 'image':
        delay_input_topic = image_after_aug
        delay_output_topic = delayed_image_topic
        delay_message_type = 'image'
    elif delay_target == 'odom':
        delay_input_topic = '/odom'
        delay_output_topic = delayed_odom_topic
        delay_message_type = 'odom'
    else:
        delay_input_topic = '/cmd_vel'
        delay_output_topic = delayed_cmd_vel_topic
        delay_message_type = 'twist'

    nodes = [
        Node(
            package='go2_offline_benchmark',
            executable='video_image_publisher',
            name='video_image_publisher',
            output='screen',
            parameters=[{
                'video_path': LaunchConfiguration('video_path'),
                'fps': ParameterValue(LaunchConfiguration('video_fps'), value_type=float),
                'loop': ParameterValue(LaunchConfiguration('video_loop'), value_type=bool),
                'frame_id': LaunchConfiguration('frame_id'),
                'image_topic': image_topic,
                'camera_info_topic': camera_info_topic,
                'queue_size': ParameterValue(LaunchConfiguration('queue_size'), value_type=int),
                'image_qos_lifespan_sec': ParameterValue(LaunchConfiguration('image_timeout_sec'), value_type=float),
            }],
        ),
    ]

    if enable_augmentor:
        nodes.append(
            Node(
                package='go2_offline_benchmark',
                executable='lighting_augmentor',
                name='lighting_augmentor',
                output='screen',
                parameters=[{
                    'image_topic_in': image_topic,
                    'image_topic_out': augmented_image_topic,
                    'mode': LaunchConfiguration('augmentor_mode'),
                    'gamma': ParameterValue(LaunchConfiguration('gamma'), value_type=float),
                    'brightness': ParameterValue(LaunchConfiguration('brightness'), value_type=float),
                    'contrast': ParameterValue(LaunchConfiguration('contrast'), value_type=float),
                    'gaussian_noise_std': ParameterValue(LaunchConfiguration('gaussian_noise_std'), value_type=float),
                    'glare_patch_intensity': ParameterValue(LaunchConfiguration('glare_patch_intensity'), value_type=float),
                    'glare_patch_size': ParameterValue(LaunchConfiguration('glare_patch_size'), value_type=float),
                    'glare_patch_x': ParameterValue(LaunchConfiguration('glare_patch_x'), value_type=float),
                    'glare_patch_y': ParameterValue(LaunchConfiguration('glare_patch_y'), value_type=float),
                    'flicker_freq': ParameterValue(LaunchConfiguration('flicker_freq'), value_type=float),
                    'flicker_amp': ParameterValue(LaunchConfiguration('flicker_amp'), value_type=float),
                    'zero_dce_weights': LaunchConfiguration('zero_dce_weights'),
                    'zero_dce_device': LaunchConfiguration('zero_dce_device'),
                    'zero_dce_scale_factor': ParameterValue(LaunchConfiguration('zero_dce_scale_factor'), value_type=int),
                    'zero_dce_blend_alpha': ParameterValue(LaunchConfiguration('zero_dce_blend_alpha'), value_type=float),
                    'zero_dce_fallback_to_classic': ParameterValue(LaunchConfiguration('zero_dce_fallback_to_classic'), value_type=bool),
                    'queue_size': ParameterValue(LaunchConfiguration('queue_size'), value_type=int),
                    'image_qos_lifespan_sec': ParameterValue(LaunchConfiguration('image_timeout_sec'), value_type=float),
                }],
            )
        )

    if enable_delay:
        nodes.append(
            Node(
                package='go2_offline_benchmark',
                executable='delay_injector',
                name='delay_injector',
                output='screen',
                parameters=[{
                    'message_type': delay_message_type,
                    'input_topic': delay_input_topic,
                    'output_topic': delay_output_topic,
                    'delay_ms': ParameterValue(LaunchConfiguration('delay_ms'), value_type=float),
                    'jitter_ms': ParameterValue(LaunchConfiguration('jitter_ms'), value_type=float),
                    'drop_rate': ParameterValue(LaunchConfiguration('drop_rate'), value_type=float),
                    'queue_size': ParameterValue(LaunchConfiguration('queue_size'), value_type=int),
                    'image_qos_lifespan_sec': ParameterValue(LaunchConfiguration('image_timeout_sec'), value_type=float),
                    'odom_qos_lifespan_sec': ParameterValue(LaunchConfiguration('odom_timeout_sec'), value_type=float),
                }],
            )
        )

    if use_video_mapping:
        nodes.extend([
            LogInfo(msg='Using video-driven mapping/localization mode.'),
            LogInfo(msg='This mode replays a prerecorded video and is not command-closed-loop with /cmd_vel.'),
            LogInfo(msg='Use go2_research_suite/simulated_trav_mapping_go2.launch.py or converged_stack.launch.py preset:=sim_trav for controller closed-loop validation.'),
            Node(
                package='go2_offline_benchmark',
                executable='video_map_localizer',
                name='video_map_localizer',
                output='screen',
                parameters=[{
                    'image_topic': final_image_topic,
                    'camera_info_topic': camera_info_topic,
                    'map_topic': '/rtabmap/grid_prob_map',
                    'odom_topic': '/odom',
                    'map_size_m': ParameterValue(LaunchConfiguration('video_map_size_m'), value_type=float),
                    'resolution': ParameterValue(LaunchConfiguration('video_map_resolution'), value_type=float),
                    'origin_x': ParameterValue(LaunchConfiguration('video_map_origin_x'), value_type=float),
                    'origin_y': ParameterValue(LaunchConfiguration('video_map_origin_y'), value_type=float),
                    'initial_x': ParameterValue(LaunchConfiguration('video_initial_x'), value_type=float),
                    'initial_y': ParameterValue(LaunchConfiguration('video_initial_y'), value_type=float),
                    'initial_yaw': ParameterValue(LaunchConfiguration('video_initial_yaw'), value_type=float),
                    'image_qos_lifespan_sec': ParameterValue(LaunchConfiguration('image_timeout_sec'), value_type=float),
                    'odom_qos_lifespan_sec': ParameterValue(LaunchConfiguration('odom_timeout_sec'), value_type=float),
                }],
            ),
        ])
        if save_generated_map:
            nodes.append(
                Node(
                    package='go2_offline_benchmark',
                    executable='occupancy_grid_map_saver',
                    name='occupancy_grid_map_saver',
                    output='screen',
                    parameters=[{
                        'map_topic': '/rtabmap/grid_prob_map',
                        'output_prefix': LaunchConfiguration('generated_map_prefix'),
                        'min_known_cells': ParameterValue(LaunchConfiguration('generated_map_min_known_cells'), value_type=int),
                    }],
                )
            )
    else:
        if has_nav2:
            nodes.extend([
                LogInfo(msg='Using nav2_map_server for static /map publication.'),
                Node(
                    package='nav2_map_server',
                    executable='map_server',
                    name='map_server',
                    output='screen',
                    parameters=[{'yaml_filename': LaunchConfiguration('map_yaml')}],
                ),
                Node(
                    package='nav2_lifecycle_manager',
                    executable='lifecycle_manager',
                    name='lifecycle_manager_map_server',
                    output='screen',
                    parameters=[{'autostart': True, 'node_names': ['map_server']}],
                ),
            ])
        else:
            nodes.extend([
                LogInfo(msg='nav2_map_server not found; using go2_offline_benchmark/simple_map_server_node.'),
                Node(
                    package='go2_offline_benchmark',
                    executable='simple_map_server_node',
                    name='simple_map_server',
                    output='screen',
                    parameters=[{'yaml_filename': LaunchConfiguration('map_yaml'), 'map_topic': '/map'}],
                ),
            ])
        nodes.extend([
            Node(
                package='go2_offline_benchmark',
                executable='map_relay_node',
                name='map_relay',
                output='screen',
                parameters=[{'map_in': '/map', 'map_out': '/rtabmap/grid_prob_map'}],
            ),
            Node(
                package='go2_offline_benchmark',
                executable='fake_base_node',
                name='fake_base',
                output='screen',
                parameters=[{
                    'cmd_vel_topic': fake_base_cmd_topic,
                    'odom_topic': '/odom',
                    'odom_qos_lifespan_sec': ParameterValue(LaunchConfiguration('odom_timeout_sec'), value_type=float),
                }],
            ),
        ])

    nodes.extend([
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
            arguments=['--x', '0.2', '--y', '0.0', '--z', '0.15', '--qx', '0.0', '--qy', '0.0', '--qz', '0.0', '--qw', '1.0', '--frame-id', 'base_link', '--child-frame-id', 'camera_link'],
        ),
        Node(
            package='vision_obstacle_detection',
            executable='vision_obstacle_detection_node',
            name='vision_obstacle_detection_node',
            output='screen',
            parameters=[{
                'control_mode': 'twist',
                'cmd_vel_topic': '/cmd_vel',
                'map_topic': '/rtabmap/grid_prob_map',
                'odom_topic': final_odom_topic,
                'goal_topic': LaunchConfiguration('goal_topic'),
                'keyboard_enabled': False,
                'start_mode': 'auto',
                'rgb_topic': final_image_topic,
                'image_timeout_sec': ParameterValue(LaunchConfiguration('image_timeout_sec'), value_type=float),
                'odom_timeout_sec': ParameterValue(LaunchConfiguration('odom_timeout_sec'), value_type=float),
            }],
        ),
        Node(
            package='go2_offline_benchmark',
            executable='metrics_logger',
            name='metrics_logger',
            output='screen',
            parameters=[{
                'output_csv': LaunchConfiguration('output_csv'),
                'odom_topic': final_odom_topic,
                'map_topic': '/rtabmap/grid_prob_map',
                'cmd_vel_topic': metrics_cmd_topic,
                'path_topic': '/a_star_path',
                'goal_topic': LaunchConfiguration('goal_topic'),
                'goal_tolerance': ParameterValue(LaunchConfiguration('goal_tolerance'), value_type=float),
                'timeout_sec': ParameterValue(LaunchConfiguration('timeout_sec'), value_type=float),
                'occupied_thresh': ParameterValue(LaunchConfiguration('occupied_thresh'), value_type=int),
            }],
        ),
    ])

    if rviz:
        nodes.append(
            Node(
                package='rviz2',
                executable='rviz2',
                name='rviz2',
                output='screen',
                arguments=['-d', LaunchConfiguration('rviz_config')],
            )
        )

    return nodes


def generate_launch_description() -> LaunchDescription:
    pkg_share = get_package_share_directory('go2_offline_benchmark')
    default_map_yaml = os.path.join(pkg_share, 'maps', 'simple.yaml')
    try:
        get_package_share_directory('nav2_map_server')
        get_package_share_directory('nav2_lifecycle_manager')
        has_nav2 = True
    except PackageNotFoundError:
        has_nav2 = False

    args = [
        DeclareLaunchArgument('video_path', default_value='/home/xiaoya/scenario.mp4'),
        DeclareLaunchArgument('output_csv', default_value='./runs/metrics.csv'),
        DeclareLaunchArgument('map_yaml', default_value=default_map_yaml),
        DeclareLaunchArgument('video_fps', default_value='10.0'),
        DeclareLaunchArgument('video_loop', default_value='true'),
        DeclareLaunchArgument('frame_id', default_value='camera_link'),
        DeclareLaunchArgument('image_topic', default_value='/camera/color/image_raw'),
        DeclareLaunchArgument('camera_info_topic', default_value='/camera/color/camera_info'),
        DeclareLaunchArgument('augmented_image_topic', default_value='/camera/color/image_aug'),
        DeclareLaunchArgument('delayed_image_topic', default_value='/camera/color/image_delayed'),
        DeclareLaunchArgument('delayed_odom_topic', default_value='/odom_delayed'),
        DeclareLaunchArgument('delayed_cmd_vel_topic', default_value='/cmd_vel_delayed'),
        DeclareLaunchArgument('vision_image_topic', default_value='__auto__'),
        DeclareLaunchArgument('enable_augmentor', default_value='true'),
        DeclareLaunchArgument('augmentor_mode', default_value='classic'),
        DeclareLaunchArgument('enable_delay', default_value='false'),
        DeclareLaunchArgument('delay_target', default_value='image'),
        DeclareLaunchArgument('delay_ms', default_value='0.0'),
        DeclareLaunchArgument('jitter_ms', default_value='0.0'),
        DeclareLaunchArgument('drop_rate', default_value='0.0'),
        DeclareLaunchArgument('gamma', default_value='1.0'),
        DeclareLaunchArgument('brightness', default_value='0.0'),
        DeclareLaunchArgument('contrast', default_value='1.0'),
        DeclareLaunchArgument('gaussian_noise_std', default_value='0.0'),
        DeclareLaunchArgument('glare_patch_intensity', default_value='0.0'),
        DeclareLaunchArgument('glare_patch_size', default_value='0.18'),
        DeclareLaunchArgument('glare_patch_x', default_value='0.75'),
        DeclareLaunchArgument('glare_patch_y', default_value='0.25'),
        DeclareLaunchArgument('flicker_freq', default_value='0.0'),
        DeclareLaunchArgument('flicker_amp', default_value='0.0'),
        DeclareLaunchArgument('zero_dce_weights', default_value=''),
        DeclareLaunchArgument('zero_dce_device', default_value='auto'),
        DeclareLaunchArgument('zero_dce_scale_factor', default_value='12'),
        DeclareLaunchArgument('zero_dce_blend_alpha', default_value='1.0'),
        DeclareLaunchArgument('zero_dce_fallback_to_classic', default_value='true'),
        DeclareLaunchArgument('goal_topic', default_value='/goal_pose'),
        DeclareLaunchArgument('image_timeout_sec', default_value='2.0'),
        DeclareLaunchArgument('odom_timeout_sec', default_value='0.5'),
        DeclareLaunchArgument('goal_tolerance', default_value='0.3'),
        DeclareLaunchArgument('timeout_sec', default_value='120.0'),
        DeclareLaunchArgument('occupied_thresh', default_value='65'),
        DeclareLaunchArgument('queue_size', default_value='120'),
        DeclareLaunchArgument('rviz', default_value='false'),
        DeclareLaunchArgument('rviz_config', default_value=os.path.join(pkg_share, 'rviz', 'offline_video_mapping.rviz')),
        DeclareLaunchArgument('use_video_mapping', default_value='false'),
        DeclareLaunchArgument('save_generated_map', default_value='true'),
        DeclareLaunchArgument('generated_map_prefix', default_value='./runs/generated_video_map'),
        DeclareLaunchArgument('generated_map_min_known_cells', default_value='400'),
        DeclareLaunchArgument('video_map_size_m', default_value='40.0'),
        DeclareLaunchArgument('video_map_resolution', default_value='0.1'),
        DeclareLaunchArgument('video_map_origin_x', default_value='-20.0'),
        DeclareLaunchArgument('video_map_origin_y', default_value='-20.0'),
        DeclareLaunchArgument('video_initial_x', default_value='1.0'),
        DeclareLaunchArgument('video_initial_y', default_value='1.0'),
        DeclareLaunchArgument('video_initial_yaw', default_value='0.0'),
    ]
    return LaunchDescription(args + [OpaqueFunction(function=lambda context: _runtime_nodes(context, has_nav2))])
