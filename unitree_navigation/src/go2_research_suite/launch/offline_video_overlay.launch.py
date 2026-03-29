import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, Shutdown
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    pkg_share = get_package_share_directory('go2_research_suite')
    map_yaml = os.path.join(pkg_share, 'maps', 'simple.yaml')
    rviz_cfg = os.path.join(pkg_share, 'rviz', 'offline_research.rviz')

    args = [
        DeclareLaunchArgument('video_path', default_value='/home/xiaoya/scenario.mp4'),
        DeclareLaunchArgument('output_mp4', default_value='/tmp/go2_overlay_demo.mp4'),
        DeclareLaunchArgument('map_yaml', default_value=map_yaml),
        DeclareLaunchArgument('map_topic', default_value='/rtabmap/grid_prob_map'),
        DeclareLaunchArgument('image_topic', default_value='/camera/color/image_raw'),
        DeclareLaunchArgument('overlay_topic', default_value='/camera/color/image_overlay'),
        DeclareLaunchArgument('camera_info_topic', default_value='/camera/color/camera_info'),
        DeclareLaunchArgument('video_fps', default_value='10.0'),
        DeclareLaunchArgument('video_loop', default_value='false'),
        DeclareLaunchArgument('resize_width', default_value='1280'),
        DeclareLaunchArgument('resize_height', default_value='720'),
        DeclareLaunchArgument('occupied_thresh', default_value='50'),
        DeclareLaunchArgument('local_window_m', default_value='8.0'),
        DeclareLaunchArgument('sample_stride_cells', default_value='4'),
        DeclareLaunchArgument('camera_x_m', default_value='0.20'),
        DeclareLaunchArgument('camera_y_m', default_value='0.0'),
        DeclareLaunchArgument('camera_height_m', default_value='0.35'),
        DeclareLaunchArgument('camera_roll_deg', default_value='0.0'),
        DeclareLaunchArgument('camera_pitch_deg', default_value='15.0'),
        DeclareLaunchArgument('camera_yaw_deg', default_value='0.0'),
        DeclareLaunchArgument('fx', default_value='700.0'),
        DeclareLaunchArgument('fy', default_value='700.0'),
        DeclareLaunchArgument('cx', default_value='640.0'),
        DeclareLaunchArgument('cy', default_value='360.0'),
        DeclareLaunchArgument('enable_path_overlay', default_value='false'),
        DeclareLaunchArgument('path_topic', default_value='/global_path'),
        DeclareLaunchArgument('global_map_size_m', default_value='40.0'),
        DeclareLaunchArgument('global_map_resolution', default_value='0.05'),
        DeclareLaunchArgument('record_duration_sec', default_value='0.0'),
        DeclareLaunchArgument('rviz', default_value='false'),
        DeclareLaunchArgument('idle_linear_x', default_value='0.18'),
        DeclareLaunchArgument('idle_angular_z', default_value='0.20'),
        DeclareLaunchArgument('augment_gamma', default_value='1.0'),
        DeclareLaunchArgument('delay_ms', default_value='0.0'),
        DeclareLaunchArgument('queue_size', default_value='120'),
    ]

    nodes = [
        Node(
            package='video_bridge',
            executable='video_to_ros_image',
            name='video_to_ros_image',
            output='screen',
            parameters=[{
                'video_path': LaunchConfiguration('video_path'),
                'fps': ParameterValue(LaunchConfiguration('video_fps'), value_type=float),
                'loop': ParameterValue(LaunchConfiguration('video_loop'), value_type=bool),
                'frame_id': 'camera_link',
                'image_topic': LaunchConfiguration('image_topic'),
                'info_topic': LaunchConfiguration('camera_info_topic'),
                'resize_width': ParameterValue(LaunchConfiguration('resize_width'), value_type=int),
                'resize_height': ParameterValue(LaunchConfiguration('resize_height'), value_type=int),
                'augment.enable': False,
                'augment.gamma': ParameterValue(LaunchConfiguration('augment_gamma'), value_type=float),
                'queue_size': ParameterValue(LaunchConfiguration('queue_size'), value_type=int),
            }],
        ),
        Node(
            package='go2_research_suite',
            executable='simple_map_server_node',
            name='simple_map_server',
            output='screen',
            parameters=[{'yaml_filename': LaunchConfiguration('map_yaml'), 'map_topic': '/map'}],
        ),
        Node(
            package='go2_research_suite',
            executable='map_relay_node',
            name='map_relay',
            output='screen',
            parameters=[{'map_in': '/map', 'map_out': LaunchConfiguration('map_topic')}],
        ),
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='map_to_odom_tf',
            output='screen',
            arguments=['--x', '0', '--y', '0', '--z', '0', '--roll', '0', '--pitch', '0', '--yaw', '0', '--frame-id', 'map', '--child-frame-id', 'odom'],
        ),
        Node(
            package='go2_research_suite',
            executable='fake_base_node',
            name='fake_base',
            output='screen',
            parameters=[{
                'cmd_vel_topic': '/cmd_vel',
                'odom_topic': '/odom',
                'use_idle_motion': True,
                'idle_linear_x': ParameterValue(LaunchConfiguration('idle_linear_x'), value_type=float),
                'idle_angular_z': ParameterValue(LaunchConfiguration('idle_angular_z'), value_type=float),
            }],
        ),
        Node(
            package='go2_research_suite',
            executable='global_path_mapper',
            name='global_path_mapper',
            output='screen',
            parameters=[{
                'odom_topic': '/odom',
                'trail_map_topic': '/global_trail_map',
                'path_topic': '/global_path',
                'map_size_m': ParameterValue(LaunchConfiguration('global_map_size_m'), value_type=float),
                'resolution': ParameterValue(LaunchConfiguration('global_map_resolution'), value_type=float),
                'origin_x': -20.0,
                'origin_y': -20.0,
            }],
        ),
        Node(
            package='go2_research_suite',
            executable='traversability_overlay_node',
            name='traversability_overlay',
            output='screen',
            parameters=[{
                'image_in': LaunchConfiguration('image_topic'),
                'image_out': LaunchConfiguration('overlay_topic'),
                'map_in': LaunchConfiguration('map_topic'),
                'odom_in': '/odom',
                'camera_info_topic': LaunchConfiguration('camera_info_topic'),
                'path_topic': LaunchConfiguration('path_topic'),
                'enable_path_overlay': ParameterValue(LaunchConfiguration('enable_path_overlay'), value_type=bool),
                'occupied_thresh': ParameterValue(LaunchConfiguration('occupied_thresh'), value_type=int),
                'local_window_m': ParameterValue(LaunchConfiguration('local_window_m'), value_type=float),
                'sample_stride_cells': ParameterValue(LaunchConfiguration('sample_stride_cells'), value_type=int),
                'camera_x_m': ParameterValue(LaunchConfiguration('camera_x_m'), value_type=float),
                'camera_y_m': ParameterValue(LaunchConfiguration('camera_y_m'), value_type=float),
                'camera_height_m': ParameterValue(LaunchConfiguration('camera_height_m'), value_type=float),
                'camera_roll_deg': ParameterValue(LaunchConfiguration('camera_roll_deg'), value_type=float),
                'camera_pitch_deg': ParameterValue(LaunchConfiguration('camera_pitch_deg'), value_type=float),
                'camera_yaw_deg': ParameterValue(LaunchConfiguration('camera_yaw_deg'), value_type=float),
                'fx': ParameterValue(LaunchConfiguration('fx'), value_type=float),
                'fy': ParameterValue(LaunchConfiguration('fy'), value_type=float),
                'cx': ParameterValue(LaunchConfiguration('cx'), value_type=float),
                'cy': ParameterValue(LaunchConfiguration('cy'), value_type=float),
                'queue_size': ParameterValue(LaunchConfiguration('queue_size'), value_type=int),
            }],
        ),
        Node(
            package='go2_research_suite',
            executable='video_mosaic_recorder',
            name='video_mosaic_recorder',
            output='screen',
            on_exit=Shutdown(reason='Overlay video recording finished.'),
            parameters=[{
                'raw_topic': LaunchConfiguration('image_topic'),
                'overlay_topic': LaunchConfiguration('overlay_topic'),
                'trail_map_topic': '/global_trail_map',
                'odom_topic': '/odom',
                'output_mp4': LaunchConfiguration('output_mp4'),
                'fps': ParameterValue(LaunchConfiguration('video_fps'), value_type=float),
                'gamma': ParameterValue(LaunchConfiguration('augment_gamma'), value_type=float),
                'delay_ms': ParameterValue(LaunchConfiguration('delay_ms'), value_type=float),
                'target_duration_sec': ParameterValue(LaunchConfiguration('record_duration_sec'), value_type=float),
                'source_video_path': LaunchConfiguration('video_path'),
                'queue_size': ParameterValue(LaunchConfiguration('queue_size'), value_type=int),
                'shutdown_on_complete': True,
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
    ]

    return LaunchDescription(args + nodes)
