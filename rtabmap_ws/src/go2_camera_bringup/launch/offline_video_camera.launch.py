from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    video_path_arg = DeclareLaunchArgument(
        'video_path',
        default_value='/home/xiaoya/scenario.mp4',
        description='Offline video file used as the RGB camera source.',
    )
    fps_arg = DeclareLaunchArgument(
        'fps',
        default_value='30',
        description='Image publish rate. Use 0 to follow the source video FPS.',
    )
    loop_arg = DeclareLaunchArgument(
        'loop',
        default_value='true',
        description='Loop the video when the end is reached.',
    )
    sync_mode_arg = DeclareLaunchArgument(
        'sync_mode',
        default_value='rgb',
        description='Time sync mode passed through to camera_odom_tf.launch.py.',
    )
    in_odom_arg = DeclareLaunchArgument(
        'in_odom',
        default_value='/utlidar/robot_odom',
        description='External odometry input topic.',
    )
    out_odom_arg = DeclareLaunchArgument(
        'out_odom',
        default_value='/robot_odom_fixed',
        description='Timestamp-fixed odometry output topic.',
    )
    target_hz_arg = DeclareLaunchArgument(
        'target_hz',
        default_value='60.0',
        description='Output odometry throttle rate. 0 disables throttling.',
    )
    rgb_topic_arg = DeclareLaunchArgument(
        'rgb_topic',
        default_value='/camera/color/image_raw',
        description='RGB topic shared by the video node and odom sync.',
    )
    augment_enable_arg = DeclareLaunchArgument(
        'augment_enable',
        default_value='false',
        description='Enable image enhancement inside video_bridge.',
    )
    augment_method_arg = DeclareLaunchArgument(
        'augment_method',
        default_value='classic',
        description='Image enhancement method: classic or zero_dce.',
    )
    augment_gamma_arg = DeclareLaunchArgument(
        'augment_gamma',
        default_value='1.0',
        description='Gamma used by the classic image enhancement path.',
    )
    augment_exposure_arg = DeclareLaunchArgument(
        'augment_exposure',
        default_value='1.0',
        description='Exposure scale used by the classic image enhancement path.',
    )
    augment_clahe_arg = DeclareLaunchArgument(
        'augment_clahe',
        default_value='false',
        description='Enable CLAHE in the classic image enhancement path.',
    )
    zero_dce_weights_arg = DeclareLaunchArgument(
        'zero_dce_weights',
        default_value='',
        description='Path to Zero-DCE++ Epoch99.pth checkpoint.',
    )
    zero_dce_device_arg = DeclareLaunchArgument(
        'zero_dce_device',
        default_value='auto',
        description='Zero-DCE++ device: auto, cpu, or cuda.',
    )
    zero_dce_scale_factor_arg = DeclareLaunchArgument(
        'zero_dce_scale_factor',
        default_value='12',
        description='Zero-DCE++ scale factor.',
    )
    zero_dce_blend_alpha_arg = DeclareLaunchArgument(
        'zero_dce_blend_alpha',
        default_value='1.0',
        description='Blend ratio between Zero-DCE++ output and original frame.',
    )
    zero_dce_fallback_arg = DeclareLaunchArgument(
        'zero_dce_fallback_to_classic',
        default_value='true',
        description='Fall back to classic enhancement if Zero-DCE++ init fails.',
    )

    video_node = Node(
        package='video_bridge',
        executable='video_to_ros_image',
        name='video_to_ros_image',
        output='screen',
        parameters=[{
            'video_path': LaunchConfiguration('video_path'),
            'fps': ParameterValue(LaunchConfiguration('fps'), value_type=float),
            'loop': ParameterValue(LaunchConfiguration('loop'), value_type=bool),
            'frame_id': 'camera_link',
            'image_topic': LaunchConfiguration('rgb_topic'),
            'info_topic': '/camera/color/camera_info',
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
    )

    tf_chain = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([
                FindPackageShare('go2_camera_bringup'),
                'launch',
                'camera_odom_tf.launch.py',
            ])
        ),
        launch_arguments={
            'in_odom': LaunchConfiguration('in_odom'),
            'out_odom': LaunchConfiguration('out_odom'),
            'sync_mode': LaunchConfiguration('sync_mode'),
            'target_hz': LaunchConfiguration('target_hz'),
            'rgb_topic': LaunchConfiguration('rgb_topic'),
        }.items(),
    )

    return LaunchDescription([
        video_path_arg,
        fps_arg,
        loop_arg,
        sync_mode_arg,
        in_odom_arg,
        out_odom_arg,
        target_hz_arg,
        rgb_topic_arg,
        augment_enable_arg,
        augment_method_arg,
        augment_gamma_arg,
        augment_exposure_arg,
        augment_clahe_arg,
        zero_dce_weights_arg,
        zero_dce_device_arg,
        zero_dce_scale_factor_arg,
        zero_dce_blend_alpha_arg,
        zero_dce_fallback_arg,
        video_node,
        tf_chain,
    ])


# Validation commands:
# ros2 launch go2_camera_bringup offline_video_camera.launch.py
# ros2 topic hz /camera/color/image_raw
# ros2 topic echo /camera/color/camera_info --once
# ros2 run tf2_ros tf2_echo base_link camera_link
# If odometry is absent, the video node still publishes while odom nodes wait for messages.
