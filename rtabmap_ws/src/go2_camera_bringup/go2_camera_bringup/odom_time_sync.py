import copy

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Image


class OdomTimeSync(Node):
    def __init__(self):
        super().__init__('odom_time_sync')

        self.in_odom = self.declare_parameter(
            'in_odom', '/utlidar/robot_odom'
        ).get_parameter_value().string_value
        self.out_odom = self.declare_parameter(
            'out_odom', '/robot_odom_fixed'
        ).get_parameter_value().string_value
        self.sync_mode = self.declare_parameter(
            'sync_mode', 'rgb'
        ).get_parameter_value().string_value
        self.target_hz = self.declare_parameter(
            'target_hz', 60.0
        ).get_parameter_value().double_value
        self.rgb_topic = self.declare_parameter(
            'rgb_topic', '/camera/color/image_raw'
        ).get_parameter_value().string_value

        self.get_logger().info(
            '[OdomTimeSync] '
            f'同步 {self.in_odom} -> {self.out_odom}, '
            f'mode={self.sync_mode}, target_hz={self.target_hz}, rgb_topic={self.rgb_topic}'
        )

        self.pub = self.create_publisher(Odometry, self.out_odom, 10)
        self.sub_odom = self.create_subscription(Odometry, self.in_odom, self.cb_odom, 10)
        self.sub_rgb = self.create_subscription(Image, self.rgb_topic, self.cb_rgb, 10)

        self.last_rgb_stamp = None
        self.last_publish_time = None
        self.rgb_logged_once = False
        self.waiting_rgb_warned = False
        self.received_odom_once = False
        self.waiting_odom_timer = self.create_timer(5.0, self._log_waiting_status)

    def cb_rgb(self, msg: Image):
        self.last_rgb_stamp = msg.header.stamp
        if not self.rgb_logged_once:
            self.get_logger().info(
                'Received first RGB frame stamp='
                f'{msg.header.stamp.sec}.{msg.header.stamp.nanosec:09d}'
            )
            self.rgb_logged_once = True

    def cb_odom(self, msg: Odometry):
        self.received_odom_once = True
        stamp = msg.header.stamp
        if self.sync_mode == 'rgb':
            if self.last_rgb_stamp is None:
                if not self.waiting_rgb_warned:
                    self.get_logger().warn(
                        'Waiting for RGB timestamps before publishing synchronized odom.'
                    )
                    self.waiting_rgb_warned = True
                return
            stamp = self.last_rgb_stamp
        else:
            stamp = self.get_clock().now().to_msg()

        now_seconds = stamp.sec + stamp.nanosec * 1e-9
        if self.target_hz > 0.0 and self.last_publish_time is not None:
            if now_seconds - self.last_publish_time < (1.0 / self.target_hz):
                return

        self.waiting_rgb_warned = False
        self.last_publish_time = now_seconds
        new_msg = copy.deepcopy(msg)
        new_msg.header.stamp = stamp
        if not new_msg.header.frame_id:
            new_msg.header.frame_id = 'odom'
        if not new_msg.child_frame_id:
            new_msg.child_frame_id = 'base_link'
        self.pub.publish(new_msg)

    def _log_waiting_status(self):
        if not self.received_odom_once:
            self.get_logger().info(
                f'Waiting for odometry on {self.in_odom}; node will keep running.'
            )
            return
        if self.sync_mode == 'rgb' and self.last_rgb_stamp is None:
            self.get_logger().info(
                f'Waiting for RGB images on {self.rgb_topic}; odom sync is idle but alive.'
            )


def main():
    rclpy.init()
    node = OdomTimeSync()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
