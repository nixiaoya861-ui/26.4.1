import math

import rclpy
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from tf2_ros import TransformBroadcaster

from .common import reliable_qos, yaw_to_quaternion


class FakeBaseNode(Node):
    def __init__(self):
        super().__init__('fake_base_node')
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')
        self.declare_parameter('odom_topic', '/odom')
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('update_hz', 30.0)
        self.declare_parameter('use_idle_motion', False)
        self.declare_parameter('idle_linear_x', 0.0)
        self.declare_parameter('idle_linear_y', 0.0)
        self.declare_parameter('idle_angular_z', 0.0)
        self.declare_parameter('cmd_timeout_sec', 0.5)
        self.declare_parameter('odom_qos_lifespan_sec', 0.5)

        self.cmd_vel_topic = str(self.get_parameter('cmd_vel_topic').value)
        self.odom_topic = str(self.get_parameter('odom_topic').value)
        self.base_frame = str(self.get_parameter('base_frame').value)
        self.odom_frame = str(self.get_parameter('odom_frame').value)
        self.update_hz = float(self.get_parameter('update_hz').value)
        self.use_idle_motion = bool(self.get_parameter('use_idle_motion').value)
        self.idle_linear_x = float(self.get_parameter('idle_linear_x').value)
        self.idle_linear_y = float(self.get_parameter('idle_linear_y').value)
        self.idle_angular_z = float(self.get_parameter('idle_angular_z').value)
        self.cmd_timeout_sec = float(self.get_parameter('cmd_timeout_sec').value)
        self.odom_qos_lifespan_sec = float(self.get_parameter('odom_qos_lifespan_sec').value)

        self.cmd = Twist()
        self.x = 1.0
        self.y = 1.0
        self.yaw = 0.0
        self.last_time = self.get_clock().now()
        self.last_cmd_time = self.get_clock().now()

        self.sub = self.create_subscription(Twist, self.cmd_vel_topic, self.cmd_cb, reliable_qos(20))
        self.pub = self.create_publisher(
            Odometry,
            self.odom_topic,
            reliable_qos(20, lifespan_sec=self.odom_qos_lifespan_sec),
        )
        self.tf_pub = TransformBroadcaster(self)
        self.timer = self.create_timer(1.0 / max(self.update_hz, 1.0), self.tick)

    def cmd_cb(self, msg: Twist) -> None:
        self.cmd = msg
        self.last_cmd_time = self.get_clock().now()

    def active_cmd(self) -> Twist:
        if not self.use_idle_motion:
            return self.cmd
        age = (self.get_clock().now() - self.last_cmd_time).nanoseconds / 1e9
        if age <= self.cmd_timeout_sec:
            return self.cmd
        idle = Twist()
        idle.linear.x = self.idle_linear_x
        idle.linear.y = self.idle_linear_y
        idle.angular.z = self.idle_angular_z
        return idle

    def tick(self) -> None:
        now = self.get_clock().now()
        dt = (now - self.last_time).nanoseconds / 1e9
        self.last_time = now
        if dt <= 0.0:
            return

        active_cmd = self.active_cmd()
        vx = float(active_cmd.linear.x)
        vy = float(active_cmd.linear.y)
        wz = float(active_cmd.angular.z)

        cos_yaw = math.cos(self.yaw)
        sin_yaw = math.sin(self.yaw)
        self.x += (vx * cos_yaw - vy * sin_yaw) * dt
        self.y += (vx * sin_yaw + vy * cos_yaw) * dt
        self.yaw += wz * dt

        qx, qy, qz, qw = yaw_to_quaternion(self.yaw)
        odom = Odometry()
        odom.header.stamp = now.to_msg()
        odom.header.frame_id = self.odom_frame
        odom.child_frame_id = self.base_frame
        odom.pose.pose.position.x = self.x
        odom.pose.pose.position.y = self.y
        odom.pose.pose.orientation.x = qx
        odom.pose.pose.orientation.y = qy
        odom.pose.pose.orientation.z = qz
        odom.pose.pose.orientation.w = qw
        odom.twist.twist = active_cmd
        self.pub.publish(odom)

        tf = TransformStamped()
        tf.header = odom.header
        tf.child_frame_id = self.base_frame
        tf.transform.translation.x = self.x
        tf.transform.translation.y = self.y
        tf.transform.rotation.x = qx
        tf.transform.rotation.y = qy
        tf.transform.rotation.z = qz
        tf.transform.rotation.w = qw
        self.tf_pub.sendTransform(tf)


def main() -> None:
    rclpy.init()
    node = FakeBaseNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            rclpy.shutdown()
