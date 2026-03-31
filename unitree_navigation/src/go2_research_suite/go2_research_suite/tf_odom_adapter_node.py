import copy
import math

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener

from .common import reliable_qos


def normalize_quaternion(x: float, y: float, z: float, w: float):
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-12:
        return 0.0, 0.0, 0.0, 1.0
    inv = 1.0 / norm
    return x * inv, y * inv, z * inv, w * inv


def quaternion_multiply(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def quaternion_conjugate(q):
    x, y, z, w = q
    return -x, -y, -z, w


def rotate_vector(q, v):
    qn = normalize_quaternion(*q)
    vx, vy, vz = v
    rx, ry, rz, _ = quaternion_multiply(
        quaternion_multiply(qn, (vx, vy, vz, 0.0)),
        quaternion_conjugate(qn),
    )
    return rx, ry, rz


class TFOdomAdapterNode(Node):
    def __init__(self) -> None:
        super().__init__('tf_odom_adapter_node')
        self.declare_parameter('input_topic', '/robot_odom_fixed')
        self.declare_parameter('output_topic', '/nav/odom_in_map')
        self.declare_parameter('target_frame', 'map')
        self.declare_parameter('fallback_source_frame', 'odom')
        self.declare_parameter('use_latest_tf', True)
        self.declare_parameter('warn_period_sec', 5.0)
        self.declare_parameter('odom_qos_lifespan_sec', 0.5)

        self.input_topic = str(self.get_parameter('input_topic').value)
        self.output_topic = str(self.get_parameter('output_topic').value)
        self.target_frame = str(self.get_parameter('target_frame').value)
        self.fallback_source_frame = str(self.get_parameter('fallback_source_frame').value)
        self.use_latest_tf = bool(self.get_parameter('use_latest_tf').value)
        self.warn_period_sec = max(0.1, float(self.get_parameter('warn_period_sec').value))
        self.odom_qos_lifespan_sec = float(self.get_parameter('odom_qos_lifespan_sec').value)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.pub = self.create_publisher(
            Odometry,
            self.output_topic,
            reliable_qos(20, lifespan_sec=self.odom_qos_lifespan_sec),
        )
        self.sub = self.create_subscription(Odometry, self.input_topic, self.odom_cb, reliable_qos(50))

        self.last_warn_time = 0.0
        self.get_logger().info(
            f'TF odom adapter listening on {self.input_topic}, publishing {self.output_topic}, '
            f'target_frame={self.target_frame}, use_latest_tf={self.use_latest_tf}, '
            f'odom_qos_lifespan_sec={self.odom_qos_lifespan_sec:.2f}'
        )

    def warn_periodically(self, message: str) -> None:
        now_sec = self.get_clock().now().nanoseconds / 1e9
        if now_sec - self.last_warn_time >= self.warn_period_sec:
            self.last_warn_time = now_sec
            self.get_logger().warn(message)

    def lookup_transform(self, target_frame: str, source_frame: str, stamp) -> object:
        query_time = Time(seconds=int(stamp.sec), nanoseconds=int(stamp.nanosec))
        try:
            return self.tf_buffer.lookup_transform(target_frame, source_frame, query_time)
        except TransformException:
            if not self.use_latest_tf:
                raise
        return self.tf_buffer.lookup_transform(target_frame, source_frame, Time())

    def odom_cb(self, msg: Odometry) -> None:
        source_frame = msg.header.frame_id or self.fallback_source_frame
        if not source_frame:
            self.warn_periodically(
                f'Odometry on {self.input_topic} has empty frame_id and no fallback_source_frame is configured.'
            )
            return

        if source_frame == self.target_frame:
            out = copy.deepcopy(msg)
            out.header.frame_id = self.target_frame
            self.pub.publish(out)
            return

        try:
            transform = self.lookup_transform(self.target_frame, source_frame, msg.header.stamp)
        except TransformException as exc:
            self.warn_periodically(
                f'Failed to transform odom {source_frame} -> {self.target_frame}: {exc}'
            )
            return

        tq = transform.transform.rotation
        q_tf = normalize_quaternion(float(tq.x), float(tq.y), float(tq.z), float(tq.w))
        tt = transform.transform.translation
        px = float(msg.pose.pose.position.x)
        py = float(msg.pose.pose.position.y)
        pz = float(msg.pose.pose.position.z)
        rx, ry, rz = rotate_vector(q_tf, (px, py, pz))

        oq = msg.pose.pose.orientation
        q_pose = normalize_quaternion(float(oq.x), float(oq.y), float(oq.z), float(oq.w))
        q_out = normalize_quaternion(*quaternion_multiply(q_tf, q_pose))

        out = copy.deepcopy(msg)
        out.header.frame_id = self.target_frame
        out.pose.pose.position.x = float(tt.x) + rx
        out.pose.pose.position.y = float(tt.y) + ry
        out.pose.pose.position.z = float(tt.z) + rz
        out.pose.pose.orientation.x = q_out[0]
        out.pose.pose.orientation.y = q_out[1]
        out.pose.pose.orientation.z = q_out[2]
        out.pose.pose.orientation.w = q_out[3]
        # Keep twist untouched: in nav_msgs/Odometry it is expressed in child_frame_id.
        self.pub.publish(out)


def main() -> None:
    rclpy.init()
    node = TFOdomAdapterNode()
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


if __name__ == '__main__':
    main()
