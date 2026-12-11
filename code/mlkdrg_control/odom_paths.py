"""
Draw where each odometry source alone would put the robot.

The EKF publishes one fused pose. To see which source is wrong, RViz needs
one line per source, so this node integrates each one separately, all
starting from the same origin in the ``odom`` frame:

    /odom_paths/fused   the pose of /odometry/filtered, as it is
    /odom_paths/wheel   /wheel/odom body velocity, integrated
    /odom_paths/mouse   /mouse/odom body velocity, integrated

The mouse line turns with the mice's own yaw rate. When mouse_odom has
none (one mouse, or the second mouse off the floor) it marks the yaw rate
with a huge variance; the line then keeps its heading, so it shows the
mouse's translation only.

Publish std_msgs/Empty on /odom_paths/reset to start the lines again.
"""

import math

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Empty

# A yaw-rate variance at or above this means "not measured".
UNMEASURED_VARIANCE = 1e3
# Longest gap between messages that is still integrated across (s).
MAX_GAP = 0.5


def integrate(pose, vx, vy, vyaw, dt):
    """Advance (x, y, yaw) by body velocities held over dt."""
    x, y, yaw = pose
    middle = yaw + vyaw * dt / 2
    x += (vx * math.cos(middle) - vy * math.sin(middle)) * dt
    y += (vx * math.sin(middle) + vy * math.cos(middle)) * dt
    return x, y, yaw + vyaw * dt


class Track:
    """One source's line."""

    def __init__(self, node, name, frame, spacing, limit):
        self.publisher = node.create_publisher(Path, f'/odom_paths/{name}', 5)
        self.frame = frame
        self.spacing = spacing
        self.limit = limit
        self.reset()

    def reset(self):
        self.pose = (0.0, 0.0, 0.0)
        self.last_time = None
        self.path = Path()
        self.path.header.frame_id = self.frame

    def add_twist(self, now, stamp, vx, vy, vyaw):
        if self.last_time is not None and 0 < now - self.last_time <= MAX_GAP:
            self.pose = integrate(self.pose, vx, vy, vyaw, now - self.last_time)
        self.last_time = now
        self.add_pose(stamp, *self.pose)

    def add_pose(self, stamp, x, y, yaw):
        poses = self.path.poses
        if poses:
            last = poses[-1].pose.position
            if math.hypot(x - last.x, y - last.y) < self.spacing:
                return
        point = PoseStamped()
        point.header.frame_id = self.frame
        point.header.stamp = stamp
        point.pose.position.x = x
        point.pose.position.y = y
        point.pose.orientation.z = math.sin(yaw / 2)
        point.pose.orientation.w = math.cos(yaw / 2)
        poses.append(point)
        del poses[:-self.limit]
        self.path.header.stamp = stamp
        self.publisher.publish(self.path)


class OdomPaths(Node):

    def __init__(self):
        super().__init__('odom_paths')
        self.declare_parameter('frame', 'odom')
        self.declare_parameter('spacing', 0.02)
        self.declare_parameter('max_points', 3000)
        frame = str(self.get_parameter('frame').value)
        spacing = float(self.get_parameter('spacing').value)
        limit = int(self.get_parameter('max_points').value)
        self.tracks = {
            name: Track(self, name, frame, spacing, limit)
            for name in ('fused', 'wheel', 'mouse')
        }
        self.create_subscription(
            Odometry, '/odometry/filtered', self.on_fused, 10)
        self.create_subscription(Odometry, '/wheel/odom', self.on_wheel, 10)
        self.create_subscription(Odometry, '/mouse/odom', self.on_mouse, 10)
        self.create_subscription(Empty, '/odom_paths/reset', self.on_reset, 1)
        # A line only gains points while the robot moves; repeat them all
        # so an RViz opened later, or a parked robot, still shows them.
        self.create_timer(1.0, self.republish)

    def seconds(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_fused(self, message):
        pose = message.pose.pose
        q = pose.orientation
        yaw = math.atan2(
            2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.tracks['fused'].add_pose(
            message.header.stamp, pose.position.x, pose.position.y, yaw)

    def on_wheel(self, message):
        twist = message.twist.twist
        self.tracks['wheel'].add_twist(
            self.seconds(), message.header.stamp,
            twist.linear.x, twist.linear.y, twist.angular.z)

    def on_mouse(self, message):
        twist = message.twist.twist
        measured = message.twist.covariance[35] < UNMEASURED_VARIANCE
        self.tracks['mouse'].add_twist(
            self.seconds(), message.header.stamp,
            twist.linear.x, twist.linear.y,
            twist.angular.z if measured else 0.0)

    def republish(self):
        for track in self.tracks.values():
            track.publisher.publish(track.path)

    def on_reset(self, _message):
        for track in self.tracks.values():
            track.reset()
        self.get_logger().info('Odometry tracks reset')


def main(args=None):
    rclpy.init(args=args)
    node = OdomPaths()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
