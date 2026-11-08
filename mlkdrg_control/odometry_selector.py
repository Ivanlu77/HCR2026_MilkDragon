"""Select mouse translation, falling back to wheels when it is unavailable."""

import time

from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node


def mouse_is_fresh(last_mouse_at, now, timeout):
    """Return whether a mouse odometry message arrived recently enough."""
    return last_mouse_at is not None and now - last_mouse_at < timeout


class OdometrySelector(Node):
    """Forward only one translational odometry source to the EKF."""

    def __init__(self):
        super().__init__('odometry_selector')
        self.declare_parameter('mouse_topic', '/mouse/odom')
        self.declare_parameter('wheel_topic', '/wheel/odom')
        self.declare_parameter('output_topic', '/translation/odom')
        self.declare_parameter('mouse_timeout_s', 0.2)
        param = self.get_parameter
        self.mouse_timeout = float(param('mouse_timeout_s').value)
        if self.mouse_timeout <= 0:
            raise ValueError('mouse_timeout_s must be positive')
        self.last_mouse_at = None
        self.active_source = None
        self.publisher = self.create_publisher(
            Odometry, param('output_topic').value, 10
        )
        self.create_subscription(
            Odometry, param('mouse_topic').value, self.on_mouse, 10
        )
        self.create_subscription(
            Odometry, param('wheel_topic').value, self.on_wheel, 10
        )

    def _publish(self, message, source):
        if source != self.active_source:
            self.get_logger().info(f'Translation odometry source: {source}')
            self.active_source = source
        self.publisher.publish(message)

    def on_mouse(self, message):
        self.last_mouse_at = time.monotonic()
        self._publish(message, 'mouse')

    def on_wheel(self, message):
        if not mouse_is_fresh(
            self.last_mouse_at, time.monotonic(), self.mouse_timeout
        ):
            self._publish(message, 'wheel')


def main(args=None):
    """Run the odometry source selector."""
    rclpy.init(args=args)
    node = OdometrySelector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
