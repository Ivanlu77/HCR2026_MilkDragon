"""
Safety stop: one place that stops the whole robot, whatever is running.

It does not go through the wake word, the LLM or the task flow, so it
works while any of them is busy or broken.

* ``/stop`` (``std_msgs/Empty``): soft stop. Cancels the current task,
  holds the base at zero speed for ``hold_s`` seconds. The arm Jetson
  sees ``/safety/stop_active`` and ends the arm's policy, then stows the
  arms. The robot can be used again afterwards.
* ``/estop`` (``std_msgs/Bool``): ``true`` is a hard stop. The same, but
  it stays stopped until ``false`` arrives, and the arm Jetson holds the
  arms where they are (no stow) until it is released.
* ``/safety/stop_active`` (``std_msgs/Bool``, kept for late subscribers):
  true while the base is being held.
* ``/safety/estop_latched`` (``std_msgs/Bool``, kept for late
  subscribers): true while the hard stop is latched.
* ``/cmd_vel_stop`` (``geometry_msgs/Twist``): zero speed at 20 Hz while
  stopped. ``config/twist_mux.yaml`` gives it the highest priority.

None of this replaces a hardware power cut-off.
"""

from geometry_msgs.msg import Twist
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, Empty
from xlerobot_interfaces.srv import TaskControl


class SafetyStop(Node):
    """Hold the base, cancel the task and stop the arm on request."""

    def __init__(self):
        super().__init__('safety_stop')
        self.declare_parameter('hold_s', 2.0)
        self.hold_s = float(self.get_parameter('hold_s').value)
        self.latched = False
        self.hold_until = 0.0
        self.active = None

        latched_qos = QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.active_pub = self.create_publisher(
            Bool, '/safety/stop_active', latched_qos
        )
        self.velocity_pub = self.create_publisher(Twist, '/cmd_vel_stop', 1)
        self.estop_pub = self.create_publisher(
            Bool, '/safety/estop_latched', latched_qos
        )
        self.estop_sent = None
        self.control = self.create_client(TaskControl, '/task/control')
        self.create_subscription(Empty, '/stop', self._on_stop, 5)
        self.create_subscription(Bool, '/estop', self._on_estop, 5)
        self.create_timer(0.05, self._tick)
        self._tick()
        self.get_logger().info(
            'Safety stop ready: /stop (soft), /estop (hard, latched)'
        )

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _begin(self, reason):
        self.hold_until = self._now() + self.hold_s
        self.velocity_pub.publish(Twist())
        self.get_logger().warning(f'STOP: {reason}')
        if self.control.service_is_ready():
            self.control.call_async(TaskControl.Request(operation='CANCEL'))
        self._tick()

    def _on_stop(self, _message):
        self._begin('soft stop requested')

    def _on_estop(self, message):
        if message.data:
            self.latched = True
            self._begin('E-STOP latched; publish false on /estop to release')
        elif self.latched:
            self.latched = False
            self.hold_until = 0.0
            self.get_logger().warning('E-stop released')
            self._tick()

    def _tick(self):
        active = self.latched or self._now() < self.hold_until
        if active:
            self.velocity_pub.publish(Twist())
        if active != self.active:
            self.active = active
            self.active_pub.publish(Bool(data=active))
        if self.latched != self.estop_sent:
            self.estop_sent = self.latched
            self.estop_pub.publish(Bool(data=self.latched))


def main(args=None):
    """Run the safety stop."""
    rclpy.init(args=args)
    node = SafetyStop()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
