"""
``/robot/state`` on the main Jetson, now that the arm has its own.

The Task Manager checks ``/robot/state`` before every step
(``require_robot_state``). With the arm on the arm Jetson
(code/arm_station/README.md) what it holds comes from two places:

* this Jetson: ``base_stopped`` from wheel odometry, ``safety_ok`` from
  ``/safety/stop_active``, and the tray, which has no sensor and so is
  what the task flow implies: loaded after the user confirms a load or
  after a successful ``PICK_TO_TRAY``, empty after the user confirms a
  take or after a successful ``DROP_TRASH``;
* the arm Jetson: ``arms_stowed``, from ``/arm_station/status``
  (``ArmStationStatus.msg``). While that is silent for longer than
  ``station_timeout_s`` the arms are reported as not known, so the base
  does not drive with an arm that may be out.

``hands_clear`` and ``departure_area_clear`` have no sensor and are
reported as not valid.

The arm Jetson also reads this topic: it is how it knows the main Jetson
is there, that the base stands still and that no stop is active.
"""

import time

from nav_msgs.msg import Odometry
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy, qos_profile_sensor_data, QoSProfile, ReliabilityPolicy,
)
from std_msgs.msg import Bool
from xlerobot_interfaces.msg import ArmStationStatus, RobotState, TaskStatus

# States in which an arm is (or may be) out of its stow pose.
# The arms may be out (or about to move): the base must not drive.
ARM_BUSY_STATES = ('LOADING', 'RUNNING', 'STOWING', 'UNLOADING', 'HOLDING',
                   'MOVING')
# Loading or unloading a policy does not move the arms: started from the
# stow pose (the station's arms_stowed), they stay there. With
# ``load_counts_stowed`` the base may drive meanwhile, so the policy can
# load on the way to where it acts.
STILL_STATES = ('LOADING', 'UNLOADING')


class RobotStateTracker:
    """What ``/robot/state`` says, from the inputs. No ROS."""

    def __init__(self, tray_loaded=False, odom_timeout_s=0.5,
                 station_timeout_s=1.5, stopped_linear=0.01,
                 stopped_angular=0.03, load_counts_stowed=False,
                 moving_counts_stowed=False, clock=time.monotonic):
        self.clock = clock
        self.loaded = bool(tray_loaded)
        self.empty_since = clock()
        self.odom_timeout = float(odom_timeout_s)
        self.station_timeout = float(station_timeout_s)
        self.stopped = (float(stopped_linear), float(stopped_angular))
        self.load_counts_stowed = bool(load_counts_stowed)
        # True: arms on their way to the stow pose (MOVING) count as
        # stowed, so the base drives while they go there. The arms move
        # while the base does: only where nothing is within their reach.
        self.moving_counts_stowed = bool(moving_counts_stowed)
        self.base_speed = None
        self.base_at = None
        self.stop_active = False
        self.task_state = ''
        self.station = None
        self.station_at = None
        self.finished_count = None

    # ---- inputs ------------------------------------------------------

    def odom(self, linear_x, linear_y, angular_z):
        """Take one wheel odometry twist."""
        self.base_speed = ((linear_x ** 2 + linear_y ** 2) ** 0.5,
                           abs(angular_z))
        self.base_at = self.clock()

    def stop(self, active):
        """Take ``/safety/stop_active``."""
        self.stop_active = bool(active)

    def task_status(self, state):
        """Take ``/task/status``: the user's confirmations move the tray."""
        before, self.task_state = self.task_state, state
        if state in ('CANCELED', 'FAILED') or before == state:
            return
        if before == 'WAIT_TAKE':
            self._set_tray(False)
        elif before == 'WAIT_LOAD':
            self._set_tray(True)

    def station_status(self, status):
        """
        Take one ``ArmStationStatus`` (any object with its fields).

        A new ``finished_count`` means an operation has ended; a
        successful pick loads the tray and a successful drop empties it.
        The first status only sets where counting starts, and so does a
        lower count (the station was restarted).
        """
        count = int(status.finished_count)
        before = self.finished_count
        self.finished_count = count
        self.station = status
        self.station_at = self.clock()
        if before is None or count <= before:
            return
        if status.last_success:
            if status.last_operation == 'PICK_TO_TRAY':
                self._set_tray(True)
            elif status.last_operation == 'DROP_TRASH':
                self._set_tray(False)

    def _set_tray(self, loaded):
        if self.loaded and not loaded:
            self.empty_since = self.clock()
        self.loaded = loaded

    # ---- output ------------------------------------------------------

    def station_fresh(self):
        """Return the last station status if it is recent, else None."""
        if (self.station_at is None
                or self.clock() - self.station_at > self.station_timeout):
            return None
        return self.station

    def state(self):
        """Return the ``RobotState`` fields as a dict."""
        now = self.clock()
        fields = {
            'tray_state': 'LOADED' if self.loaded else 'EMPTY',
            'empty_stable_seconds': (
                0.0 if self.loaded else now - self.empty_since),
            'base_stopped': False, 'base_stopped_valid': False,
            'arms_stowed': False, 'arms_stowed_valid': False,
            'hands_clear': False, 'hands_clear_valid': False,
            'departure_area_clear': False,
            'departure_area_clear_valid': False,
            'safety_ok': not self.stop_active, 'safety_ok_valid': True,
        }
        if (self.base_at is not None
                and now - self.base_at <= self.odom_timeout):
            fields['base_stopped_valid'] = True
            fields['base_stopped'] = (
                self.base_speed[0] <= self.stopped[0]
                and self.base_speed[1] <= self.stopped[1]
            )
        station = self.station_fresh()
        if station is None:
            return fields
        if station.state == 'MOVING' and self.moving_counts_stowed:
            fields['arms_stowed_valid'] = fields['arms_stowed'] = True
        elif station.arms_stowed_valid:
            busy = station.state in ARM_BUSY_STATES and not (
                self.load_counts_stowed and station.state in STILL_STATES)
            fields['arms_stowed_valid'] = True
            fields['arms_stowed'] = bool(station.arms_stowed) and not busy
        return fields


class RobotStateNode(Node):
    """Publish ``/robot/state`` at 10 Hz."""

    def __init__(self):
        super().__init__('robot_state')
        declare = self.declare_parameter
        declare('odom_topic', '/wheel/odom')
        declare('tray_loaded', False)
        declare('odom_timeout_s', 0.5)
        declare('station_timeout_s', 1.5)
        declare('stopped_linear', 0.01)    # m/s
        declare('stopped_angular', 0.03)   # rad/s
        # See RobotStateTracker: may the base drive while a policy loads
        # (or unloads) from the stow pose, and while the arms go to it.
        declare('load_counts_stowed', False)
        declare('moving_counts_stowed', False)

        def value(name):
            return self.get_parameter(name).value

        self.tracker = RobotStateTracker(
            tray_loaded=value('tray_loaded'),
            odom_timeout_s=value('odom_timeout_s'),
            station_timeout_s=value('station_timeout_s'),
            stopped_linear=value('stopped_linear'),
            stopped_angular=value('stopped_angular'),
            load_counts_stowed=value('load_counts_stowed'),
            moving_counts_stowed=value('moving_counts_stowed'),
        )
        self.publisher = self.create_publisher(RobotState, '/robot/state', 10)
        self.create_subscription(
            Odometry, str(value('odom_topic')), self._on_odom,
            qos_profile_sensor_data,
        )
        latched = QoSProfile(
            depth=10, reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.create_subscription(
            Bool, '/safety/stop_active',
            lambda message: self.tracker.stop(message.data), latched,
        )
        self.create_subscription(
            TaskStatus, '/task/status',
            lambda message: self.tracker.task_status(message.state), latched,
        )
        self.create_subscription(
            ArmStationStatus, '/arm_station/status', self._on_station, 10,
        )
        self.station_seen = None
        self.create_timer(0.1, self._publish)
        self.create_timer(1.0, self._report_link)
        self.get_logger().info(
            'Robot state ready: /robot/state from the base, the safety '
            'stop and /arm_station/status (the arm Jetson)')

    def _on_odom(self, message):
        twist = message.twist.twist
        self.tracker.odom(twist.linear.x, twist.linear.y, twist.angular.z)

    def _on_station(self, message):
        self.tracker.station_status(message)

    def _report_link(self):
        # Say it once when the arm Jetson comes or goes, not every second.
        seen = self.tracker.station_fresh() is not None
        if seen != self.station_seen:
            self.station_seen = seen
            if seen:
                self.get_logger().info('Arm Jetson: /arm_station/status arriving')
            else:
                self.get_logger().warn(
                    'Arm Jetson silent (/arm_station/status): arms reported '
                    'as not known, the base will not drive')

    def _publish(self):
        message = RobotState()
        message.header.stamp = self.get_clock().now().to_msg()
        for name, value in self.tracker.state().items():
            setattr(message, name, value)
        self.publisher.publish(message)


def main(args=None):
    """Run the robot state publisher."""
    rclpy.init(args=args)
    node = RobotStateNode()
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
