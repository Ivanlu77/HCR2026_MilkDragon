"""
Simulated arm and robot state, for testing task flows without hardware.

NOT a real module: nothing here reads a sensor or moves the arm. It
stands in for the manipulation module and the state aggregator until
they exist, so the Task Manager's four task flows can be run end to end.

* ``/manipulation/execute`` (``ArmTask.action``): walks through the
  stages with delays and succeeds. ``PICK_TO_TRAY`` marks the simulated
  tray loaded; ``DROP_TRASH`` marks it empty.
* ``/robot/state`` (``RobotState.msg``) at 10 Hz: the simulated tray,
  with every safety flag reported true.
* ``/sim/take_item`` and ``/sim/load_tray`` (``std_srvs/Trigger``):
  empty or load the simulated tray by hand. Only needed when the Task
  Manager runs with ``require_robot_state:=true`` and so checks the
  tray; the hand-over itself ends on the user's ``CONFIRM``.

``fail_operation`` makes one named arm operation fail, to test failure
handling.
"""

import time

from mlkdrg_control.async_util import sleep
import rclpy
from rclpy.action import ActionServer, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_srvs.srv import Trigger
from xlerobot_interfaces.action import ArmTask
from xlerobot_interfaces.msg import RobotState

OPERATIONS = ('PICK_TO_TRAY', 'TURN_OFF_LIGHT', 'DROP_TRASH')
STAGES = ('CHECKING', 'ACTING', 'VERIFYING', 'STOWING')


class SimRobot(Node):
    """Simulated ArmTask server and RobotState publisher."""

    def __init__(self):
        super().__init__('sim_robot')
        self.declare_parameter('stage_seconds', 0.5)
        self.declare_parameter('tray_loaded', False)
        self.declare_parameter('fail_operation', '')
        self.loaded = bool(self.get_parameter('tray_loaded').value)
        self.empty_since = time.monotonic()
        self.arm_busy = False
        # One reentrant group: the arm goal is a coroutine, and the state
        # must keep publishing while it runs.
        group = self.group = ReentrantCallbackGroup()

        self.state_pub = self.create_publisher(RobotState, '/robot/state', 10)
        self.create_timer(0.1, self._publish_state, callback_group=group)
        self.create_service(
            Trigger, '/sim/take_item',
            lambda _request, response: self._set_tray(False, response),
            callback_group=group,
        )
        self.create_service(
            Trigger, '/sim/load_tray',
            lambda _request, response: self._set_tray(True, response),
            callback_group=group,
        )
        self.server = ActionServer(
            self, ArmTask, '/manipulation/execute',
            execute_callback=self._execute,
            cancel_callback=lambda _goal: CancelResponse.ACCEPT,
            callback_group=group,
        )
        self.get_logger().warn(
            'SIMULATED arm and robot state: no sensor is read and '
            'nothing moves'
        )

    def _set_tray(self, loaded, response=None):
        if self.loaded and not loaded:
            self.empty_since = time.monotonic()
        self.loaded = loaded
        if response is not None:
            response.success = True
            response.message = 'tray ' + ('LOADED' if loaded else 'EMPTY')
            self.get_logger().info(f'Simulated {response.message}')
        return response

    def _publish_state(self):
        message = RobotState()
        message.header.stamp = self.get_clock().now().to_msg()
        message.tray_state = 'LOADED' if self.loaded else 'EMPTY'
        if not self.loaded:
            message.empty_stable_seconds = (
                time.monotonic() - self.empty_since
            )
        message.arms_stowed = not self.arm_busy
        message.base_stopped = True
        message.hands_clear = True
        message.departure_area_clear = True
        message.safety_ok = True
        message.base_stopped_valid = True
        message.arms_stowed_valid = True
        message.hands_clear_valid = True
        message.departure_area_clear_valid = True
        message.safety_ok_valid = True
        self.state_pub.publish(message)

    async def _execute(self, handle):
        goal = handle.request
        result = ArmTask.Result(arms_stowed=True)
        if goal.operation not in OPERATIONS:
            result.error = 'UNKNOWN_OPERATION'
            handle.abort()
            return result
        self.get_logger().info(
            f'Simulating {goal.operation} at {goal.target_id!r} '
            f'({goal.object_name or "no object"})'
        )
        pause = float(self.get_parameter('stage_seconds').value)
        self.arm_busy = True
        try:
            for stage in STAGES:
                handle.publish_feedback(ArmTask.Feedback(stage=stage))
                end = time.monotonic() + pause
                while time.monotonic() < end:
                    if handle.is_cancel_requested:
                        result.error = 'CANCELED'
                        handle.canceled()
                        return result
                    await sleep(self, 0.05, self.group)
        finally:
            self.arm_busy = False
        if goal.operation == str(self.get_parameter('fail_operation').value):
            result.error = 'SIMULATED_FAILURE'
            handle.abort()
            return result
        if goal.operation == 'PICK_TO_TRAY':
            self._set_tray(True)
        elif goal.operation == 'DROP_TRASH':
            self._set_tray(False)
        result.success = True
        handle.succeed()
        return result


def main(args=None):
    """Run the simulated arm and robot state."""
    rclpy.init(args=args)
    node = SimRobot()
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
