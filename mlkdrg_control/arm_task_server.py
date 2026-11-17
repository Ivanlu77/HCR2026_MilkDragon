"""
Arm task server: runs the arm operations of a task on the real SO-101.

This is the manipulation module's side of the interface spec, on top of
``so101_bridge`` (which must be running with ``enable_hardware:=true``).

* ``/manipulation/execute`` (``ArmTask.action``): moves the arm through
  the poses taught for the operation (``arm_teach``), then back to the
  stow pose. An operation with no taught poses is refused with
  ``NO_MOTION_TAUGHT`` instead of pretending to succeed. A learned
  policy can replace the taught poses later without changing the
  interface.
* ``/robot/state`` (``RobotState.msg``) at 10 Hz, from measurements:
  ``arms_stowed`` from the joint angles, ``base_stopped`` from wheel
  odometry, ``safety_ok`` from ``/safety/stop_active``. There is no tray
  sensor: ``tray_state`` is what the task flow implies (loaded after a
  pick or a confirmed load, empty after a drop or a confirmed take).
  ``hands_clear`` and ``departure_area_clear`` have no sensor and are
  reported as not valid.

Only the right arm is driven. Motion is sent as short ``policy_action``
chunks that start from the measured pose, so the bridge's own speed,
step and joint limits still apply, and the arm holds where it is as soon
as the chunks stop (cancel, stop request, stall or timeout).
"""

import time

from builtin_interfaces.msg import Duration
from mlkdrg_control import arm_motions
from mlkdrg_control.async_util import sleep
from nav_msgs.msg import Odometry
import rclpy
from rclpy.action import ActionServer, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data,
)
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from xlerobot_interfaces.action import ArmTask
from xlerobot_interfaces.msg import RobotState, TaskStatus

CHUNK_POINTS = 15
CHUNK_HZ = 30.0
# Chunks with no progress before the move is given up as blocked.
STALL_CHUNKS = 8


class ArmTaskServer(Node):
    """ArmTask server and RobotState publisher for the real robot."""

    def __init__(self):
        super().__init__('arm_task_server')
        declare = self.declare_parameter
        declare('motions_file', str(arm_motions.DEFAULT_PATH))
        declare('speed', 40.0)             # deg/s, capped again by the bridge
        declare('tolerance', 2.0)          # deg: a pose counts as reached
        declare('stow_tolerance', 6.0)     # deg: the arm counts as stowed
        declare('state_timeout_s', 0.5)
        declare('odom_topic', '/wheel/odom')
        declare('stopped_linear', 0.01)    # m/s
        declare('stopped_angular', 0.03)   # rad/s
        declare('tray_loaded', False)

        def value(name):
            return self.get_parameter(name).value

        self.motions_file = str(value('motions_file'))
        self.speed = float(value('speed'))
        self.tolerance = float(value('tolerance'))
        self.stow_tolerance = float(value('stow_tolerance'))
        self.state_timeout = float(value('state_timeout_s'))
        self.stopped = (float(value('stopped_linear')),
                        float(value('stopped_angular')))
        self.loaded = bool(value('tray_loaded'))
        self.empty_since = time.monotonic()

        self.joints = None
        self.joints_at = 0.0
        self.base_speed = None
        self.base_at = 0.0
        self.stop_active = False
        self.busy = False
        self.task_state = ''
        self.stow_pose = None
        self.stow_read_at = -1e9
        group = self.group = ReentrantCallbackGroup()

        self.trajectory_pub = self.create_publisher(
            JointTrajectory, '/so101/policy_trajectory', 1
        )
        self.state_pub = self.create_publisher(RobotState, '/robot/state', 10)
        self.create_subscription(
            JointState, '/so101/joint_states', self._on_joints,
            qos_profile_sensor_data, callback_group=group,
        )
        self.create_subscription(
            Odometry, str(value('odom_topic')), self._on_odom,
            qos_profile_sensor_data, callback_group=group,
        )
        latched = QoSProfile(
            depth=10, reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.create_subscription(
            Bool, '/safety/stop_active', self._on_stop, latched,
            callback_group=group,
        )
        self.create_subscription(
            TaskStatus, '/task/status', self._on_status, latched,
            callback_group=group,
        )
        self.create_timer(0.1, self._publish_state, callback_group=group)
        self.server = ActionServer(
            self, ArmTask, '/manipulation/execute',
            execute_callback=self._execute,
            cancel_callback=lambda _goal: CancelResponse.ACCEPT,
            callback_group=group,
        )
        motions = self._motions()
        taught = [name for name, poses in motions['operations'].items()
                  if poses]
        self.get_logger().info(
            f'Arm task server ready; motions: {self.motions_file}; stow '
            f'{"taught" if motions["stow"] else "NOT taught"}; operations '
            f'taught: {", ".join(taught) or "none"}'
        )

    # ---- inputs ------------------------------------------------------

    def _motions(self):
        try:
            return arm_motions.load(self.motions_file)
        except (OSError, ValueError) as problem:
            self.get_logger().error(f'Arm motions unreadable: {problem}')
            return {'stow': None, 'operations': {}}

    def _stow(self):
        # Read again every few seconds so a newly taught pose is seen.
        now = time.monotonic()
        if now - self.stow_read_at > 3.0:
            self.stow_read_at = now
            self.stow_pose = self._motions()['stow']
        return self.stow_pose

    def _on_joints(self, message):
        if len(message.position) >= len(arm_motions.JOINTS):
            self.joints = list(message.position[:len(arm_motions.JOINTS)])
            self.joints_at = time.monotonic()

    def _on_odom(self, message):
        twist = message.twist.twist
        self.base_speed = (
            (twist.linear.x ** 2 + twist.linear.y ** 2) ** 0.5,
            abs(twist.angular.z),
        )
        self.base_at = time.monotonic()

    def _on_stop(self, message):
        self.stop_active = bool(message.data)

    def _on_status(self, message):
        # No tray sensor: the user's confirmation is what changes it.
        before, self.task_state = self.task_state, message.state
        if message.state in ('CANCELED', 'FAILED') or before == message.state:
            return
        if before == 'WAIT_TAKE':
            self._set_tray(False)
        elif before == 'WAIT_LOAD':
            self._set_tray(True)

    def _set_tray(self, loaded):
        if self.loaded and not loaded:
            self.empty_since = time.monotonic()
        self.loaded = loaded

    def _fresh_joints(self):
        if time.monotonic() - self.joints_at > self.state_timeout:
            return None
        return self.joints

    def _stowed(self):
        joints, stow = self._fresh_joints(), self._stow()
        if joints is None or stow is None:
            return None
        return arm_motions.near(joints, stow, self.stow_tolerance)

    # ---- /robot/state ------------------------------------------------

    def _publish_state(self):
        message = RobotState()
        message.header.stamp = self.get_clock().now().to_msg()
        message.tray_state = 'LOADED' if self.loaded else 'EMPTY'
        if not self.loaded:
            message.empty_stable_seconds = (
                time.monotonic() - self.empty_since
            )
        stowed = self._stowed()
        if stowed is not None:
            message.arms_stowed_valid = True
            message.arms_stowed = stowed and not self.busy
        if (self.base_speed is not None
                and time.monotonic() - self.base_at <= self.state_timeout):
            message.base_stopped_valid = True
            message.base_stopped = (
                self.base_speed[0] <= self.stopped[0]
                and self.base_speed[1] <= self.stopped[1]
            )
        message.safety_ok_valid = True
        message.safety_ok = not self.stop_active
        self.state_pub.publish(message)

    # ---- motion ------------------------------------------------------

    def _send_chunk(self, start, goal):
        message = JointTrajectory()
        message.header.frame_id = 'policy_action'
        message.joint_names = [f'{name}.pos' for name in arm_motions.JOINTS]
        step = self.speed / CHUNK_HZ
        pose = list(start)
        for index in range(CHUNK_POINTS):
            pose = arm_motions.step_towards(pose, goal, step)
            nanoseconds = round(index / CHUNK_HZ * 1e9)
            message.points.append(JointTrajectoryPoint(
                positions=pose,
                time_from_start=Duration(
                    sec=nanoseconds // 10 ** 9,
                    nanosec=nanoseconds % 10 ** 9,
                ),
            ))
        self.trajectory_pub.publish(message)

    async def _move(self, handle, goal, deadline):
        """Move to one pose. Returns '' when there, else why it stopped."""
        best = float('inf')
        stalled = 0
        while True:
            if handle.is_cancel_requested:
                return 'CANCELED'
            if self.stop_active:
                return 'SAFETY_STOP'
            if time.monotonic() > deadline:
                return 'TIMEOUT'
            joints = self._fresh_joints()
            if joints is None:
                return 'ARM_STATE_MISSING'
            worst = max(abs(g - j) for g, j in zip(goal, joints))
            if worst <= self.tolerance:
                return ''
            stalled = stalled + 1 if worst > best - 0.05 else 0
            best = min(best, worst)
            if stalled >= STALL_CHUNKS:
                return 'ARM_BLOCKED'
            # Each chunk starts from the measured pose: the servos lag
            # the command, and the bridge holds where the arm is when a
            # chunk ends.
            self._send_chunk(joints, goal)
            end = time.monotonic() + CHUNK_POINTS / CHUNK_HZ - 0.05
            while time.monotonic() < end:
                if handle.is_cancel_requested or self.stop_active:
                    break
                await sleep(self, 0.05, self.group)

    async def _execute(self, handle):
        goal = handle.request
        result = ArmTask.Result()

        def finish(error=''):
            result.arms_stowed = bool(self._stowed())
            result.error = error
            result.success = not error
            if not error:
                handle.succeed()
            elif error == 'CANCELED':
                handle.canceled()
            else:
                handle.abort()
            self.get_logger().info(
                f'{goal.operation}: {error or "done"}'
                f' (stowed: {result.arms_stowed})'
            )
            return result

        handle.publish_feedback(ArmTask.Feedback(stage='CHECKING'))
        motions = self._motions()
        poses = motions['operations'].get(goal.operation)
        if goal.operation not in arm_motions.OPERATIONS:
            return finish('UNKNOWN_OPERATION')
        if self.busy:
            return finish('ARM_BUSY')
        if self.stop_active:
            return finish('SAFETY_STOP')
        if self._fresh_joints() is None:
            return finish('ARM_STATE_MISSING')
        if motions['stow'] is None:
            return finish('NO_STOW_POSE_TAUGHT')
        if not poses:
            return finish('NO_MOTION_TAUGHT')
        self.get_logger().info(
            f'{goal.operation} at {goal.target_id!r} '
            f'({goal.object_name or "no object"}): {len(poses)} poses'
        )
        timeout = goal.timeout_s if goal.timeout_s > 0 else 120.0
        deadline = time.monotonic() + timeout
        self.busy = True
        try:
            handle.publish_feedback(ArmTask.Feedback(stage='ACTING'))
            for pose in poses:
                problem = await self._move(handle, pose, deadline)
                if problem:
                    # Stay where it stopped: moving on blind is worse.
                    return finish(problem)
            # Nothing can check the outcome yet (no tray sensor).
            handle.publish_feedback(ArmTask.Feedback(stage='VERIFYING'))
            handle.publish_feedback(ArmTask.Feedback(stage='STOWING'))
            problem = await self._move(handle, motions['stow'], deadline)
            if problem:
                return finish(problem)
        finally:
            self.busy = False
        if goal.operation == 'PICK_TO_TRAY':
            self._set_tray(True)
        elif goal.operation == 'DROP_TRASH':
            self._set_tray(False)
        return finish()


def main(args=None):
    """Run the arm task server."""
    rclpy.init(args=args)
    node = ArmTaskServer()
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
