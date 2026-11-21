"""
The arm station: the arm Jetson's side of the link to the main Jetson.

* ``/manipulation/execute`` (``ArmTask.action``): runs the operation's
  policy (ACT or SmolVLA) on both arms with LeRobot, then reads the arms
  to report whether they are stowed. See README.md for the checks before
  a start and the reasons to stop.
* ``/arm/head/image/compressed`` in: the head camera from the main
  Jetson, served to LeRobot as a ZMQ camera on localhost (head_relay).
* ``/robot/state`` in: the main Jetson's heartbeat; the base must stand
  still while the arms work.
* ``/safety/stop_active``, ``/safety/estop_latched`` in (latched): the
  soft stop ends the policy (arms back to the start), the hard stop kills
  it (arms hold where they are).
* ``/arm_station/status`` (``ArmStationStatus.msg``) out, at 2 Hz.
* ``/arm_station/check``, ``/arm_station/release``,
  ``/arm_station/teach_stow`` (``std_srvs/Trigger``): read the arms now;
  turn their torque off (to put them where they belong by hand); save
  where they are now as the stow pose.
"""

from datetime import datetime
from pathlib import Path
import threading
import time

from ament_index_python.packages import get_package_share_directory
from arm_station import config as settings
from arm_station.head_relay import HeadRelay, Rate
from arm_station.supervisor import (
    check_problem, Inputs, PolicyProcess, run_json, start_problem,
    stop_reason,
)
import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy, qos_profile_sensor_data, QoSProfile, ReliabilityPolicy,
)
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Bool
from std_srvs.srv import Trigger
from xlerobot_interfaces.action import ArmTask
from xlerobot_interfaces.msg import ArmStationStatus, RobotState

STOP_GRACE_S = 20.0     # a stopped policy that has not ended by then: kill


class ArmStation(Node):
    """Serve the arm operations of the main Jetson."""

    def __init__(self):
        super().__init__('arm_station')
        share = Path(get_package_share_directory('arm_station'))
        self.declare_parameter(
            'config_file', str(share / 'config' / 'arm_station.yaml'))
        path = str(self.get_parameter('config_file').value)
        self.config = settings.load(path)
        # commands/ is installed in the share folder; LeRobot runs from it.
        self.cwd = str(share)
        self.log_dir = Path(self.config.log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.lock = threading.Lock()
        self.serial = threading.Lock()      # one user of the arms at a time
        self.state, self.detail, self.operation = 'IDLE', '', ''
        self.busy = False
        self.holding = False
        self.reading, self.reading_at, self.is_stowed = None, None, None
        self.finished = 0
        self.last = ('', False, '')
        self.stop_active = False
        self.estop_latched = False
        self.main = Rate()
        self.base_stopped = False
        self.relay = HeadRelay(self.config.head_zmq_port)
        group = ReentrantCallbackGroup()

        self.create_subscription(
            CompressedImage, '/arm/head/image/compressed',
            lambda message: self.relay.publish(message.data),
            qos_profile_sensor_data, callback_group=group)
        self.create_subscription(
            RobotState, '/robot/state', self._on_robot_state, 10,
            callback_group=group)
        latched = QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(
            Bool, '/safety/stop_active', self._on_stop, latched,
            callback_group=group)
        self.create_subscription(
            Bool, '/safety/estop_latched', self._on_estop, latched,
            callback_group=group)
        self.status_pub = self.create_publisher(
            ArmStationStatus, '/arm_station/status', 10)
        self.create_timer(0.5, self._publish_status, callback_group=group)
        self.create_timer(1.0, self._idle_check, callback_group=group)
        self.create_service(Trigger, '/arm_station/check', self._on_check,
                            callback_group=group)
        self.create_service(Trigger, '/arm_station/release',
                            self._on_release, callback_group=group)
        self.create_service(Trigger, '/arm_station/teach_stow',
                            self._on_teach_stow, callback_group=group)
        self.server = ActionServer(
            self, ArmTask, '/manipulation/execute',
            execute_callback=self._execute,
            goal_callback=lambda _goal: GoalResponse.ACCEPT,
            cancel_callback=lambda _goal: CancelResponse.ACCEPT,
            callback_group=group)

        ready = settings.ready_operations(self.config)
        self.get_logger().info(
            f'Arm station ready ({path}); policies: '
            + (', '.join(f'{op} ({kind})' for op, kind in ready.items())
               or 'none')
            + f'; stow pose {"set" if self._stow() else "NOT set"}')
        threading.Thread(target=self._check, daemon=True).start()

    # ---- inputs ------------------------------------------------------

    def _on_robot_state(self, message):
        self.main.add()
        self.base_stopped = bool(message.base_stopped_valid
                                 and message.base_stopped)

    def _on_stop(self, message):
        self.stop_active = bool(message.data)

    def _on_estop(self, message):
        latched = bool(message.data)
        released = self.estop_latched and not latched
        self.estop_latched = latched
        if released and self.holding:
            # The arms still hold where they stopped: read where they are.
            with self.lock:
                self.holding = False
                self._set('IDLE', 'hard stop released; arms still hold '
                          'where they stopped')
            threading.Thread(target=self._check, daemon=True).start()

    def _stow(self):
        return settings.load_stow(self.config.stow_file)

    def _inputs(self):
        return Inputs(
            busy=self.busy or self.holding,
            estop_latched=self.estop_latched,
            stop_active=self.stop_active,
            main_age_s=self.main.age(),
            base_stopped=self.base_stopped,
            head_age_s=self.relay.received.age(),
            devices=settings.devices(self.config),
            ready=settings.ready_operations(self.config),
            stow_set=self._stow() is not None,
        )

    def _set(self, state, detail='', operation=None):
        self.state, self.detail = state, detail
        if operation is not None:
            self.operation = operation

    # ---- reading the arms ---------------------------------------------

    def _check(self):
        """Read both arms (no torque change); return the reading."""
        with self.serial:
            reading = run_json(settings.tool_command(self.config, 'read'),
                               self.cwd)
        stowed = settings.stowed(reading, self._stow(),
                                 self.config.stow_tolerance_deg)
        with self.lock:
            self.reading, self.reading_at = reading, time.monotonic()
            self.is_stowed = stowed
        if reading is None:
            self.get_logger().error('Reading the arms failed (LeRobot?)')
        else:
            for side in settings.SIDES:
                arm = reading.get(side) or {}
                if not arm.get('responding'):
                    self.get_logger().warn(
                        f'{side} arm does not answer: {arm.get("error")}')
        return reading

    def _idle_check(self):
        every = self.config.idle_check_s
        if every <= 0 or self.busy or self.holding:
            return
        if self.reading_at is None or (
                time.monotonic() - self.reading_at >= every):
            self.reading_at = time.monotonic()  # no second one meanwhile
            threading.Thread(target=self._check, daemon=True).start()

    def _on_check(self, _request, response):
        if self.busy:
            response.success, response.message = False, 'busy'
            return response
        reading = self._check()
        response.success = reading is not None
        response.message = f'stowed: {self.is_stowed}; {reading}'
        return response

    def _on_release(self, _request, response):
        if self.busy:
            response.success, response.message = False, 'busy'
            return response
        with self.serial:
            result = run_json(settings.tool_command(self.config, 'release'),
                              self.cwd)
        response.success = bool(result) and all(
            (result.get(side) or {}).get('responding')
            for side in settings.SIDES)
        response.message = f'torque off: {result}'
        self.get_logger().warn('Arms released (torque off) on request')
        return response

    def _on_teach_stow(self, _request, response):
        if self.busy or self.holding:
            response.success, response.message = False, 'busy'
            return response
        reading = self._check()
        if reading is None or not all(
                (reading.get(side) or {}).get('joints')
                for side in settings.SIDES):
            response.success = False
            response.message = f'cannot read both arms: {reading}'
            return response
        settings.save_stow(self.config.stow_file, {
            side: reading[side]['joints'] for side in settings.SIDES})
        with self.lock:
            self.is_stowed = True
        response.success = True
        response.message = f'stow pose saved to {self.config.stow_file}'
        self.get_logger().info(response.message)
        return response

    # ---- one operation -------------------------------------------------

    def _execute(self, handle):
        goal = handle.request
        operation = goal.operation
        handle.publish_feedback(ArmTask.Feedback(stage='CHECKING'))
        with self.lock:
            problem = start_problem(self._inputs(), operation, self.config)
            if not problem:
                self.busy = True
                self._set('CHECKING', 'reading the arms', operation)
        if problem:
            return self._finish(handle, operation, problem)
        try:
            return self._run(handle, goal)
        finally:
            with self.lock:
                self.busy = False
                if not self.holding:
                    self._set('IDLE', '', '')

    def _run(self, handle, goal):
        operation = goal.operation
        reading = self._check()
        problem = check_problem(reading, self.is_stowed)
        if problem:
            return self._finish(handle, operation, problem)
        if handle.is_cancel_requested:
            return self._finish(handle, operation, 'CANCELED')
        seconds = settings.duration(self.config, operation, goal.timeout_s)
        if seconds <= 0:
            return self._finish(handle, operation, 'TIMEOUT')
        instruction = goal.instruction or (
            self.config.policies[operation].instruction)
        stamp = f'{datetime.now():%Y%m%d_%H%M%S}_{operation}'
        self.get_logger().info(
            f'{operation}: policy {seconds:.0f} s, instruction '
            f'{instruction!r} (log {self.log_dir / stamp}.log)')
        with self.serial:
            process = PolicyProcess(
                settings.rollout_command(
                    self.config, operation, instruction, seconds),
                self.cwd, self.log_dir / f'{stamp}.log',
                env={'ACTION_TRACE_PATH': str(
                    self.log_dir / f'{stamp}_action_trace.jsonl')})
            with self.lock:
                self._set('RUNNING', f'policy for {seconds:.0f} s')
            handle.publish_feedback(ArmTask.Feedback(stage='ACTING'))
            reason, stopped_at = self._watch(handle, goal, process)
            code = process.wait(timeout=30.0)
            if code is None:
                process.kill()
                code = process.wait()
        if reason == 'ESTOP_HOLD':
            with self.lock:
                self.holding, self.is_stowed = True, False
                self._set('HOLDING', 'hard stop: arms hold where they '
                          'stopped until it is released')
            return self._finish(handle, operation, reason)
        with self.lock:
            self._set('STOWING', 'reading the arms after the policy')
        if not reason:      # a stop has said STOWING already
            handle.publish_feedback(ArmTask.Feedback(stage='STOWING'))
        self._check()
        if reason:
            return self._finish(handle, operation, reason)
        if code != 0:
            self.get_logger().error(
                f'{operation}: LeRobot ended with {code}: '
                + ' | '.join(process.tail()))
            return self._finish(handle, operation, 'POLICY_FAILED')
        return self._finish(handle, operation, '')

    def _watch(self, handle, goal, process):
        """Watch a running policy; return (reason it was stopped, when)."""
        start = time.monotonic()
        limit = goal.timeout_s - 3.0 if goal.timeout_s > 0 else (
            self.config.startup_s + self.config.policies[
                goal.operation].duration_s + self.config.return_s + 30.0)
        reason, stopped_at = '', None
        while process.running():
            now = time.monotonic()
            found = stop_reason(self._inputs(), self.config,
                                handle.is_cancel_requested,
                                now - start > limit)
            if found == 'ESTOP_HOLD' and not process.killed:
                reason = found
                process.kill()
                self.get_logger().error('Hard stop: policy killed, arms hold')
            elif found and not reason:
                reason, stopped_at = found, now
                process.stop()
                self.get_logger().warn(
                    f'{goal.operation}: {found}, ending the policy')
                with self.lock:
                    self._set('STOWING', f'{found}: arms going back')
                handle.publish_feedback(ArmTask.Feedback(stage='STOWING'))
            elif (stopped_at is not None and not process.killed
                  and now - stopped_at > STOP_GRACE_S):
                self.get_logger().error(
                    'The policy did not end after the stop: killed')
                process.kill()
            time.sleep(0.1)
        return reason, stopped_at

    def _finish(self, handle, operation, error):
        result = ArmTask.Result()
        result.success = not error
        result.error = error
        result.arms_stowed = bool(self.is_stowed)
        if not error:
            handle.succeed()
        elif error == 'CANCELED' and handle.is_cancel_requested:
            handle.canceled()
        else:
            handle.abort()
        with self.lock:
            self.finished += 1
            self.last = (operation, result.success, error)
        self.get_logger().info(
            f'{operation}: {error or "done"} (stowed: {result.arms_stowed})')
        return result

    # ---- /arm_station/status -------------------------------------------

    def _publish_status(self):
        found = settings.devices(self.config)
        ready = settings.ready_operations(self.config)
        message = ArmStationStatus()
        message.header.stamp = self.get_clock().now().to_msg()
        with self.lock:
            message.state, message.detail = self.state, self.detail
            message.operation = self.operation
            reading, reading_at = self.reading, self.reading_at
            stowed = self.is_stowed
            message.finished_count = self.finished
            (message.last_operation, message.last_success,
             message.last_error) = self.last
        message.left_arm_connected = found['left_arm']
        message.right_arm_connected = found['right_arm']
        message.left_wrist_camera_connected = found['left_wrist']
        message.right_wrist_camera_connected = found['right_wrist']
        if reading is not None:
            message.left_arm_responding = bool(
                (reading.get('left') or {}).get('responding'))
            message.right_arm_responding = bool(
                (reading.get('right') or {}).get('responding'))
        message.check_age_s = (-1.0 if reading_at is None or reading is None
                               else time.monotonic() - reading_at)
        age = self.relay.received.age()
        message.head_image_hz = self.relay.received.hz()
        message.head_image_age_s = -1.0 if age is None else age
        message.operations_ready = list(ready)
        message.policy_types = list(ready.values())
        message.stow_pose_set = self._stow() is not None
        message.arms_stowed_valid = stowed is not None
        message.arms_stowed = bool(stowed)
        message.estop_latched = self.estop_latched
        main_age = self.main.age()
        message.main_link_ok = (main_age is not None
                                and main_age <= self.config.main_timeout_s)
        self.status_pub.publish(message)


def main(args=None):
    """Run the arm station."""
    rclpy.init(args=args)
    node = ArmStation()
    executor = MultiThreadedExecutor(num_threads=6)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.relay.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
