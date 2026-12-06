"""
Task Manager node: runs tasks and reports their state.

Interfaces (see the interface spec in ``docs/``):

* ``/interaction/wake`` (``Wake.srv``): the wake word was heard; turn to
  face the speaker, then listen.
* ``/task/submit`` (``SubmitTask.srv``): start a task.
* ``/task/control`` (``TaskControl.srv``): ``ARM`` to take the next wake
  word (needed when ``wake_needs_start`` is true), ``CANCEL`` the current
  task, ``CONFIRM`` that the user has loaded or emptied the tray,
  ``LISTEN_END`` when no command was heard, ``CONTINUE`` from a
  breakpoint, or ``RESET`` after a failure.
* ``/task/status`` (``TaskStatus.msg``): published on every change, and
  kept for late subscribers.
* ``/navigation/move_to`` (``MoveTo.action``),
  ``/object_approach/align`` (``ApproachObject.action``) and
  ``/manipulation/execute`` (``ArmTask.action``): the modules it drives.
* ``/robot/state`` (``RobotState.msg``): tray and safety observations.

While an arm step runs (``quiet_during_arm``), Nav2, RTAB-Map and
move_to_server are paused (``quiet_mode``); the step's result goes to the
state machine once they are back, so the next navigation finds them.

The state machine itself is ``task_fsm.TaskFsm``; this node only connects
it to ROS. Every step is also written to a JSON-lines log, one file per
run, under ``log_dir``.
"""

from datetime import datetime
import json
from pathlib import Path

from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_share_directory
from mlkdrg_control import arm_instructions
from mlkdrg_control.quiet_mode import QuietMode
from mlkdrg_control.task_fsm import FsmConfig, TaskFsm
from rcl_interfaces.msg import SetParametersResult
import rclpy
from rclpy.action import ActionClient
from rclpy.exceptions import ParameterUninitializedException
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_srvs.srv import Trigger
from xlerobot_interfaces.action import ApproachObject, ArmTask, MoveTo
from xlerobot_interfaces.msg import ArmStationStatus, RobotState, TaskStatus
from xlerobot_interfaces.srv import ArmCommand, SubmitTask, TaskControl, Wake

# Tuple settings: ROS has no type for an empty list, so these are
# declared without a default, and [''] clears one from the command line.
LIST_SETTINGS = ('debug_pause_after', 'align_waypoints', 'table_waypoints')
# /arm_station/status older than this: the arm Jetson is not answering.
ARM_STATION_STALE_S = 5.0

ROBOT_STATE_FIELDS = (
    'tray_state', 'empty_stable_seconds',
    'base_stopped', 'base_stopped_valid',
    'arms_stowed', 'arms_stowed_valid',
    'hands_clear', 'hands_clear_valid',
    'departure_area_clear', 'departure_area_clear_valid',
    'safety_ok', 'safety_ok_valid',
)


class TaskManager(Node):
    """Connect the task state machine to ROS."""

    def __init__(self):
        super().__init__('task_manager')
        config = self.config = FsmConfig()
        for name, default in vars(config).items():
            if name in LIST_SETTINGS:
                self.declare_parameter(name, Parameter.Type.STRING_ARRAY)
                try:
                    value = self.get_parameter(name).value
                except ParameterUninitializedException:
                    value = default     # not given: the node run by hand
            else:
                value = self.declare_parameter(name, default).value
            self._apply(name, value)
        # Breakpoints and timeouts may be changed while running:
        #   ros2 param set /task_manager debug_pause_after "['pick']"
        self.add_on_set_parameters_callback(self._on_parameters)
        self.declare_parameter(
            'log_dir', str(Path.home() / '.ros' / 'mlkdrg_task_logs')
        )
        log_dir = Path(str(self.get_parameter('log_dir').value))
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = log_dir / f'{datetime.now():%Y%m%d_%H%M%S}.jsonl'
        # The sentence each arm operation gives the arm's policy.
        self.declare_parameter('arm_instructions_file', '')
        self.instructions = self._load_instructions(
            str(self.get_parameter('arm_instructions_file').value))

        self.robot_state_message = None
        self.robot_state_received = None
        self.goal_handle = None
        self.cancel_wanted = False

        self.status_pub = self.create_publisher(
            TaskStatus, '/task/status',
            QoSProfile(
                depth=10,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            ),
        )
        self.nav_client = ActionClient(self, MoveTo, '/navigation/move_to')
        self.arm_client = ActionClient(
            self, ArmTask, '/manipulation/execute'
        )
        self.align_client = ActionClient(
            self, ApproachObject, '/object_approach/align'
        )
        self.arm_command = self.create_client(
            ArmCommand, '/arm_station/command')
        self.arm_go_stow = self.create_client(Trigger, '/arm_station/go_stow')
        self.create_subscription(
            RobotState, '/robot/state', self._on_robot_state, 10
        )
        # What the arm Jetson can run now (operations_ready), to refuse a
        # task whose arm steps have no model before the base sets off.
        self.station_message = None
        self.station_received = None
        self.create_subscription(
            ArmStationStatus, '/arm_station/status', self._on_station, 10
        )
        # Pause what the arm does not need while it works.
        self.declare_parameter('quiet_during_arm', True)
        self.quiet = QuietMode(
            self, bool(self.get_parameter('quiet_during_arm').value))
        self.quiet_command = None   # the arm step that paused them
        self.create_timer(1.0, self._quiet_watch)
        self.fsm = TaskFsm(self, config)
        self.create_service(Wake, '/interaction/wake', self._on_wake)
        self.create_service(SubmitTask, '/task/submit', self._on_submit)
        self.create_service(TaskControl, '/task/control', self._on_control)
        self.create_timer(0.1, self.fsm.tick)

        self.publish_status(self.fsm.status())
        if not config.require_robot_state:
            self.get_logger().warn(
                'require_robot_state is false: the base and arm are '
                'started without checking /robot/state'
            )
        if config.align_waypoints:
            self.get_logger().info(
                'Fine positioning on the object after arriving at: '
                + ', '.join(config.align_waypoints)
            )
        self.get_logger().info(f'Task manager ready; log: {self.log_path}')

    def _apply(self, name, value):
        if name in LIST_SETTINGS:
            value = tuple(str(item) for item in value or () if item)
        setattr(self.config, name, value)

    def _on_parameters(self, parameters):
        for parameter in parameters:
            if parameter.name == 'use_arm' and parameter.value != self.config.use_arm:
                if self.fsm.state not in ('IDLE', 'FAILED'):
                    return SetParametersResult(successful=False, reason='BUSY')
        for parameter in parameters:
            if hasattr(self.config, parameter.name):
                self._apply(parameter.name, parameter.value)
                self.get_logger().info(
                    f'{parameter.name} = '
                    f'{getattr(self.config, parameter.name)!r}'
                )
        return SetParametersResult(successful=True)

    # ---- what the state machine calls --------------------------------

    def navigation_ready(self):
        """Return whether the MoveTo server is up."""
        return self.nav_client.server_is_ready()

    def arm_ready(self):
        """Return whether the ArmTask server is up."""
        return self.arm_client.server_is_ready()

    def align_ready(self):
        """Return whether the object approach server is up."""
        return self.align_client.server_is_ready()

    def arm_model_problem(self, operations):
        """
        Return why the arm cannot do ``operations`` now, or ''.

        From the arm station's status: NO_ARM_MODEL when one has no model
        (nothing loaded on the console's Arm page, or a model without that
        task), ARM_STATION_SILENT when the status stopped coming. No
        status ever (no arm station, as with sim_robot): '' (not checked).
        """
        message = self.station_message
        if message is None:
            return ''
        age = self.get_clock().now() - self.station_received
        if age.nanoseconds * 1e-9 > ARM_STATION_STALE_S:
            return 'ARM_STATION_SILENT'
        ready = set(message.operations_ready)
        if all(op in ready for op in operations):
            return ''
        return 'NO_ARM_MODEL'

    def robot_state(self):
        """Return the latest robot state as a dict, or None."""
        message = self.robot_state_message
        if message is None:
            return None
        state = {name: getattr(message, name) for name in ROBOT_STATE_FIELDS}
        age = self.get_clock().now() - self.robot_state_received
        state['age_s'] = age.nanoseconds * 1e-9
        return state

    def publish_status(self, status):
        """Publish one ``/task/status`` message."""
        message = TaskStatus()
        message.header.stamp = self.get_clock().now().to_msg()
        message.task_id = status['task_id']
        message.task_type = status['task_type']
        message.state = status['state']
        message.step = status['step']
        message.active_command_id = status['active_command_id']
        message.error = status['error']
        self.status_pub.publish(message)

    def log(self, event, **data):
        """Append one event to the run's JSON-lines log."""
        record = {
            'time': datetime.now().isoformat(timespec='milliseconds'),
            'event': event, **data,
        }
        with self.log_path.open('a', encoding='utf-8') as log_file:
            log_file.write(json.dumps(record, default=str) + '\n')
        if event == 'state':
            text = data['state'] + (
                f' ({data["error"]})' if data['error'] else ''
            )
            if data['state'] == 'PAUSED':
                text += (f' after {self.fsm.step!r}: send CONTINUE or '
                         'CANCEL on /task/control')
            self.get_logger().info(f'State: {text}')
        elif event in ('wake', 'wake_ignored', 'armed', 'task_accepted', 'step_start', 'step_done',
                       'step_abort', 'cancel_requested',
                       'user_confirmed'):
            details = ' '.join(f'{k}={v}' for k, v in data.items())
            self.get_logger().info(f'{event}: {details}')

    def start_navigation(self, command_id, target_type, waypoint,
                         yaw_degrees, timeout_s):
        """Send a MoveTo goal."""
        goal = MoveTo.Goal()
        goal.task_id = self._task_id()
        goal.command_id = command_id
        goal.target_type = target_type
        goal.waypoint = waypoint
        goal.yaw_degrees = float(yaw_degrees)
        goal.timeout_s = float(timeout_s)
        self._send(self.nav_client, goal, command_id)

    def start_back_off(self, command_id, distance_m, timeout_s):
        """Send a MoveTo goal that drives straight back ``distance_m``."""
        goal = MoveTo.Goal()
        goal.task_id = self._task_id()
        goal.command_id = command_id
        goal.target_type = 'BACK'
        goal.x = float(distance_m)
        goal.timeout_s = float(timeout_s)
        self._send(self.nav_client, goal, command_id)

    def start_arm(self, command_id, operation, target_id, object_name,
                  description, timeout_s):
        """Send an ArmTask goal."""
        goal = ArmTask.Goal()
        goal.task_id = self._task_id()
        goal.command_id = command_id
        goal.operation = operation
        goal.target_id = target_id
        goal.object_name = object_name
        goal.description = description
        goal.instruction = arm_instructions.instruction(
            self.instructions, operation, object_name, target_id)
        goal.timeout_s = float(timeout_s)
        self.get_logger().info(
            f'Arm: {operation}, instruction {goal.instruction!r}')
        self.quiet_command = command_id
        self.quiet.pause(f'arm step {operation}')
        self._send(self.arm_client, goal, command_id)

    def prepare_arm(self, operation, target=''):
        """Ask the arm station to stow and load while the base drives.

        ``target`` (the waypoint) goes in the request's ``instruction``,
        unused by PREPARE otherwise: the station picks its model there.
        """
        self._arm_command('PREPARE', operation, target)

    def sleep_arm(self):
        """Ask the arm station to unload and sleep."""
        self._arm_command('SLEEP')

    def stow_arm(self):
        """Ask the arm station to move the arms to the stow pose."""
        if not self.arm_go_stow.service_is_ready():
            self.get_logger().warn(
                'Arm stow: /arm_station/go_stow is not there')
            return
        self.get_logger().warn(
            'The arms are not in the stow pose: asking the arm station to '
            'stow them before the base moves')
        future = self.arm_go_stow.call_async(Trigger.Request())

        def done(future):
            reply = future.result()
            if reply is None or not reply.success:
                self.get_logger().warn(
                    'Arm stow: refused, '
                    f'{reply.message if reply else "no answer"}')
            else:
                self.get_logger().info(f'Arm stow: {reply.message}')
        future.add_done_callback(done)

    def _arm_command(self, command, operation='', instruction=''):
        if not self.arm_command.service_is_ready():
            self.get_logger().warn(
                f'Arm {command}: /arm_station/command is not there')
            return
        request = ArmCommand.Request()
        request.command = command
        request.operation = operation
        request.instruction = instruction
        future = self.arm_command.call_async(request)

        def done(future):
            reply = future.result()
            if reply is None or not reply.success:
                self.get_logger().warn(
                    f'Arm {command} {operation}: refused, '
                    f'{reply.error if reply else "no answer"}')
            else:
                self.get_logger().info(f'Arm {command}: {reply.message}')
        future.add_done_callback(done)

    def _load_instructions(self, path):
        """Read the arm's sentences; '' is the packaged file."""
        if not path:
            path = str(Path(get_package_share_directory('mlkdrg_control'))
                       / 'config' / 'arm_instructions.yaml')
        try:
            table = arm_instructions.load(path)
        except (OSError, ValueError) as problem:
            self.get_logger().error(f'Arm instructions unreadable: {problem}')
            return {}
        missing = [op for op in arm_instructions.OPERATIONS
                   if op not in table]
        if missing:
            self.get_logger().warn(
                f'No arm instruction for {", ".join(missing)} in {path}: '
                'the arm Jetson uses its own default sentence')
        return table

    def start_align(self, command_id, waypoint, timeout_s):
        """Send an ApproachObject goal."""
        goal = ApproachObject.Goal()
        goal.task_id = self._task_id()
        goal.command_id = command_id
        goal.waypoint = waypoint
        goal.timeout_s = float(timeout_s)
        self._send(self.align_client, goal, command_id)

    def _task_id(self):
        # The turn after a wake word belongs to no task.
        return self.fsm.task['id'] if self.fsm.task else ''

    def cancel_active(self):
        """Cancel the goal that is running."""
        if self.goal_handle is not None:
            self.goal_handle.cancel_goal_async()
        else:
            # The server has not answered yet; cancel once it accepts.
            self.cancel_wanted = True

    # ---- actions -----------------------------------------------------

    def _send(self, client, goal, command_id):
        self.goal_handle = None
        self.cancel_wanted = False
        future = client.send_goal_async(goal)
        future.add_done_callback(
            lambda done: self._on_goal_response(done, command_id)
        )

    def _on_goal_response(self, future, command_id):
        handle = future.result()
        if handle is None or not handle.accepted:
            self._report(command_id, False, 'REJECTED')
            return
        active = self.fsm.active
        if active is None or active['command_id'] != command_id:
            handle.cancel_goal_async()  # the task moved on meanwhile
            return
        self.goal_handle = handle
        if self.cancel_wanted:
            handle.cancel_goal_async()
        handle.get_result_async().add_done_callback(
            lambda done: self._on_result(done, command_id)
        )

    def _on_result(self, future, command_id):
        wrapped = future.result()
        result = wrapped.result
        self.goal_handle = None
        error = result.error
        if not result.success and not error:
            error = ('CANCELED'
                     if wrapped.status == GoalStatus.STATUS_CANCELED
                     else 'ABORTED')
        info = {}
        if hasattr(result, 'turned_degrees'):
            info['turned_degrees'] = round(result.turned_degrees, 1)
        if hasattr(result, 'depth_m'):
            info['depth_m'] = round(result.depth_m, 3)
            info['lateral_m'] = round(result.lateral_m, 3)
        if hasattr(result, 'arms_stowed'):
            info['arms_stowed'] = result.arms_stowed
            if result.success and not result.arms_stowed:
                # The arm must be stowed before the base may move again.
                if self.fsm.config.auto_stow_arm:
                    # The next base step has it stowed (and waits for it).
                    self.get_logger().warn(
                        'The arm step ended with the arms out: they are '
                        'stowed before the base moves')
                else:
                    self._report(command_id, False, 'ARMS_NOT_STOWED', info)
                    return
        self._report(command_id, result.success, error, info)

    def _report(self, command_id, success, error, info=None):
        """
        Give a step's result to the state machine.

        After an arm step, only once what was paused for it is back.
        """
        def report():
            self.fsm.step_result(command_id, success, error, info or {})
        if command_id is not None and command_id == self.quiet_command:
            self.quiet_command = None
            self.quiet.resume(report)
        else:
            report()

    def _quiet_watch(self):
        """
        Resume if the arm step that paused things ended without a result.

        The task was reset, or the arm station vanished.
        """
        if self.quiet_command is None:
            if self.quiet.active:
                self.quiet.resume()
            return
        active = self.fsm.active
        if active is None or active.get('command_id') != self.quiet_command:
            self.get_logger().warn(
                'Arm step over without a result: resuming Nav2 and the rest')
            self.quiet_command = None
            self.quiet.resume()

    # ---- services and topics -----------------------------------------

    def _on_robot_state(self, message):
        self.robot_state_message = message
        self.robot_state_received = self.get_clock().now()

    def _on_station(self, message):
        self.station_message = message
        self.station_received = self.get_clock().now()

    def _on_wake(self, request, response):
        accepted, turning, error = self.fsm.wake(
            request.has_direction, request.yaw_degrees
        )
        response.accepted = accepted
        response.turning = turning
        response.state = self.fsm.state
        response.error = error
        return response

    def _on_submit(self, request, response):
        accepted, task_id, error = self.fsm.submit(
            request.task_type, request.object_name, request.description,
            request.location,
        )
        response.accepted = accepted
        response.task_id = task_id
        response.error = error
        if not accepted:
            self.get_logger().warn(
                f'Rejected {request.task_type or "(no type)"}: {error}'
            )
        return response

    def _on_control(self, request, response):
        success, state, error = self.fsm.control(
            request.task_id, request.operation
        )
        response.success = success
        response.state = state
        response.error = error
        return response


def main(args=None):
    """Run the task manager."""
    rclpy.init(args=args)
    node = TaskManager()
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
