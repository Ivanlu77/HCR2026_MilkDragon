"""
The arm station: the arms and their policy, for the Task Manager and the
console. Runs on the arm Jetson (arm:=remote) or on the main one
(arm:=local); the same node either way.

The policy is kept loaded between runs by a worker process
(commands/policy_worker.py, LeRobot), which owns both arms while it holds
a policy. See README.md for the checks and the reasons to stop.

* ``/arm_station/command`` (``ArmCommand.srv``): LOAD / START / STOP /
  UNLOAD by hand (the console's Arm workspace), of any model by its name
  (``models:`` in the settings: table, light, ...); PREPARE / SLEEP from
  the Task Manager (below). PREPARE's ``instruction`` is the waypoint
  the base drives to, for ``target_models``.
* ``/manipulation/execute`` (``ArmTask.action``): a task's arm operation:
  load its model (``policies:`` in the settings) if needed, run it, wait
  for the arms to come back.
* ``/arm/head/image/compressed`` in: the head camera, served to LeRobot as
  a ZMQ camera on localhost (head_relay).
* ``/robot/state`` in: the main Jetson's heartbeat; the base must stand
  still while the arms work.
* ``/safety/stop_active``, ``/safety/estop_latched`` in (latched): the
  soft stop ends a run (arms go back), the hard stop kills the worker
  (arms hold where they are, the policy is gone).
* ``/arm_station/status`` (``ArmStationStatus.msg``) out, at 2 Hz.
* ``/arm_station/data/command`` (``std_msgs/String``, JSON) in and
  ``/arm_station/data/status`` (JSON, 2 Hz) out: recording training data
  (the console's Data page, commands/data_worker.py): by hand with the
  leader arms on the laptop, or DAgger (a model acts, the person corrects).
  Opening it unloads the policy (the data worker owns the arms); while it
  is open no policy loads and the state is DATA. See :meth:`_on_data`.
* ``/arm_station/check``, ``/arm_station/release``,
  ``/arm_station/teach_stow``, ``/arm_station/go_stow``
  (``std_srvs/Trigger``): read the arms now; turn their torque off; save
  where they are as the stow pose; move them to it (state MOVING, joint
  space, no path planning; STOP or the soft stop ends it holding, the hard
  stop kills it holding). Only with no policy loaded (the worker owns the
  servo boards then).

Asleep and awake (``sleep_when_idle``): asleep, the station takes no head
pictures (``/arm/head/enable`` false, so arm_head_camera makes none) and
does not read the arms every ``idle_check_s``; its state is ASLEEP. It
wakes for anything that needs the arms: PREPARE, LOAD, a task's goal.
PREPARE ``operation`` (the Task Manager, as the base sets off for the
place where the arm works) wakes it, moves the arms to the stow pose if
they are not known to be there, and loads the policy, all while the base
drives; the goal on arrival then starts at once. SLEEP (after the task's
last arm operation) unloads the policy and puts the station back to sleep.
An UNLOAD by hand does too.

Preloaded models (``preload_models``): one worker holds every ACT model of
the settings on the GPU, loaded as soon as the arms are known to be stowed
and head pictures come (at start, and again after a hard stop once the
arms are back in the stow pose). LOAD, PREPARE and a task's goal find
their model there, and START / the goal pick it: a run starts at once.
SLEEP and the end of a task only put the station to sleep (no head
pictures); the models stay loaded, and the head relay repeats the last
picture while no policy runs, so LeRobot's head camera stays open. UNLOAD
by hand unloads them and lets go of the arms; LOAD, PREPARE or a goal
load them again.
"""

from dataclasses import replace
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time

from ament_index_python.packages import get_package_share_directory
from arm_station import config as settings
from arm_station.head_relay import HeadRelay, Rate
from arm_station.supervisor import (
    check_problem, Inputs, load_problem, run_json, run_problem, stop_reason,
)
from arm_station.worker import DataWorker, PolicyWorker
import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy, qos_profile_sensor_data, QoSProfile, ReliabilityPolicy,
)
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
from xlerobot_interfaces.action import ArmTask
from xlerobot_interfaces.msg import ArmStationStatus, RobotState
from xlerobot_interfaces.srv import ArmCommand

# The worker's state -> the station's (ArmStationStatus.state).
STATION_STATE = {
    'LOADING': 'LOADING', 'READY': 'READY', 'RUNNING': 'RUNNING',
    'RETURNING': 'STOWING', 'UNLOADING': 'UNLOADING', 'FAILED': 'FAULT',
}
BUSY_WORKER = ('LOADING', 'RUNNING', 'RETURNING', 'UNLOADING')
MOVE_WAIT_S = 120.0  # a move to the stow pose, at most
PRELOAD_EVERY_S = 5.0  # how often to try to preload when not loaded
DURATIONS_FILE = '~/.ros/arm_station_durations.json'
DURATION_RANGE_S = (1.0, 600.0)  # what SET_DURATION accepts
OVERRUN_S = 10.0     # a run this far past its duration is stopped here
DATA_COMMANDS = ('start', 'pause', 'resume', 'correct', 'save', 'discard',
                 'takeover', 'giveback', 'stop')
DATASETS_EVERY_S = 5.0  # how often to list the datasets on disk


class ArmStation(Node):
    """Serve the arm operations, by hand and for the Task Manager."""

    def __init__(self):
        super().__init__('arm_station')
        share = Path(get_package_share_directory('arm_station'))
        self.declare_parameter(
            'config_file', str(share / 'config' / 'arm_station.yaml'))
        path = str(self.get_parameter('config_file').value)
        self.config = settings.load(path)
        # Run durations set from the console (SET_DURATION), over the
        # settings' duration_s; kept across restarts.
        self.durations_file = Path(DURATIONS_FILE).expanduser()
        self._load_durations()
        # Every LeRobot process started from here (the policy worker,
        # arm_tool) inherits this: one calibration, the repository's.
        calibration = settings.calibration_env(self.config)
        os.environ.update(calibration)
        self.get_logger().info(
            'Calibration: ' + (', '.join(
                str(f) for f in settings.calibration_files(self.config))
                if calibration else "LeRobot's default folder"))
        # commands/ is installed in the share folder; LeRobot runs from it.
        self.cwd = str(share)
        self.log_dir = Path(self.config.log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.lock = threading.Lock()
        self.serial = threading.Lock()      # one user of the arms at a time
        self.control = threading.Lock()     # one load / unload at a time
        self.worker = None                  # PolicyWorker, or None
        self.chosen = ''                    # last model loaded on the Arm page
        self.goal_active = False
        self.run_reason = ''                # why the current run was stopped
        self.holding = False
        self.mover = None                   # arm_tool stow process, or None
        self.detail = ''
        self.reading, self.reading_at, self.is_stowed = None, None, None
        self.finished = 0
        self.last = ('', False, '')
        self.stop_active = False
        self.estop_latched = False
        self.main = Rate()
        self.base_stopped = False
        self.relay = HeadRelay(self.config.head_zmq_port)
        group = self.group = ReentrantCallbackGroup()
        latched = QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.awake = False
        self.head_sub = None
        self.wake_lock = threading.Lock()
        self.head_enable_pub = self.create_publisher(
            Bool, '/arm/head/enable', latched)
        self.move_done = threading.Event()
        self.move_done.set()
        self.prep_thread = None
        self.prep_gen = 0           # a PREPARE or SLEEP after it cancels it
        # preload_models: keep every model loaded (False after an UNLOAD
        # by hand, until a LOAD, PREPARE or goal).
        self.want_loaded = self.config.preload_models
        self.preload_note = ''
        self.data = None            # DataWorker, or None
        self.data_opening = False   # an open on its way (unloading first)
        self.data_halted = False    # halt sent for the stop now in force
        self.data_reply = {}        # the answer to the last data command
        self.datasets = (0.0, [])   # (when listed, [...])
        self.create_subscription(
            RobotState, '/robot/state', self._on_robot_state, 10,
            callback_group=group)
        self.create_subscription(
            Bool, '/safety/stop_active', self._on_stop, latched,
            callback_group=group)
        self.create_subscription(
            Bool, '/safety/estop_latched', self._on_estop, latched,
            callback_group=group)
        self.status_pub = self.create_publisher(
            ArmStationStatus, '/arm_station/status', 10)
        self.data_pub = self.create_publisher(
            String, '/arm_station/data/status', 10)
        self.create_subscription(
            String, '/arm_station/data/command', self._on_data, 10,
            callback_group=group)
        self.create_timer(0.5, self._publish_status, callback_group=group)
        self.create_timer(1.0, self._idle_check, callback_group=group)
        self.create_timer(0.1, self._watch, callback_group=group)
        self.create_timer(0.5, self._keep_head_open, callback_group=group)
        self.create_service(Trigger, '/arm_station/check', self._on_check,
                            callback_group=group)
        self.create_service(Trigger, '/arm_station/release',
                            self._on_release, callback_group=group)
        self.create_service(Trigger, '/arm_station/teach_stow',
                            self._on_teach_stow, callback_group=group)
        self.create_service(Trigger, '/arm_station/go_stow',
                            self._on_go_stow, callback_group=group)
        self.create_service(ArmCommand, '/arm_station/command',
                            self._on_command, callback_group=group)
        self.server = ActionServer(
            self, ArmTask, '/manipulation/execute',
            execute_callback=self._execute,
            goal_callback=lambda _goal: GoalResponse.ACCEPT,
            cancel_callback=lambda _goal: CancelResponse.ACCEPT,
            callback_group=group)

        ready = settings.ready_models(self.config)
        self.get_logger().info(
            f'Arm station ready ({path}); models: '
            + (', '.join(
                f'{name} ({kind}'
                + ''.join(f', {op}' for op in settings.operations_of(
                    self.config, name)) + ')'
                for name, kind in ready.items()) or 'none')
            + f'; stow pose {"set" if self._stow() else "NOT set"}'
            + ('; asleep until a task needs the arms'
               if self.config.sleep_when_idle else '')
            + (('; preloading: the model loaded on the Arm page (tasks follow it)'
                if self.config.follow_loaded_model else
                '; preloading: ' + ', '.join(settings.preload_order(
                    self.config, settings.preload_first(self.config))))
               if self.config.preload_models else ''))
        if self.config.sleep_when_idle:
            self.head_enable_pub.publish(Bool(data=False))
        else:
            self._wake()
        # Once, so that whether the arms are stowed is known while asleep.
        threading.Thread(target=self._check, daemon=True).start()
        if self.config.preload_models:
            threading.Thread(target=self._keep_loaded, daemon=True).start()

    # ---- asleep and awake ------------------------------------------------

    def _wake(self, wait_head_s=0.0):
        """Take head pictures again; wait up to wait_head_s for them."""
        with self.wake_lock:
            if not self.awake:
                self.awake = True
                self.head_sub = self.create_subscription(
                    CompressedImage, '/arm/head/image/compressed',
                    lambda message: self.relay.publish(message.data),
                    qos_profile_sensor_data, callback_group=self.group)
                self.head_enable_pub.publish(Bool(data=True))
                self.get_logger().info('Awake: head pictures on')
        deadline = time.monotonic() + wait_head_s
        while time.monotonic() < deadline:
            age = self.relay.received.age()
            if age is not None and age <= self.config.head_timeout_s:
                return
            time.sleep(0.1)

    def _sleep(self):
        """Go to sleep if nothing needs the arms (sleep_when_idle)."""
        if not self.config.sleep_when_idle:
            return
        if (self.is_stowed is None and self._loaded() is None
                and not self._moving()):
            # Asleep nothing reads them: know where they are first, or
            # the base would not drive.
            self._check()
        prep = self.prep_thread
        with self.wake_lock:
            loaded = self._loaded()
            if (not self.awake or self.goal_active or self.holding
                    or self._data_busy()
                    or (loaded is not None and not (
                        self.config.preload_models
                        and loaded.state == 'READY'))
                    or (prep is not None and prep.is_alive()
                        and prep is not threading.current_thread())):
                return
            self.awake = False
            self.destroy_subscription(self.head_sub)
            self.head_sub = None
            self.head_enable_pub.publish(Bool(data=False))
            self.get_logger().info('Asleep: head pictures off')

    def _prepare(self, model, gen):
        """PREPARE: wake, stow if needed, load. Runs in its own thread."""
        canceled = lambda: gen != self.prep_gen     # noqa: E731
        problem = ''
        try:
            self._wake()
            if self.is_stowed is not True:
                problem = self._bring_to_stow(canceled)
            if not problem and not canceled():
                problem = self._load(model, canceled)
                if not problem:
                    problem = self._wait_loaded(self.config.startup_s)
        finally:
            if canceled():
                self.get_logger().info(f'Preparing {model}: canceled')
            elif problem:
                self.get_logger().error(
                    f'Preparing {model} failed: {problem} (the goal '
                    'tries again on arrival)')
            else:
                self.get_logger().info(
                    f'Prepared: {model} loaded, arms stowed')
            if self._loaded() is None:
                self._sleep()

    def _keep_loaded(self):
        """preload_models: load every model whenever they are not loaded."""
        stowed_at_start = not (self.config.preload_stow_at_start
                               and self.config.auto_stow)
        while rclpy.ok():
            time.sleep(PRELOAD_EVERY_S)
            if (not self.want_loaded or self._loaded() is not None
                    or self.goal_active or self.holding or self._moving()
                    or self.estop_latched or self._data_busy()):
                continue
            prep = self.prep_thread
            if prep is not None and prep.is_alive():
                continue
            # Read again while not stowed too: the arms may have been put
            # in the stow pose by hand. Reading moves nothing.
            if self.is_stowed is not True and (
                    self.reading_at is None or time.monotonic()
                    - self.reading_at >= max(self.config.idle_check_s, 10.0)):
                self._check()
            if self.is_stowed is False and not stowed_at_start:
                # preload_stow_at_start: once, at start, move them.
                stowed_at_start = True
                self.get_logger().info(
                    'Preloading at start: moving the arms to the stow pose')
                self._wake()
                problem = self._bring_to_stow()
                if problem:
                    self._preload_note(f'stow at start failed: {problem}')
                    self._sleep()
                    continue
            if self.is_stowed is not True:
                # Not moved by itself: PREPARE, Go to stow or a task does.
                self._preload_note(
                    'waiting for the arms in the stow pose to preload'
                    if self.is_stowed is False else
                    'waiting to read the arms to preload')
                continue
            first = self._preload_model()
            if not first:
                self._preload_note(
                    'no model chosen: load one on the Arm page'
                    if self.config.follow_loaded_model
                    else 'no supported model to preload')
                continue
            problem = self._load(first)
            if problem:
                self._preload_note(f'preloading waits: {problem}')
                self._sleep()
                continue
            problem = self._wait_loaded(self.config.startup_s)
            worker = self._loaded()
            if problem or worker is None:
                self._preload_note(f'preloading failed: {problem}')
            else:
                self._preload_note('')
                self.get_logger().info(
                    f'Preloaded: {", ".join(worker.models)} in '
                    f'{worker.load_s} s'
                    + ''.join(f'; {name} left out: {why}'
                              for name, why in worker.skipped.items()))
            self._sleep()

    def _preload_note(self, note):
        if note != self.preload_note:
            self.preload_note = note
            if note:
                self.get_logger().warn(note[0].upper() + note[1:])

    def _keep_head_open(self):
        """While a loaded policy does not run, repeat the last head picture."""
        worker = self._loaded()
        if self._data_busy():
            return      # recording: an old picture must not be recorded
        if worker is not None and worker.state not in ('RUNNING', 'LOADING'):
            age = self.relay.received.age()
            if age is None or age > 1.0:
                self.relay.repeat(1.0)

    def _go_to_sleep(self, gen):
        """SLEEP: end a preparation, unload, sleep. In its own thread."""
        prep = self.prep_thread
        # A move to the stow pose ends on the pose: not stopped halfway.
        self.move_done.wait(MOVE_WAIT_S)
        if gen != self.prep_gen:
            return      # a PREPARE came meanwhile
        if self._loaded() is not None and not self.config.preload_models:
            self._unload()
        if prep is not None:
            prep.join(self.config.startup_s + 60.0)
        if gen == self.prep_gen:
            self._sleep()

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
        if latched:
            self._watch()       # at once, not at the next tick
        if released and self.holding:
            # The arms still hold where they stopped: read where they are.
            with self.lock:
                self.holding = False
                self.detail = ('hard stop released; arms still hold where '
                               'they stopped')
            threading.Thread(target=self._check, daemon=True).start()

    def _stow(self):
        return settings.load_stow(self.config.stow_file)

    def _in_use(self):
        """The model in use: the loaded one, else the last one chosen."""
        worker = self._loaded()
        return worker.model if worker is not None else self.chosen

    def _goal_model(self, operation, target=''):
        """The model a task's step uses (follow_loaded_model)."""
        return settings.follow_model(
            self.config, settings.model_for_goal(self.config, operation, target),
            self._in_use())

    def _preload_model(self):
        """
        The model to preload: with follow_loaded_model the last one chosen
        on the Arm page ('' before one is: nothing is loaded by itself),
        else preload_first.
        """
        if not self.config.follow_loaded_model:
            return settings.preload_first(self.config)
        kind = settings.ready_models(self.config).get(self.chosen)
        return self.chosen if kind and settings._preloadable(self.config, kind) else ''

    def _goal_problem(self, model):
        """Why a task's step has no model, or '' (it has ``model``)."""
        if model:
            return ''
        if self.config.follow_loaded_model and not self._in_use():
            return 'NO_MODEL_LOADED'
        return 'NO_POLICY'

    def _loaded(self):
        """The worker if it holds a policy now, else None."""
        worker = self.worker
        return worker if worker is not None and worker.loaded() else None

    def _data_live(self):
        """Return the data worker if it holds the arms now, else None."""
        data = self.data
        return data if data is not None and data.live() else None

    def _data_busy(self):
        """Return whether recording data has the arms, or is about to."""
        return self.data_opening or self._data_live() is not None

    def _inputs(self):
        worker = self._loaded()
        return Inputs(
            busy=self.holding or self._moving() or self._data_busy() or (
                worker is not None and worker.state in BUSY_WORKER),
            estop_latched=self.estop_latched,
            stop_active=self.stop_active,
            main_age_s=self.main.age(),
            base_stopped=self.base_stopped,
            head_age_s=self.relay.received.age(),
            devices=settings.devices(self.config),
            ready=settings.ready_models(self.config),
            stow_set=self._stow() is not None,
        )

    # ---- reading the arms (no policy loaded) ---------------------------

    def _check(self):
        """Read both arms (no torque change); return the reading."""
        if self._loaded() or self._data_live():
            return self.reading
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
        if every <= 0 or not self.awake or self.goal_active or self.holding or self._loaded() \
                or self._moving() or self._data_busy():
            return
        if self.reading_at is None or (
                time.monotonic() - self.reading_at >= every):
            self.reading_at = time.monotonic()  # no second one meanwhile
            threading.Thread(target=self._check, daemon=True).start()

    def _moving(self):
        mover = self.mover
        return mover is not None and mover.poll() is None

    def _refuse_if_loaded(self, response):
        if self._data_busy():
            response.success = False
            response.message = ('recording data: the data worker owns the '
                                'arms (close it on the Data page)')
            return True
        if self._moving():
            response.success = False
            response.message = 'the arms are moving to the stow pose'
            return True
        if self._loaded() or self.goal_active:
            response.success = False
            response.message = ('a policy is loaded and owns the arms: '
                                'unload it first')
            return True
        return False

    def _on_check(self, _request, response):
        if self._refuse_if_loaded(response):
            return response
        reading = self._check()
        response.success = reading is not None
        response.message = f'stowed: {self.is_stowed}; {reading}'
        return response

    def _on_release(self, _request, response):
        if self._refuse_if_loaded(response):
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
        if self.holding or self._refuse_if_loaded(response):
            response.success = False
            response.message = response.message or 'busy'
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

    # ---- the policy: load, start, stop, unload --------------------------

    def _load(self, model, canceled=lambda: False):
        """Start loading a model (by its name); return an error or ''."""
        if self._data_busy():
            return 'DATA_MODE'
        with self.control:
            worker = self._loaded()
            if worker is not None and (
                    worker.model == model or (
                        (self.config.preload_models
                         or settings.same_checkpoint(self.config, worker.model, model))
                        and worker.has(model))):
                return '' if worker.state in ('READY', 'LOADING') else (
                    'ARM_BUSY')
            if worker is not None and self.config.preload_models and (
                    worker.state == 'LOADING'):
                return 'ARM_BUSY'   # its list is known once it has loaded
            if (worker is not None and self.config.preload_models
                    and model in worker.skipped):
                return 'NO_POLICY'
            if worker is not None and worker.state != 'READY':
                return 'ARM_BUSY'
            # LeRobot reads a head picture as it connects.
            self._wake(max(5.0, 3.0 * self.config.head_timeout_s))
            self._wait_move()
            problem = load_problem(self._inputs(), model,
                                   self.config.head_timeout_s)
            if problem:
                return problem
            if worker is not None:
                self._unload_locked()
            # Where the arms are now is where every run comes back to.
            reading = self._check()
            if (self.config.auto_stow and self.is_stowed is not True
                    and not check_problem(reading, True)):
                # They answer but are out of the stow pose: take them
                # there first instead of refusing (NOT_STOWED_AT_START).
                self.get_logger().warn(
                    f'Loading {model}: the arms are not in the stow pose, '
                    'moving them there first')
                problem = self._bring_to_stow(canceled)
                if problem:
                    return problem
                reading = self._check()
            problem = check_problem(reading, self.is_stowed)
            if problem:
                return problem
            if canceled():
                # The read takes long (a LeRobot process): a SLEEP may
                # have come meanwhile.
                return 'CANCELED'
            stamp = f'{datetime.now():%Y%m%d_%H%M%S}_{model}'
            policy = settings.model_table(self.config)[model]
            env = {'ACTION_TRACE_PATH': str(
                self.log_dir / f'{stamp}_action_trace.jsonl'),
                   'ARM_STATION_MODEL': model}
            env.update(settings.inference_env(self.config, model))
            names = settings.worker_models(self.config, model,
                                           self.config.preload_models)
            if len(names) > 1:
                env.update(settings.preload_env(self.config, model,
                                                self.config.preload_models))
            self.worker = PolicyWorker(
                settings.worker_command(self.config, model,
                                        policy.instruction),
                self.cwd, self.log_dir / f'{stamp}.log', model, env=env)
            self.detail = ''
            self.get_logger().info(
                f'Loading {", ".join(names)} ({policy.path}'
                + (f' and {len(names) - 1} more' if len(names) > 1 else '')
                + f'); log {self.log_dir / stamp}.log')
            return ''

    def _wait_loaded(self, timeout_s):
        """Wait for the load to end; return an error or ''."""
        worker = self.worker
        if worker is None:
            return 'NOT_LOADED'
        worker.wait_for(lambda w: w.state != 'LOADING', timeout_s)
        if worker.state == 'READY':
            return ''
        if worker.state == 'LOADING':
            self.get_logger().error('Loading took too long: stopped')
            self._unload()
            return 'LOAD_TIMEOUT'
        self.get_logger().error(
            f'Loading failed: {worker.error} | ' + ' | '.join(worker.tail()))
        return 'LOAD_FAILED'

    def _unload(self):
        with self.control:
            self._unload_locked()

    def _unload_locked(self):
        """Unload the worker (arms back, torque off), at worst kill it."""
        worker = self.worker
        if worker is None or not worker.alive():
            return
        self.get_logger().info(f'Unloading the {worker.model} model')
        # Still loading (the arms do not move, and they were stowed to
        # start it) or ready at the pose of the load: unloading, or killing
        # it, leaves them where they are.
        from_stow = worker.state == 'LOADING' or (
            worker.state == 'READY' and bool(worker.at_start_pose))
        worker.unload()
        limit = self.config.unload_s
        if not worker.wait_for(lambda w: not w.alive(), limit):
            self.get_logger().warn('The worker did not unload: SIGINT')
            worker.interrupt()
            if not worker.wait_for(lambda w: not w.alive(), 10.0):
                self.get_logger().error('The worker did not end: killed')
                worker.kill()
                worker.wait_for(lambda w: not w.alive(), 5.0)
        with self.lock:
            if from_stow and worker.state in ('UNLOADED', 'FAILED'):
                self.is_stowed = True
            else:
                self.is_stowed, self.reading_at = None, None  # read again

    def _unload_and_sleep(self):
        self._unload()
        self._sleep()

    def _start(self, instruction, seconds, model=''):
        """Start a run of a loaded policy; return an error or ''.

        ``model``: which of the worker's models (default: the last one).
        """
        worker = self._loaded()
        if worker is None:
            return 'NOT_LOADED'
        if worker.state != 'READY':
            return 'ARM_BUSY'
        model = model or worker.model
        if not worker.has(model):
            return 'OTHER_POLICY_LOADED'
        # Preloaded and idle, the station sleeps with the head pictures
        # off: ask for them and wait (a task's goal has done so already).
        self._wake(max(5.0, 3.0 * self.config.head_timeout_s))
        inputs = self._inputs()
        problem = run_problem(inputs, self.config)
        if problem:
            self._sleep()
            return problem
        policy = settings.model_table(self.config)[model]
        if seconds <= 0:
            seconds = float(policy.duration_s)
        self.run_reason = ''
        if settings.fixed_instruction(self.config, model):
            instruction = ''        # its sentence picks the task's expert
        worker.start(instruction or policy.instruction, seconds, model)
        if not worker.wait_for(lambda w: w.state != 'READY', 10.0):
            return 'START_FAILED'
        if worker.state != 'RUNNING':
            return 'START_FAILED'
        self.get_logger().info(
            f'{worker.model}: running for {seconds:.0f} s, '
            f'instruction {worker.instruction!r}')
        return ''

    def _stop(self, reason):
        """End the current run (the arms go back); return whether one ran."""
        worker = self._loaded()
        if worker is None or worker.state != 'RUNNING':
            return False
        if not self.run_reason:
            self.run_reason = reason
        worker.stop()
        self.get_logger().warn(f'{worker.model}: {reason}, arms going '
                               'back')
        return True

    # ---- moving to the stow pose (no policy loaded) ---------------------

    def _on_go_stow(self, _request, response):
        worker = self._loaded()
        if (self.config.auto_stow and worker is not None
                and worker.state == 'READY' and not self.goal_active
                and not self._moving() and self.is_stowed is not True):
            # A policy holds the arms out of the stow pose (a run that did
            # not come back): let it go first, then move them.
            threading.Thread(target=self._stow_after_run, args=('Go to stow',),
                             daemon=True).start()
            response.success = True
            response.message = 'unloading the policy, then moving to the stow pose'
            return response
        if (self.is_stowed is True and worker is not None
                and not self._moving()):
            response.success = True
            response.message = 'already in the stow pose'
            return response
        if self._refuse_if_loaded(response):
            return response
        problem = self._stow_problem() or self._start_stow()
        response.success = not problem
        response.message = problem or 'moving to the stow pose'
        return response

    def _wait_move(self):
        """If a move to the stow pose is on its way, wait for its end."""
        if self._moving():
            self.move_done.wait(MOVE_WAIT_S)

    def _bring_to_stow(self, canceled=lambda: False):
        """
        Move the arms to the stow pose unless there; return an error or ''.

        Waits for the move. For whoever needs the arms now (PREPARE, a
        load, the end of a task's goal): a task's goal may be active, a
        policy may not be loaded.
        """
        self._wait_move()   # one on its way (Go to stow, a PREPARE)
        if self.is_stowed is True:
            return ''
        problem = (self._stow_problem(for_goal=True)
                   or self._start_stow())
        if problem:
            return problem
        self.move_done.wait(MOVE_WAIT_S)
        if canceled():
            return 'CANCELED'
        return '' if self.is_stowed is True else 'NOT_STOWED_AFTER_MOVE'

    def _stow_problem(self, for_goal=False):
        """
        Return why the arms cannot go to the stow pose now, or ''.

        ``for_goal``: asked by the station itself on the way to a goal or
        a load, so an active goal does not refuse it.
        """
        if self.estop_latched:
            return 'ESTOP_LATCHED'
        if self.stop_active:
            return 'SAFETY_STOP'
        if self.holding or self._moving():
            return 'ARM_BUSY'
        if self._data_busy():
            return 'DATA_MODE'
        if self._loaded() is not None or (
                self.goal_active and not for_goal):
            return 'POLICY_LOADED'
        if self._stow() is None:
            return 'NO_STOW_POSE'
        found = settings.devices(self.config)
        if not (found['left_arm'] and found['right_arm']):
            return 'ARM_NOT_CONNECTED'
        return ''

    def _start_stow(self):
        """Start the move to the stow pose; return an error or ''."""
        command = settings.tool_command(self.config, 'stow') + [
            '--stow-file', str(Path(self.config.stow_file).expanduser()),
            '--speed', str(self.config.stow_speed_deg_s),
            '--min-s', str(self.config.stow_min_s)]
        # No read of the arms meanwhile; one in progress ends in seconds.
        if not self.serial.acquire(timeout=15.0):
            return 'the arms are being read: try again'
        with self.lock:
            if self._moving():
                self.serial.release()
                return 'already moving'
            try:
                self.move_done.clear()
                self.mover = subprocess.Popen(
                    command, cwd=self.cwd, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True,
                    start_new_session=True)
            except OSError as error:
                self.move_done.set()
                self.serial.release()
                return f'cannot start the move: {error}'
            self.detail = 'moving to the stow pose'
        threading.Thread(target=self._finish_move, args=(self.mover,),
                         daemon=True).start()
        self.get_logger().warn('Moving both arms to the stow pose')
        return ''

    def _finish_move(self, mover):
        try:
            self._finish_move_result(mover)
        finally:
            self.move_done.set()

    def _finish_move_result(self, mover):
        try:
            output, _ = mover.communicate()
        finally:
            self.serial.release()
        lines = [line for line in output.splitlines() if line.startswith('{')]
        try:
            result = json.loads(lines[-1]) if lines else None
        except ValueError:
            result = None
        if result is None:
            note = 'the move failed: ' + ' | '.join(
                output.strip().splitlines()[-3:])
        elif result.get('stopped'):
            note = 'move stopped: the arms hold where they are'
        else:
            errors = [f"{side}: {result[side]['error']}"
                      for side in settings.SIDES
                      if result.get(side, {}).get('error')]
            note = ('move failed: ' + '; '.join(errors)) if errors else ''
        with self.lock:
            if not self.holding:
                self.detail = note
            if result is not None and all(
                    (result.get(side) or {}).get('joints')
                    for side in settings.SIDES):
                self.reading = {side: result[side] for side in settings.SIDES}
                self.reading_at = time.monotonic()
                self.is_stowed = settings.stowed(
                    self.reading, self._stow(),
                    self.config.stow_tolerance_deg)
        log = self.get_logger().info if not note else self.get_logger().warn
        log(f'Move to the stow pose: {note or "done"} '
            f'(stowed: {self.is_stowed})')

    def _stop_move(self, hard):
        mover = self.mover
        if mover is None or mover.poll() is not None:
            return False
        try:
            os.killpg(mover.pid, signal.SIGKILL if hard else signal.SIGINT)
        except (ProcessLookupError, PermissionError):
            pass
        return True

    def _watch(self):
        """Every 0.1 s: stop a run for the reasons of supervisor.stop_reason."""
        data = self._data_live()
        if data is not None:
            self._watch_data(data)
            return
        if self._moving():
            if self.estop_latched and self._stop_move(hard=True):
                with self.lock:
                    self.holding, self.is_stowed = True, False
                    self.detail = 'hard stop: arms hold where they stopped'
                self.get_logger().error('Hard stop during the move: arms hold')
            elif self.stop_active:
                self._stop_move(hard=False)
            return
        worker = self._loaded()
        if worker is None:
            return
        if self.estop_latched and worker.state in (
                'RUNNING', 'RETURNING', 'LOADING'):
            self.run_reason = 'ESTOP_HOLD'
            worker.kill()
            with self.lock:
                self.holding, self.is_stowed = True, False
                self.detail = ('hard stop: arms hold where they stopped; '
                               'the policy was unloaded')
            self.get_logger().error('Hard stop: policy killed, arms hold')
            return
        if worker.state != 'RUNNING' or self.run_reason:
            return
        elapsed = worker.elapsed_s() or 0.0
        overrun = worker.duration_s > 0 and (
            elapsed > worker.duration_s + OVERRUN_S)
        found = stop_reason(self._inputs(), self.config, False, overrun)
        if found:
            self._stop(found)

    def _on_command(self, request, response):
        command = request.command.strip().upper()
        operation = request.operation.strip()
        # A model's name, or an operation for its model.
        model = settings.model_of(self.config, operation)
        error, message = '', ''
        if command == 'STOP':
            if self._stop_move(hard=False):
                message = 'move stopped: the arms hold where they are'
            else:
                message = ('stopping: the arms go back'
                           if self._stop('STOPPED') else 'nothing was running')
        elif command == 'DURATIONS':
            message = self._durations_json()
        elif command == 'SET_DURATION':
            # Not refused during a task: the next run uses it.
            error = self._set_duration(model, float(request.duration_s))
            message = '' if error else self._durations_json()
        elif self.goal_active:
            error = 'ARM_BUSY'
            message = "a task's arm operation is running"
        elif command == 'PREPARE':
            # instruction: where the base drives to (target_models).
            model = self._goal_model(operation, request.instruction.strip())
            if operation not in settings.OPERATIONS:
                error = 'UNKNOWN_OPERATION'
            elif model not in settings.ready_models(self.config):
                error = self._goal_problem(model) or 'NO_POLICY'
            else:
                self.want_loaded = self.config.preload_models
                self.prep_gen += 1
                self.prep_thread = threading.Thread(
                    target=self._prepare, args=(model, self.prep_gen),
                    daemon=True)
                self.prep_thread.start()
                message = f'preparing {operation} ({model}): stow, load'
        elif command == 'SLEEP':
            self.prep_gen += 1
            threading.Thread(target=self._go_to_sleep, args=(self.prep_gen,),
                             daemon=True).start()
            message = 'going to sleep'
        elif command == 'LOAD':
            if operation in settings.OPERATIONS and not model:
                error = 'NO_POLICY'
            elif not model:
                error = 'UNKNOWN_MODEL'
            else:
                self.want_loaded = self.config.preload_models
                error = self._load(model)
                message = '' if error else f'loading {model}'
                if not error and operation in self.config.models:
                    self.chosen = model     # picked by name: tasks follow it
        elif command == 'START':
            worker = self._loaded()
            if operation and not model:
                error = 'UNKNOWN_MODEL'
            elif operation and worker is not None and not worker.has(model):
                error = 'OTHER_POLICY_LOADED'
            else:
                error = self._start(request.instruction.strip(),
                                    float(request.duration_s), model)
                message = '' if error else 'running'
                if not error and operation in self.config.models:
                    self.chosen = model
        elif command == 'UNLOAD':
            self.want_loaded = False    # until a LOAD, PREPARE or goal
            self.chosen = ''            # and no task runs until a LOAD
            if self._loaded() is None:
                message = 'nothing was loaded'
            else:
                threading.Thread(target=self._unload_and_sleep,
                                 daemon=True).start()
                message = 'unloading: the arms go back, then torque off'
        else:
            error = 'UNKNOWN_COMMAND'
        response.success = not error
        response.error = error
        response.message = message or error
        self.get_logger().info(f'Command {command} {operation}: '
                               f'{error or message}')
        return response

    # ---- run durations (the console's Arm page) -------------------------

    def _load_durations(self):
        """Apply the durations saved by SET_DURATION, if any."""
        try:
            saved = json.loads(self.durations_file.read_text())
        except FileNotFoundError:
            return
        except (OSError, ValueError) as problem:
            self.get_logger().warning(
                f'Run durations in {self.durations_file} ignored: {problem}')
            return
        table = settings.model_table(self.config)
        applied = []
        for name, seconds in (saved.items() if isinstance(saved, dict)
                              else ()):
            try:
                seconds = float(seconds)
            except (TypeError, ValueError):
                continue
            low, high = DURATION_RANGE_S
            if name in table and low <= seconds <= high:
                table[name].duration_s = seconds
                applied.append(f'{name} {seconds:g} s')
        if applied:
            self.get_logger().info(
                f'Run durations from {self.durations_file}: '
                + ', '.join(applied))

    def _durations_json(self):
        """
        Every model's run duration, as JSON: durations {name: s},
        with targets (place -> model) and operations (arm
        operation -> model), so the console can list them by task.
        """
        return json.dumps({
            'durations': {
                name: float(policy.duration_s) for name, policy
                in settings.model_table(self.config).items()},
            # The models the tasks' steps use now (follow_loaded_model).
            'targets': {target: settings.follow_model(self.config, name, self._in_use())
                        for target, name in (self.config.target_models or {}).items()},
            'operations': {op: settings.follow_model(self.config, name, self._in_use())
                           for op, name in (self.config.operation_models or {}).items()},
            # follow_loaded_model only: the model the tasks follow ('' none).
            **({'following': self._in_use()}
               if self.config.follow_loaded_model else {}),
        })

    def _set_duration(self, model, seconds):
        """Set and save one model's run duration; return an error or ''."""
        table = settings.model_table(self.config)
        if model not in table:
            return 'UNKNOWN_MODEL'
        low, high = DURATION_RANGE_S
        if not low <= seconds <= high:
            return 'BAD_DURATION'
        table[model].duration_s = seconds
        try:
            saved = json.loads(self.durations_file.read_text())
            if not isinstance(saved, dict):
                saved = {}
        except (OSError, ValueError):
            saved = {}
        saved[model] = seconds
        try:
            self.durations_file.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.durations_file.with_suffix('.tmp')
            temporary.write_text(json.dumps(saved, indent=2) + '\n')
            temporary.replace(self.durations_file)
        except OSError as problem:
            self.get_logger().warning(
                f'{model}: {seconds:g} s set but not saved: {problem}')
        self.get_logger().info(f'{model}: runs for {seconds:g} s')
        return ''

    # ---- recording data (the console's Data page) ----------------------

    def _on_data(self, message):
        """
        One command for recording data, JSON in a ``std_msgs/String``.

        ``{"cmd": "open", "mode": "record" | "dagger", "name": "owner/name",
        "task": "...", "model": "box", "id": "..."}`` unloads the policy
        and starts the data worker; ``close`` ends it (dataset finished,
        arms back, torque off); ``start``, ``pause``, ``resume``,
        ``correct``, ``save``, ``discard`` and ``stop`` go to it (see
        commands/data_worker.py). The answer is ``reply`` in the next
        ``/arm_station/data/status``, with the command's ``id``.
        """
        try:
            command = json.loads(message.data)
            name = str(command['cmd'])
        except (ValueError, KeyError, TypeError):
            return
        error, text = '', ''
        if name == 'open':
            error = self._open_data_problem(command)
            if not error:
                self.data_opening = True
                threading.Thread(target=self._open_data, args=(command,),
                                 daemon=True).start()
                text = 'opening: unloading the policy, then the data worker'
        elif name == 'close':
            if self._data_live() is None:
                text = 'nothing was open'
            else:
                threading.Thread(target=self._close_data, daemon=True).start()
                text = 'closing: dataset finished, arms back, torque off'
        elif name in DATA_COMMANDS:
            data = self._data_live()
            if data is None or data.state != 'OPEN':
                error = 'DATA_NOT_OPEN'
            elif not data.send(cmd=name):
                error = 'DATA_WORKER_GONE'
        else:
            error = 'UNKNOWN_COMMAND'
        self.data_reply = {'id': str(command.get('id', '')), 'cmd': name,
                           'ok': not error, 'error': error,
                           'message': text or error}
        if name not in DATA_COMMANDS or error:
            self.get_logger().info(f'Data {name}: {error or text}')
        self._publish_data()

    def _open_data_problem(self, command):
        """Return why recording cannot open now, or ''."""
        mode = str(command.get('mode', ''))
        if self._data_busy():
            return 'DATA_OPEN'
        if mode not in settings.DATA_MODES:
            return 'UNKNOWN_MODE'
        try:
            settings.dataset_name(mode, command.get('name'))
        except ValueError:
            return 'BAD_DATASET_NAME'
        if not str(command.get('task', '')).strip():
            return 'NO_TASK'
        if mode == 'dagger':
            kind = settings.ready_models(self.config).get(
                str(command.get('model', '')))
            if not kind:
                return 'NO_POLICY'
            if not self._dagger_kind(kind):
                # The data worker runs a model as the policy worker does:
                # ACT, or SmolVLA on TensorRT (guided RTC).
                return ('DAGGER_NEEDS_TENSORRT' if kind == 'smolvla'
                        else 'DAGGER_ACT_ONLY')
        if self.estop_latched:
            return 'ESTOP_LATCHED'
        if self.stop_active:
            return 'SAFETY_STOP'
        worker = self._loaded()
        if (self.goal_active or self.holding or self._moving()
                or (worker is not None and worker.state in BUSY_WORKER)):
            return 'ARM_BUSY'
        found = settings.devices(self.config)
        if not (found['left_arm'] and found['right_arm']):
            return 'ARM_NOT_CONNECTED'
        if not (found['left_wrist'] and found['right_wrist']):
            return 'WRIST_CAMERA_MISSING'
        return ''

    def _dagger_kind(self, kind):
        """Return whether a ready model of ``kind`` can act in DAgger."""
        return kind == 'act' or (kind == 'smolvla'
                                 and self.config.smolvla_backend == 'tensorrt')

    def _open_data(self, command):
        """Unload the policy, wake, start the data worker (own thread)."""
        mode = str(command['mode'])
        name = settings.dataset_name(mode, command['name'])
        task = str(command['task']).strip()
        model = str(command.get('model', '')) if mode == 'dagger' else ''
        problem = ''
        try:
            self.want_loaded = False    # no preloading while recording
            with self.control:
                if self._loaded() is not None:
                    self._unload_locked()
            self._wake(max(5.0, 3.0 * self.config.head_timeout_s))
            age = self.relay.received.age()
            if age is None or age > self.config.head_timeout_s:
                problem = 'NO_HEAD_IMAGES'
            else:
                stamp = f'{datetime.now():%Y%m%d_%H%M%S}_data_{mode}'
                env = {}
                if mode == 'dagger':
                    env['ACTION_TRACE_PATH'] = str(
                        self.log_dir / f'{stamp}_action_trace.jsonl')
                    # SmolVLA: the TensorRT backend, as the policy worker.
                    env.update(settings.inference_env(self.config, model))
                self.data = DataWorker(
                    settings.data_command(self.config, mode, name, task,
                                          model),
                    self.cwd, self.log_dir / f'{stamp}.log', mode, name, task,
                    model, env=env)
                self.data_halted = False
                self.get_logger().info(
                    f'Recording data ({mode}) into {name}'
                    + (f' with {model}' if model else '')
                    + f'; log {self.log_dir / stamp}.log')
        except (OSError, ValueError) as error:
            problem = f'OPEN_FAILED: {error}'
        finally:
            self.data_opening = False
        if problem:
            self.data_reply = {'id': str(command.get('id', '')),
                               'cmd': 'open', 'ok': False, 'error': problem,
                               'message': problem}
            self.get_logger().error(f'Recording data: {problem}')
            self._after_data()

    def _close_data(self):
        """Close the data worker, at worst kill it; then as before."""
        data = self.data
        if data is None:
            return
        data.close()
        # Saving an episode, finishing the videos, the arms going back.
        if not data.wait_for(lambda d: not d.alive(), 60.0):
            self.get_logger().warn('The data worker did not close: SIGINT')
            data.interrupt()
            if not data.wait_for(lambda d: not d.alive(), 15.0):
                self.get_logger().error('The data worker did not end: killed')
                data.kill()
                data.wait_for(lambda d: not d.alive(), 5.0)
        self.get_logger().info(f'Recording data closed ({data.state})')
        self._after_data()

    def _after_data(self):
        """Free the arms again: read them, preload as before, sleep."""
        with self.lock:
            self.is_stowed, self.reading_at = None, None    # read again
        self.want_loaded = self.config.preload_models
        threading.Thread(target=self._check_and_sleep, daemon=True).start()

    def _check_and_sleep(self):
        self._check()
        self._sleep()

    def _watch_data(self, data):
        """Every 0.1 s while recording: the stops, and the head pictures."""
        if self.estop_latched:
            data.kill()
            with self.lock:
                self.holding, self.is_stowed = True, False
                self.detail = ('hard stop: arms hold where they stopped; '
                               'recording ended')
            self.get_logger().error('Hard stop: data worker killed, arms hold')
            return
        age = self.relay.received.age()
        head_lost = (data.state == 'OPEN' and data.status.get('phase') in (
            'RECORDING', 'CORRECTING', 'AUTONOMOUS')
            and (age is None or age > self.config.head_timeout_s))
        if self.stop_active or head_lost:
            if not self.data_halted and data.state == 'OPEN':
                self.data_halted = True
                data.send(cmd='halt')
                self.get_logger().warn(
                    'Recording halted: ' + ('stop in force' if self.stop_active
                                            else 'no head pictures'))
        else:
            self.data_halted = False

    def _list_datasets(self):
        """Return the datasets under data_dir (every few seconds)."""
        at, found = self.datasets
        if time.monotonic() - at < DATASETS_EVERY_S:
            return found
        found = []
        root = Path(self.config.data_dir)
        for info in sorted(root.glob('*/*/meta/info.json')):
            try:
                meta = json.loads(info.read_text(encoding='utf-8'))
            except (OSError, ValueError):
                continue
            folder = info.parent.parent
            found.append({
                'name': f'{folder.parent.name}/{folder.name}',
                'episodes': int(meta.get('total_episodes') or 0),
                'frames': int(meta.get('total_frames') or 0),
                'fps': meta.get('fps'),
                'intervention': 'intervention' in (meta.get('features') or {}),
            })
        self.datasets = (time.monotonic(), found)
        return found

    def _publish_data(self):
        data = self.data
        table = settings.model_table(self.config)
        ready = settings.ready_models(self.config)
        status = {
            'state': ('OPENING' if self.data_opening else
                      data.state if data is not None else 'CLOSED'),
            'session': data.summary() if data is not None else None,
            'reply': self.data_reply,
            'halted': self.data_halted,
            'data_dir': self.config.data_dir,
            'datasets': self._list_datasets(),
            'leader': {'host': self.config.leader_host,
                       'port': self.config.leader_state_port},
            'models': {name: {'type': ready.get(name, ''),
                              'instruction': policy.instruction,
                              'dagger': self._dagger_kind(ready.get(name, ''))}
                       for name, policy in table.items()},
            'episode_s': self.config.data_episode_s,
            'gripper_torque': self.config.data_gripper_torque,
        }
        self.data_pub.publish(String(data=json.dumps(status, default=str)))

    # ---- a task's operation ----------------------------------------------

    def _execute(self, handle):
        goal = handle.request
        operation = goal.operation
        handle.publish_feedback(ArmTask.Feedback(stage='CHECKING'))
        with self.lock:
            if self.goal_active:
                busy = True
            else:
                busy, self.goal_active = False, True
        if busy:
            return self._finish(handle, operation, 'ARM_BUSY')
        try:
            return self._run_goal(handle, goal)
        finally:
            with self.lock:
                self.goal_active = False

    def _run_goal(self, handle, goal):
        operation = goal.operation
        if operation not in settings.OPERATIONS:
            return self._finish(handle, operation, 'UNKNOWN_OPERATION')
        model = self._goal_model(operation, goal.target_id)
        started = time.monotonic()
        self.want_loaded = self.config.preload_models
        prep = self.prep_thread
        if prep is not None and prep.is_alive():
            # Stowing and loading since the base set off: let it finish.
            self.get_logger().info(f'{operation}: waiting for the preparation')
            prep.join(self.config.startup_s + MOVE_WAIT_S)
        loading = self.worker
        if loading is not None and loading.state == 'LOADING':
            # A load (the preload, started once the arms were stowed) is on
            # its way: wait for it instead of refusing with ARM_BUSY.
            self.get_logger().info(f'{operation}: waiting for the load')
            loading.wait_for(lambda w: w.state != 'LOADING',
                             self.config.startup_s)
        self._wake(max(5.0, 3.0 * self.config.head_timeout_s))
        self._wait_move()   # a Go to stow on its way would say ARM_BUSY
        # A run needs the base still and the main Jetson talking: say so
        # before spending the load.
        inputs = self._inputs()
        problem = run_problem(inputs, self.config)
        if not problem and self._loaded() is None:
            problem = load_problem(inputs, model,
                                   self.config.head_timeout_s)
        problem = problem or self._goal_problem(model) or self._load(model)
        if not problem:
            problem = self._wait_loaded(self.config.startup_s)
        if problem:
            return self._finish(handle, operation, problem)
        if handle.is_cancel_requested:
            return self._finish(handle, operation, 'CANCELED')
        # The policy's duration_s, shortened so that the time spent loading
        # and the return still fit in the goal's timeout. settings.duration
        # takes startup_s off as a load's worst case: give it back, as the
        # load is over and what it took is in `spent`.
        spent = time.monotonic() - started
        seconds = settings.duration(
            self.config, model,
            goal.timeout_s - spent + self.config.startup_s
            if goal.timeout_s > 0 else 0.0)
        if seconds <= 0:
            return self._finish(handle, operation, 'TIMEOUT')
        # A model chosen by the target (target_models) runs with its own
        # instruction: the Task Manager's is the operation's.
        instruction = (goal.instruction
                       if model == settings.model_of(self.config, operation)
                       else '')
        problem = self._start(instruction, seconds, model)
        if problem:
            return self._finish(handle, operation, problem)
        handle.publish_feedback(ArmTask.Feedback(stage='ACTING'))
        worker = self.worker
        deadline = (started + goal.timeout_s - 2.0) if goal.timeout_s > 0 \
            else None
        stowing = False
        while worker.state in ('RUNNING', 'RETURNING'):
            if handle.is_cancel_requested:
                self._stop('CANCELED')
            if deadline is not None and time.monotonic() > deadline:
                self._stop('TIMEOUT')
            if worker.state == 'RETURNING' and not stowing:
                stowing = True
                handle.publish_feedback(ArmTask.Feedback(stage='STOWING'))
            worker.wait_for(
                lambda w: w.state not in ('RUNNING', 'RETURNING'), 0.1)
        reason = self.run_reason
        if worker.state == 'READY':
            with self.lock:
                self.is_stowed = bool(worker.at_start_pose)
            if not (self.config.keep_loaded or self.config.preload_models):
                self._unload()
            if self.is_stowed is not True and self.config.auto_stow:
                self._stow_after_run(operation)
            return self._finish(handle, operation, reason)
        if reason == 'ESTOP_HOLD':
            return self._finish(handle, operation, reason)
        self.get_logger().error(
            f'{operation}: the policy failed: {worker.error} | '
            + ' | '.join(worker.tail()))
        return self._finish(handle, operation, reason or 'POLICY_FAILED')

    def _stow_after_run(self, operation):
        """
        Unload the policy and move the arms to the stow pose after a run.

        For a run that ended away from it: the worker owns the servo
        boards, so it goes first; then the base may move again.
        preload_models loads the models again later.
        """
        self.get_logger().warn(
            f'{operation}: the arms did not come back to the stow pose: '
            'unloading and moving them there')
        self._unload()
        if self.is_stowed is not True:
            self._check()
        problem = self._bring_to_stow()
        if problem:
            self.get_logger().error(
                f'{operation}: moving the arms to the stow pose after the '
                f'run failed: {problem}')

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
        # What a task can run now: with follow_loaded_model only what the
        # model in use can do (nothing before one is loaded).
        ready = (settings.goal_operations(self.config, self._in_use())
                 if self.config.follow_loaded_model
                 else settings.ready_operations(self.config))
        models = settings.ready_models(self.config)
        inputs = self._inputs()
        worker = self.worker
        loaded = self._loaded()
        # One reading of the worker's state for the whole message: its
        # reader thread changes it at any time.
        state = worker.state if worker is not None else 'UNLOADED'
        message = ArmStationStatus()
        message.header.stamp = self.get_clock().now().to_msg()
        with self.lock:
            reading, reading_at = self.reading, self.reading_at
            stowed = self.is_stowed
            message.finished_count = self.finished
            (message.last_operation, message.last_success,
             message.last_error) = self.last
            detail = self.detail
        if self.holding:
            message.state = 'HOLDING'
        elif self._data_busy():
            message.state = 'DATA'
            detail = detail or ('recording data: ' + (
                self.data.mode if self._data_live() else 'opening'))
        elif self._moving():
            message.state = 'MOVING'
        elif state in STATION_STATE:
            message.state = STATION_STATE[state]
        elif not self.awake:
            message.state = 'ASLEEP'
        else:
            message.state = 'IDLE'
        if state == 'FAILED' and not detail:
            detail = worker.error
        if not detail and loaded is None and self.preload_note:
            detail = self.preload_note
        elif loaded is not None and state == 'RUNNING' and self.run_reason:
            detail = f'stopping: {self.run_reason}'
        if not detail and loaded is not None:
            detail = loaded.done_note()     # ACT Multi's done check
        message.detail = detail
        loaded_operation = (next(iter(settings.operations_of(
            self.config, loaded.model)), '') if loaded else '')
        message.operation = loaded_operation
        message.left_arm_connected = found['left_arm']
        message.right_arm_connected = found['right_arm']
        message.left_wrist_camera_connected = found['left_wrist']
        message.right_wrist_camera_connected = found['right_wrist']
        if loaded is not None and state != 'LOADING':
            # The worker holds both arms: they answered when it connected.
            message.left_arm_responding = message.right_arm_responding = True
            message.check_age_s = 0.0
            # Unloading from the pose of the load only lets go of them.
            stowed = (state in ('READY', 'UNLOADING')
                      and bool(loaded.at_start_pose))
        elif reading is not None:
            message.left_arm_responding = bool(
                (reading.get('left') or {}).get('responding'))
            message.right_arm_responding = bool(
                (reading.get('right') or {}).get('responding'))
            message.check_age_s = (-1.0 if reading_at is None
                                   else time.monotonic() - reading_at)
        else:
            message.check_age_s = -1.0
        age = self.relay.received.age()
        message.head_image_hz = self.relay.received.hz()
        message.head_image_age_s = -1.0 if age is None else age
        message.operations_ready = list(ready)
        message.policy_types = list(ready.values())
        message.models = list(settings.model_table(self.config))
        message.model_types = [models.get(name, '') for name in message.models]
        message.model_operations = list(self.config.operation_models)
        message.operation_models = list(self.config.operation_models.values())
        message.stow_pose_set = self._stow() is not None
        message.arms_stowed_valid = stowed is not None
        message.arms_stowed = bool(stowed)
        message.estop_latched = self.estop_latched
        main_age = self.main.age()
        message.main_link_ok = (main_age is not None
                                and main_age <= self.config.main_timeout_s)

        message.model_state = state
        message.load_s = -1.0
        message.run_elapsed_s = -1.0
        if worker is not None:
            stats = worker.stats if loaded else {}
            message.loaded_model = worker.model if loaded else ''
            if loaded and state != 'LOADING':
                message.loaded_models = list(worker.models)
                message.skipped_models = list(worker.skipped)
                message.skipped_reasons = [
                    str(why)[:200] for why in worker.skipped.values()]
            message.loaded_operation = loaded_operation
            message.loaded_policy_type = worker.policy_type if loaded else ''
            if worker.load_s is not None:
                message.load_s = float(worker.load_s)
            message.gpu_mem_mb = float(stats.get('gpu_mb') or 0.0)
            message.worker_rss_mb = float(stats.get('rss_mb') or 0.0)
            message.worker_cpu_percent = float(stats.get('cpu_percent') or 0)
            message.inference_ms = float(stats.get('inference_ms') or 0.0)
            message.inference_hz = float(stats.get('inference_hz') or 0.0)
            message.control_hz = float(stats.get('control_hz') or 0.0)
            elapsed = worker.elapsed_s()
            message.run_elapsed_s = -1.0 if elapsed is None else elapsed
            message.run_duration_s = float(worker.duration_s)
            message.instruction = worker.instruction
        # Asleep there are no head pictures; a load wakes it for them.
        message.load_blocker = load_problem(
            inputs if self.awake else replace(inputs, head_age_s=0.0),
            head_timeout_s=self.config.head_timeout_s)
        if loaded is None or state != 'READY':
            message.start_blocker = ('NOT_LOADED' if loaded is None
                                     else 'ARM_BUSY')
        else:
            # The same: a start wakes it for the head pictures.
            message.start_blocker = run_problem(
                inputs if self.awake else replace(inputs, head_age_s=0.0),
                self.config)
        self.status_pub.publish(message)
        self._publish_data()

    def shutdown(self):
        """Unload the policy (arms back, torque off) before exiting."""
        self._stop_move(hard=False)
        if self._data_live() is not None:
            self._close_data()
        if self._loaded() is not None:
            self._unload()
        if rclpy.ok():      # after Ctrl+C the context is already gone
            self.head_enable_pub.publish(Bool(data=False))
        self.relay.close()


def main(args=None):
    """Run the arm station."""
    rclpy.init(args=args)
    node = ArmStation()
    executor = MultiThreadedExecutor(num_threads=8)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
