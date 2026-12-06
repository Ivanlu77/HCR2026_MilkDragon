"""
Task state machine for the Task Manager, with no ROS imports.

One state machine runs every task from a table of steps (see the
interface spec in ``docs/``). It never drives a motor: it asks the
navigation and manipulation modules to act through the ``io`` object and
changes state on their results.

``io`` must provide:

* ``navigation_ready()`` / ``arm_ready()`` / ``align_ready()``: whether
  the action server is up.
* ``start_navigation(command_id, target_type, waypoint, yaw_degrees,
  timeout_s)`` and ``start_arm(command_id, operation, target_id,
  object_name, description, timeout_s)``: send one goal.
* ``start_align(command_id, waypoint, timeout_s)``: send one fine
  positioning goal (see below).
* ``prepare_arm(operation, target='')`` / ``sleep_arm()``: wake the arm
  station and have it stow and load ``operation``'s policy (at
  ``target``, the waypoint the base drives to) while the base drives; put
  it back to sleep (see below).
* ``stow_arm()``: ask the arm station to move the arms to the stow pose
  (a base step found them out of it: ``auto_stow_arm``).
* ``cancel_active()``: cancel the goal that is running.
* ``robot_state()``: the latest ``/robot/state`` as a dict with an
  ``age_s`` entry, or None if none has arrived.
* ``publish_status(status)``: publish a ``/task/status`` dict.
* ``log(event, **data)``: record one step.

Results come back through :meth:`TaskFsm.step_result`; time-based checks
run in :meth:`TaskFsm.tick`, which the node calls about ten times a second.

Nav2 stops within its goal tolerance, which is too coarse for the arm.
So a drive to one of the waypoints in ``align_waypoints`` is followed at
once by a fine positioning on the object seen there (``object_approach``:
centre it in the image, then hold the saved depth). It belongs to the
same step: the state is ALIGNING and the step only counts as done when
the positioning succeeded.

The arm sleeps between its operations (arm_station's ``sleep_when_idle``).
With ``prepare_arm``, the drive to the place of an arm operation (the
NAVIGATE step just before a MANIPULATE) also sends ``prepare_arm``: the
arms go to the stow pose and the policy loads on the way, so the goal
starts at once on arrival. After the task's last arm operation, and when
a task that woke the arm ends in any way, ``sleep_arm`` follows.

Before a task there is an interaction, which the state machine also owns
because it needs the voice module and the base to work together:

    wake word heard (:meth:`TaskFsm.wake`)
      -> TURNING_TO_USER   the base turns to face where the voice came from
      -> LISTENING         the voice module records the command
      -> a task (:meth:`TaskFsm.submit`), or back to IDLE

With ``wake_needs_start`` set, a wake word heard while IDLE is refused:
somebody has to start the run first (``ARM`` on :meth:`TaskFsm.control`,
the debug console's Start button). That puts the state machine in
WAIT_WAKE, where the next wake word is taken. One ``ARM`` is good for one
task; an interaction that ends without a task goes back to WAIT_WAKE.

To hand something over, the robot drives up to the user and waits
(WAIT_LOAD for the user to put something on the tray, WAIT_TAKE for the
user to take something off). The user ends the wait by voice: wake word, then a
confirmation, which arrives as ``CONFIRM`` on :meth:`TaskFsm.control`.
A wake word during such a wait does not turn the robot, since that
would swing the tray away from the user.

For debugging one stage at a time there are breakpoints. Every step has a
name (see :data:`TASK_FLOWS`; the interaction's two steps are
``turn_to_user`` and ``listen``). ``debug_pause_after`` lists the steps
after which the state machine stops in PAUSED, with nothing moving, until
``CONTINUE`` or ``CANCEL`` arrives on :meth:`TaskFsm.control`.
``debug_start_at`` starts a task at a later step, skipping the ones
before it.
"""

from dataclasses import dataclass
import math
import time

# After the arm has worked, the base stands right in front of the object,
# so Nav2 sees an obstacle ahead and will not start: a ``BACK`` step first
# drives straight back ``back_off_m`` (FsmConfig).
#
# Each step is (kind, target, name). The name is what breakpoints and
# /task/status refer to; it stays the same if steps are added or moved.
TASK_FLOWS = {
    'FETCH_BOX': [
        ('NAVIGATE', 'box', 'go_to_source'),
        ('MANIPULATE', 'PICK_TO_TRAY', 'pick'),
        ('BACK', None, 'back_off'),
        ('NAVIGATE', 'user_delivery', 'go_to_user'),
        ('WAIT_TAKE', None, 'wait_take'),
        ('NAVIGATE', 'home', 'return_home'),
    ],
    'FETCH_TABLE': [
        ('NAVIGATE', 'table', 'go_to_source'),
        ('MANIPULATE', 'PICK_TO_TRAY', 'pick'),
        ('BACK', None, 'back_off'),
        ('NAVIGATE', 'user_delivery', 'go_to_user'),
        ('WAIT_TAKE', None, 'wait_take'),
        ('NAVIGATE', 'home', 'return_home'),
    ],
    'TURN_OFF_LIGHT': [
        ('NAVIGATE', 'light_switch', 'go_to_switch'),
        ('MANIPULATE', 'TURN_OFF_LIGHT', 'switch_off'),
        ('BACK', None, 'back_off'),
        ('NAVIGATE', 'home', 'return_home'),
    ],
    'THROW_TRASH': [
        ('NAVIGATE', 'user_delivery', 'go_to_user'),
        ('WAIT_LOAD', None, 'wait_load'),
        ('NAVIGATE', 'rubbish_bin', 'go_to_bin'),
        ('MANIPULATE', 'DROP_TRASH', 'drop'),
        ('BACK', None, 'back_off'),
        ('NAVIGATE', 'home', 'return_home'),
    ],
}
# The interaction before a task, as breakpoint names.
INTERACTION_STEPS = ('turn_to_user', 'listen')
PAUSE_ALL = 'all'
FETCH_TASKS = ('FETCH_BOX', 'FETCH_TABLE')
# Tasks that may name which of several places to go to (``location``):
# the waypoint each task's source step drives to without one.
LOCATION_STEPS = {'FETCH_TABLE': 'table'}
# Where a FETCH_TABLE with a location goes, as 'location:waypoint' (the
# Task Manager's ``table_waypoints``). Empty: gaze picks the task, not a
# place, so the voice node sends no location and any location is refused.
TABLE_WAYPOINTS = ()
WAIT_STATES = ('WAIT_LOAD', 'WAIT_TAKE')


@dataclass
class FsmConfig:
    """Timeouts and safety settings."""

    nav_timeout_s: float = 180.0
    turn_timeout_s: float = 0.0       # 0: the navigation server decides
    # How far the base drives straight back after the arm has worked,
    # before the next drive. 0 or less: no back off.
    back_off_m: float = 0.3
    back_off_timeout_s: float = 0.0   # 0: the navigation server decides
    # The whole arm step: waiting for a preparation still under way (it
    # stows and loads on the drive; a load took 50-70 s on the Orin),
    # acting (the policy's duration_s) and the arms going back.
    arm_timeout_s: float = 240.0
    # Waypoints at which the base is positioned on the detected object
    # as soon as Nav2 has arrived. Empty: never.
    align_waypoints: tuple = ()
    align_timeout_s: float = 60.0
    # How long the user has to load or empty the tray and say so.
    wait_user_timeout_s: float = 120.0
    # How long LISTENING waits for the voice module to submit a command.
    listen_timeout_s: float = 30.0
    # A user closer to straight ahead than this is not turned towards.
    min_turn_deg: float = 10.0
    # A second wake word, heard after the robot has already turned to
    # the user, from further off straight ahead than this means the
    # first turn missed: turn again. 0 or less: never turn again.
    realign_min_deg: float = 20.0
    # True: a wake word starts nothing until ARM (the console's Start)
    # has put the state machine in WAIT_WAKE. False: any wake word heard
    # while IDLE starts the interaction.
    wake_needs_start: bool = False
    # True: a run does not end with its task. A task that completes (it
    # ends back home) re-arms: the next wake word is taken without a new
    # Start. A failed or canceled task still ends the run.
    keep_running: bool = False
    # Extra time for a result to arrive after a step's own timeout.
    result_margin_s: float = 5.0
    # Time for a cancelled step to confirm that it stopped.
    cancel_timeout_s: float = 5.0
    # Time for a step's start conditions (server up, base stopped, ...)
    # and its checks afterwards to become true.
    precondition_timeout_s: float = 3.0
    # Check /robot/state before moving the base or the arm. Without a
    # publisher of /robot/state this must be false or no step can start.
    require_robot_state: bool = False
    use_arm: bool = True
    # Wake the arm and load its policy while driving to where it works.
    prepare_arm: bool = True
    # A step that moves the base finds the arms out of the stow pose: ask
    # the arm station to stow them and wait up to stow_wait_s, instead of
    # failing with ARMS_NOT_STOWED after precondition_timeout_s. An arm
    # step that ends with the arms out is not a failure either: the next
    # base step stows them.
    auto_stow_arm: bool = True
    stow_wait_s: float = 60.0
    max_state_age_s: float = 0.5
    # Breakpoints: step names after which to stop in PAUSED until
    # CONTINUE. 'all' pauses after every step. Empty: never pause.
    debug_pause_after: tuple = ()
    # Start tasks at this step, skipping the earlier ones. '' : from the
    # first step. The robot must already be where that step expects.
    debug_start_at: str = ''
    # Where a FETCH_TABLE with a location goes, as 'location:waypoint'.
    # Empty by default: no location is accepted (INVALID_LOCATION).
    table_waypoints: tuple = TABLE_WAYPOINTS


class TaskFsm:
    """Runs one task at a time."""

    def __init__(self, io, config=None, clock=time.monotonic):
        self.io = io
        self.config = config or FsmConfig()
        self.clock = clock
        self.state = 'IDLE'
        self.task = None
        self.active = None    # the goal that is running
        self.pending = None   # a step waiting for its start conditions
        self.waiting = None   # WAIT_LOAD / WAIT_TAKE timing
        self.listening = None  # LISTENING timing
        self.paused = None    # what CONTINUE resumes
        self.armed = False    # ARM was given and no task has started yet
        self.step = ''        # name of the step running or just finished
        self.error = ''
        self.last_task = ('', '')
        self.task_count = 0
        self.command_count = 0

    # ---- status ------------------------------------------------------

    def status(self):
        """Return the current ``/task/status`` content."""
        task_id, task_type = self.last_task
        return {
            'task_id': task_id,
            'task_type': task_type,
            'state': self.state,
            'active_command_id':
                self.active['command_id'] if self.active else '',
            'error': self.error,
            'step': self.step,
        }

    def _set_state(self, state, error=''):
        changed = (state, error) != (self.state, self.error)
        self.state, self.error = state, error
        if changed:
            self.io.log('state', state=state, error=error)
        self.io.publish_status(self.status())

    def _rest(self):
        """Go to where the next wake word is waited for."""
        self._set_state('WAIT_WAKE' if self.armed else 'IDLE')

    # ---- submitting --------------------------------------------------

    def location_waypoints(self):
        """Return {location: waypoint} from ``table_waypoints``."""
        pairs = (item.split(':', 1) for item in self.config.table_waypoints
                 if ':' in item)
        return {key.strip(): value.strip() for key, value in pairs
                if key.strip() and value.strip()}

    def submit(self, task_type, object_name='', description='',
               location=''):
        """
        Start a task. Returns ``(accepted, task_id, error)``.

        Accepted while IDLE or WAIT_WAKE, and while LISTENING after a
        wake word. ``location`` (FETCH_TABLE only) picks the table, one of
        ``table_waypoints`` (none by default); '' keeps the task's usual
        waypoint.
        """
        if self.state == 'FAILED':
            return False, '', 'FAILED_NEEDS_RESET'
        if self.state not in ('IDLE', 'WAIT_WAKE', 'LISTENING'):
            return False, '', 'BUSY'
        if task_type not in TASK_FLOWS:
            return False, '', 'INVALID_TASK'
        if task_type in FETCH_TASKS and not (object_name or description):
            return False, '', 'INVALID_TASK'

        steps = TASK_FLOWS[task_type]
        location = (location or '').strip()
        if location:
            default = LOCATION_STEPS.get(task_type)
            waypoint = self.location_waypoints().get(location)
            if default is None or waypoint is None:
                return False, '', 'INVALID_LOCATION'
            steps = [
                (kind, waypoint if (kind, target) == ('NAVIGATE', default)
                 else target, name)
                for kind, target, name in steps
            ]
        start = 0
        if self.config.debug_start_at:
            names = [name for _, _, name in steps]
            if self.config.debug_start_at not in names:
                return False, '', 'UNKNOWN_START_STEP'
            start = names.index(self.config.debug_start_at)
        # The arm must be able to do every arm step before the base sets
        # off (a model loaded on the arm Jetson for each), not fail there.
        operations = [target for kind, target, _ in steps[start:]
                      if kind == 'MANIPULATE']
        check = getattr(self.io, 'arm_model_problem', None)
        if self.config.use_arm and operations and check is not None:
            problem = check(operations)
            if problem:
                return False, '', problem

        heard = self.listening is not None
        self.listening = None
        self.armed = False
        self.task_count += 1
        self.task = {
            'id': f'task_{self.task_count:03d}',
            'type': task_type,
            'object_name': object_name,
            'description': description,
            'location': location,
            'steps': steps,
            'index': start,
            'target': '',
            'tray_loaded': False,
        }
        # Take the skipped steps as done: where the arm last worked and
        # whether the tray is loaded follow from them.
        for kind, target, _ in steps[:start]:
            self._note_done(kind, target)
        self.last_task = (self.task['id'], task_type)
        self.io.log('task_accepted', task_id=self.task['id'],
                    task_type=task_type, object_name=object_name,
                    description=description, location=location)
        task_id = self.task['id']
        if start:
            self.io.log('steps_skipped', start_at=steps[start][2])
        if not (heard and self._pause('listen', self._start_step)):
            self._start_step()
        return True, task_id, ''

    # ---- interaction before a task -----------------------------------

    def wake(self, has_direction, yaw_degrees=0.0):
        """
        Take a wake word. Returns ``(accepted, turning, error)``.

        ``yaw_degrees`` is where the voice came from, relative to the
        robot's front, counter-clockwise positive. ``turning`` tells the
        voice module to wait for LISTENING before it records; otherwise
        it may record straight away.
        """
        if self._should_realign(has_direction, yaw_degrees):
            # The robot has turned to the user once, yet this wake word
            # still comes from well off straight ahead: turn again.
            self.listening = None
            self.paused = None
            self.io.log('wake', state=self.state, has_direction=True,
                        yaw_degrees=yaw_degrees, turning=True, realign=True)
            self._turn_to_user(yaw_degrees)
            return True, True, ''
        if self.state in WAIT_STATES or self.state == 'LISTENING':
            # Already attending to the user. Do not turn: during a
            # hand-over the tray must stay facing them.
            if self.listening is not None:
                self.listening['deadline'] = (
                    self.clock() + self.config.listen_timeout_s
                )
            self.io.log('wake', state=self.state, turning=False)
            return True, False, ''
        if self.state == 'FAILED':
            return False, False, 'FAILED_NEEDS_RESET'
        if self.state not in ('IDLE', 'WAIT_WAKE'):
            # Moving. The voice module should still listen, so that
            # "stop" can cancel the task.
            return False, False, 'BUSY'
        if self.state == 'IDLE' and self.config.wake_needs_start:
            # Nobody started a run: the wake word starts nothing.
            self.io.log('wake_ignored', reason='NOT_STARTED')
            return False, False, 'NOT_STARTED'

        self.last_task = ('', '')
        turning = (
            has_direction and math.isfinite(yaw_degrees)
            and abs(yaw_degrees) >= self.config.min_turn_deg
            and self._start_problem('TURN', None) is None
        )
        self.io.log('wake', state=self.state, has_direction=has_direction,
                    yaw_degrees=yaw_degrees, turning=turning)
        if not turning:
            self._listen()
            return True, False, ''
        self._turn_to_user(yaw_degrees)
        return True, True, ''

    def _should_realign(self, has_direction, yaw_degrees):
        """
        Return whether a wake word heard after the turn asks for another.

        Only between the turn to the user and a task: while LISTENING, or
        paused at the ``turn_to_user`` breakpoint. Never during a
        hand-over, where the tray must stay facing the user.
        """
        after_turn = self.state == 'LISTENING' or (
            self.state == 'PAUSED' and self.task is None
            and self.paused is not None and self.step == 'turn_to_user'
        )
        threshold = self.config.realign_min_deg
        return (
            after_turn and threshold > 0
            and has_direction and math.isfinite(yaw_degrees)
            and abs(yaw_degrees) >= threshold
            and self._start_problem('TURN', None) is None
        )

    def _turn_to_user(self, yaw_degrees):
        self.step = 'turn_to_user'
        self._dispatch('TURN', float(yaw_degrees), interaction=True)
        self._set_state('TURNING_TO_USER')
        self.io.start_navigation(
            self.active['command_id'], 'TURN', '', float(yaw_degrees),
            self.config.turn_timeout_s,
        )

    def _listen(self):
        self.step = 'listen'
        self.listening = {
            'deadline': self.clock() + self.config.listen_timeout_s,
        }
        self._set_state('LISTENING')

    # ---- steps -------------------------------------------------------

    # ---- breakpoints -------------------------------------------------

    def _pause(self, name, resume):
        """
        Stop in PAUSED if ``name`` is a breakpoint. Returns whether it did.

        ``resume`` is called when CONTINUE arrives.
        """
        wanted = self.config.debug_pause_after
        if name not in wanted and PAUSE_ALL not in wanted:
            return False
        self.paused = resume
        self.step = name
        self.io.log('paused', after=name)
        self._set_state('PAUSED')
        return True

    def _note_done(self, kind, target):
        """Record what a finished (or skipped) step leaves behind."""
        if kind == 'NAVIGATE':
            self.task['target'] = target
        elif kind == 'WAIT_LOAD' or target == 'PICK_TO_TRAY':
            self.task['tray_loaded'] = True
        elif kind == 'WAIT_TAKE' or target == 'DROP_TRASH':
            self.task['tray_loaded'] = False

    def _step_done(self):
        """Move on from the step that just succeeded."""
        kind, target, name = self.task['steps'][self.task['index']]
        self._note_done(kind, target)
        self.task['index'] += 1
        if kind == 'MANIPULATE' and not any(
                later == 'MANIPULATE'
                for later, _, _ in self.task['steps'][self.task['index']:]):
            self._sleep_arm(self.task)      # the last arm operation is done
        # Pausing after the last step would only delay COMPLETED.
        last = self.task['index'] >= len(self.task['steps'])
        if last or not self._pause(name, self._start_step):
            self._start_step()

    def _step(self):
        kind, target, _name = self.task['steps'][self.task['index']]
        return kind, target

    def _start_step(self):
        if self.task['index'] >= len(self.task['steps']):
            self._finish('COMPLETED')
            return
        kind, target = self._step()
        self.step = self.task['steps'][self.task['index']][2]
        if kind == 'MANIPULATE' and not self.config.use_arm:
            self.io.log('step_skipped', step=self.step, reason='ARM_DISABLED')
            self.task['index'] += 1
            self._start_step()
            return
        if kind == 'BACK' and self.config.back_off_m <= 0:
            self.io.log('step_skipped', step=self.step)
            self.task['index'] += 1
            self._start_step()
            return
        now = self.clock()
        if kind in WAIT_STATES:
            self.waiting = {
                'deadline': now + self.config.wait_user_timeout_s,
            }
            self._set_state(kind)
            return
        if kind == 'MANIPULATE':
            state = 'MANIPULATING'
            self.task['arm_awake'] = True   # its goal wakes the arm
        elif kind == 'NAVIGATE' and target == 'home':
            state = 'RETURNING'
        else:
            state = 'NAVIGATING'
        self.pending = {'phase': 'start', 'since': now}
        self._set_state(state)
        if kind == 'NAVIGATE':
            self._prepare_arm()
        self._try_start()

    def _prepare_arm(self):
        """Driving to an arm operation: have the arm get ready meanwhile."""
        index = self.task['index'] + 1
        if not (self.config.use_arm and self.config.prepare_arm
                and index < len(self.task['steps'])):
            return
        kind, operation, _name = self.task['steps'][index]
        if kind != 'MANIPULATE':
            return
        self.task['arm_awake'] = True
        # Where the base is driving: the arm station may use another model
        # there (its target_models, e.g. box for FETCH_BOX).
        _kind, target = self._step()
        self.io.log('arm_prepare', operation=operation, target=target)
        self.io.prepare_arm(operation, target=target)

    def _sleep_arm(self, task):
        """Put the arm back to sleep if this task woke it."""
        if task is not None and task.get('arm_awake'):
            task['arm_awake'] = False
            self.io.log('arm_sleep')
            self.io.sleep_arm()

    def _fresh_state(self):
        """Return ``(robot_state, problem)``; one of them is None."""
        state = self.io.robot_state()
        if state is None:
            return None, 'ROBOT_STATE_MISSING'
        if state['age_s'] > self.config.max_state_age_s:
            return None, 'ROBOT_STATE_STALE'
        return state, None

    @staticmethod
    def _true(state, name):
        return bool(state.get(f'{name}_valid')) and bool(state.get(name))

    def _start_problem(self, kind, target):
        """Return why the step cannot start yet, or None if it can."""
        if kind == 'MANIPULATE':
            if not self.io.arm_ready():
                return 'ARM_SERVER_UNAVAILABLE'
        elif kind == 'ALIGN':
            if not self.io.align_ready():
                return 'ALIGN_SERVER_UNAVAILABLE'
        elif not self.io.navigation_ready():
            return 'NAV_SERVER_UNAVAILABLE'
        if not (self.config.use_arm and self.config.require_robot_state):
            return None
        state, problem = self._fresh_state()
        if problem:
            return problem
        if not self._true(state, 'safety_ok'):
            return 'SAFETY_NOT_OK'
        if kind == 'MANIPULATE':
            # The arm may only move while the base is standing still.
            if not self._true(state, 'base_stopped'):
                return 'BASE_NOT_STOPPED'
            if target == 'DROP_TRASH' and state['tray_state'] != 'LOADED':
                return 'TRAY_NOT_LOADED'
        elif not self._true(state, 'arms_stowed'):
            # The base may only move while the arms are stowed.
            return 'ARMS_NOT_STOWED'
        return None

    def _try_start(self):
        kind, target = self._step()
        problem = self._start_problem(kind, target)
        if problem:
            waited = self.clock() - self.pending['since']
            limit = self.config.precondition_timeout_s
            if (problem == 'ARMS_NOT_STOWED' and self.config.use_arm
                    and self.config.auto_stow_arm):
                if not self.pending.get('stow_asked'):
                    # Once per step: the station moves them, /robot/state
                    # then says stowed and the step starts.
                    self.pending['stow_asked'] = True
                    self.task['arm_awake'] = True
                    self.io.log('arm_stow', step=self.step)
                    self.io.stow_arm()
                limit = max(limit, self.config.stow_wait_s)
            if waited >= limit:
                self.pending = None
                self._fail(problem)
            return
        self.pending = None
        self._dispatch(kind, target)
        command_id = self.active['command_id']
        self.io.publish_status(self.status())
        if kind == 'MANIPULATE':
            self.io.start_arm(
                command_id, target, self.task['target'],
                self.task['object_name'], self.task['description'],
                self.config.arm_timeout_s,
            )
        elif kind == 'TURN':
            self.io.start_navigation(
                command_id, 'TURN', '', target, self.config.turn_timeout_s,
            )
        elif kind == 'BACK':
            self.io.start_back_off(
                command_id, self.config.back_off_m,
                self.config.back_off_timeout_s,
            )
        else:
            self.io.start_navigation(
                command_id, 'WAYPOINT', target, 0.0,
                self.config.nav_timeout_s,
            )

    def _try_align(self):
        """Start the fine positioning that follows a drive."""
        problem = self._start_problem('ALIGN', None)
        if problem:
            waited = self.clock() - self.pending['since']
            if waited >= self.config.precondition_timeout_s:
                self.pending = None
                self._fail(problem)
            return
        _kind, waypoint = self._step()
        self.pending = None
        self._dispatch('ALIGN', waypoint)
        self.io.publish_status(self.status())
        self.io.start_align(
            self.active['command_id'], waypoint,
            self.config.align_timeout_s,
        )

    def _dispatch(self, kind, target, interaction=False):
        """Record the goal about to be sent as the one that is running."""
        self.command_count += 1
        prefix = {'MANIPULATE': 'arm', 'ALIGN': 'align'}.get(kind, 'nav')
        command_id = f'{prefix}_{self.command_count:03d}'
        if kind == 'MANIPULATE':
            timeout = self.config.arm_timeout_s
        elif kind == 'ALIGN':
            timeout = self.config.align_timeout_s
        elif kind == 'TURN':
            timeout = self.config.turn_timeout_s
        elif kind == 'BACK':
            timeout = self.config.back_off_timeout_s
        else:
            timeout = self.config.nav_timeout_s
        # A turn or back off with timeout 0 is timed by the navigation
        # server; allow the slowest full turn here.
        limit = timeout if timeout > 0 else 30.0
        self.active = {
            'command_id': command_id,
            'kind': kind,
            'target': target,
            'interaction': interaction,
            'deadline': self.clock() + limit + self.config.result_margin_s,
            'canceling': False,
            'abort_error': '',
            'cancel_deadline': None,
        }
        self.io.log('step_start', command_id=command_id, kind=kind,
                    target=target)

    def step_result(self, command_id, success, error='', info=None):
        """
        Take the result of a goal. Returns False if it was not expected.

        A result that does not belong to the goal that is running (a late
        or repeated one) is ignored.
        """
        if self.active is None or command_id != self.active['command_id']:
            self.io.log('result_ignored', command_id=command_id)
            return False
        active, self.active = self.active, None
        self.io.log('step_done', command_id=command_id, success=success,
                    error=error, **(info or {}))
        if active['interaction']:
            # A turn that failed must not stop the robot listening.
            if active['canceling']:
                self._rest()
            elif not self._pause('turn_to_user', self._listen):
                self._listen()
        elif active['canceling']:
            self._finish('CANCELED')
        elif active['abort_error']:
            self._fail(active['abort_error'])
        elif not success:
            self._fail(error or 'STEP_FAILED')
        elif (self.config.require_robot_state
              and active['target'] in ('PICK_TO_TRAY', 'DROP_TRASH')):
            # Do not take the arm's word for it: check the tray.
            self.pending = {'phase': 'verify', 'since': self.clock(),
                            'operation': active['target']}
            self._try_verify()
        elif (active['kind'] == 'NAVIGATE'
              and active['target'] in self.config.align_waypoints):
            # Nav2 has arrived: position the base on the object at once.
            self.pending = {'phase': 'align', 'since': self.clock()}
            self._set_state('ALIGNING')
            self._try_align()
        else:
            self._step_done()
        return True

    def _try_verify(self):
        operation = self.pending['operation']
        wanted = 'LOADED' if operation == 'PICK_TO_TRAY' else 'EMPTY'
        state, problem = self._fresh_state()
        if state is not None and state['tray_state'] == wanted:
            self.pending = None
            self._step_done()
            return
        waited = self.clock() - self.pending['since']
        if waited >= self.config.precondition_timeout_s:
            self.pending = None
            self._fail('VERIFICATION_FAILED')

    # ---- time-based checks -------------------------------------------

    def tick(self):
        """Run the checks that depend on time or on ``/robot/state``."""
        now = self.clock()
        if self.pending is not None:
            if self.pending['phase'] == 'start':
                self._try_start()
            elif self.pending['phase'] == 'align':
                self._try_align()
            else:
                self._try_verify()
        elif self.active is not None:
            self._check_active(now)
        elif self.waiting is not None:
            if now >= self.waiting['deadline']:
                self.waiting = None
                self._fail(f'{self.state}_TIMEOUT')
        elif self.listening is not None:
            if now >= self.listening['deadline']:
                self.listening = None
                self.io.log('listen_timeout')
                self._rest()

    def _abort_active(self, error, now):
        self.active['abort_error'] = error
        self.active['cancel_deadline'] = now + self.config.cancel_timeout_s
        self.io.log('step_abort', command_id=self.active['command_id'],
                    error=error)
        self.io.cancel_active()

    def _check_active(self, now):
        active = self.active
        stopping = active['canceling'] or active['abort_error']
        if stopping:
            if now >= active['cancel_deadline']:
                # The executor never confirmed that it stopped, so the
                # robot's state is unknown: do not go back to IDLE.
                self.active = None
                self._fail('STOP_NOT_CONFIRMED')
            return
        if now >= active['deadline']:
            self._abort_active('TIMEOUT', now)
            return
        carrying = (self.task is not None
                    and self.task['tray_loaded']
                    and active['kind'] == 'NAVIGATE'
                    and self.config.use_arm
                    and self.config.require_robot_state)
        if carrying:
            state, _ = self._fresh_state()
            # /robot/state learns of a load from the task status, so just
            # after CONFIRM it may still say EMPTY: only LOADED then EMPTY
            # within this step counts as emptied.
            if state is not None and state['tray_state'] == 'LOADED':
                active['tray_seen_loaded'] = True
            elif (state is not None and state['tray_state'] == 'EMPTY'
                    and active.get('tray_seen_loaded')):
                self._abort_active('TRAY_EMPTIED_IN_TRANSIT', now)

    # ---- control -----------------------------------------------------

    def control(self, task_id, operation):
        """Handle ``/task/control``. Returns ``(success, state, error)``."""
        if operation == 'RESET':
            if self.state != 'FAILED':
                return False, self.state, 'NOT_FAILED'
            self.io.log('reset')
            self._set_state('IDLE')
            return True, self.state, ''
        if operation == 'ARM':
            # Somebody started a run: take the next wake word.
            if self.state == 'FAILED':
                return False, self.state, 'FAILED_NEEDS_RESET'
            if self.state not in ('IDLE', 'WAIT_WAKE'):
                return False, self.state, 'BUSY'
            self.armed = True
            self.step = ''
            self.last_task = ('', '')
            self.io.log('armed')
            self._set_state('WAIT_WAKE')
            return True, self.state, ''
        if operation == 'CONFIRM':
            # The user says they have loaded or emptied the tray.
            if self.waiting is None:
                return False, self.state, 'NOT_WAITING'
            self.io.log('user_confirmed', state=self.state)
            self.waiting = None
            self._step_done()
            return True, self.state, ''
        if operation == 'CONTINUE':
            if self.paused is None:
                return False, self.state, 'NOT_PAUSED'
            resume, self.paused = self.paused, None
            self.io.log('continued', after=self.step)
            resume()
            return True, self.state, ''
        if operation == 'LISTEN_END':
            # The voice module heard no command, or none it understood.
            if self.listening is not None:
                self.listening = None
                self.io.log('listen_end')
                self._rest()
            return True, self.state, ''
        if operation != 'CANCEL':
            return False, self.state, 'UNKNOWN_OPERATION'
        # A canceled run needs a new ARM before the next wake word.
        self.armed = False
        if self.state == 'WAIT_WAKE':
            self.io.log('disarmed')
            self._set_state('IDLE')
            return True, self.state, ''
        if self.listening is not None:
            self.listening = None
            self._set_state('IDLE')
            return True, self.state, ''
        if self.paused is not None and self.task is None:
            # Paused between the turn to the user and listening.
            self.paused = None
            self._set_state('IDLE')
            return True, self.state, ''
        if self.task is None and self.active is None:
            return False, self.state, 'NO_ACTIVE_TASK'
        if self.task and task_id and task_id != self.task['id']:
            return False, self.state, 'TASK_MISMATCH'
        self.io.log('cancel_requested',
                    task_id=self.task['id'] if self.task else '')
        if self.active is None:
            # Nothing is moving (waiting to start, or for the user).
            self.pending = self.waiting = self.paused = None
            self._finish('CANCELED')
            return True, self.state, ''
        if not self.active['canceling']:
            self.active['canceling'] = True
            if not self.active['abort_error']:
                self.active['cancel_deadline'] = (
                    self.clock() + self.config.cancel_timeout_s
                )
                self.io.cancel_active()
        # CANCELED is published once the executor confirms it stopped.
        return True, self.state, ''

    # ---- finishing ---------------------------------------------------

    def _finish(self, state):
        self.io.log('task_end', task_id=self.task['id'], result=state)
        self._sleep_arm(self.task)
        self.task = None
        self._set_state(state)
        if state == 'COMPLETED' and self.config.keep_running:
            # Back home: the run goes on, the next wake word is taken.
            self.armed = True
            self.io.log('armed', reason='keep_running')
        self._rest()

    def _fail(self, error):
        task, self.task = self.task, None
        self.armed = False
        self.io.log('task_end', task_id=task['id'] if task else '',
                    result='FAILED', error=error)
        self._sleep_arm(task)
        self._set_state('FAILED', error)
