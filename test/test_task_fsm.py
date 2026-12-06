"""Tests for the task state machine."""

from mlkdrg_control.task_fsm import FsmConfig, TaskFsm

import pytest


class FakeClock:
    """A clock the test moves by hand."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class FakeIo:
    """Records what the state machine asks for."""

    def __init__(self):
        self.nav_up = True
        self.arm_up = True
        self.align_up = True
        self.goals = []
        self.cancels = 0
        self.arm_calls = []
        self.prepare_targets = []
        self.statuses = []
        self.events = []
        self.state = None

    def navigation_ready(self):
        return self.nav_up

    def arm_ready(self):
        return self.arm_up

    def align_ready(self):
        return self.align_up

    def start_align(self, command_id, waypoint, timeout_s):
        self.goals.append(('align', command_id, waypoint, timeout_s))

    def start_navigation(self, command_id, target_type, waypoint,
                         yaw_degrees, timeout_s):
        self.goals.append(
            ('nav', command_id, target_type, waypoint, yaw_degrees)
        )

    def start_back_off(self, command_id, distance_m, timeout_s):
        self.goals.append(('nav', command_id, 'BACK', '', distance_m))

    def start_arm(self, command_id, operation, target_id, object_name,
                  description, timeout_s):
        self.goals.append(
            ('arm', command_id, operation, target_id, object_name)
        )

    def prepare_arm(self, operation, target=''):
        self.arm_calls.append(('prepare', operation))
        self.prepare_targets.append(target)

    def sleep_arm(self):
        self.arm_calls.append(('sleep',))

    def stow_arm(self):
        self.arm_calls.append(('stow',))

    def cancel_active(self):
        self.cancels += 1

    def robot_state(self):
        return self.state

    def publish_status(self, status):
        self.statuses.append(dict(status))

    def log(self, event, **data):
        self.events.append((event, data))

    def set_state(self, tray='EMPTY', stable=0.0, age=0.0, **flags):
        self.state = {'tray_state': tray, 'empty_stable_seconds': stable,
                      'age_s': age}
        for name in ('base_stopped', 'arms_stowed', 'hands_clear',
                     'departure_area_clear', 'safety_ok'):
            self.state[name] = flags.get(name, True)
            self.state[f'{name}_valid'] = True

    def states(self):
        """Return the published states without repeats."""
        seen = []
        for status in self.statuses:
            if not seen or seen[-1] != status['state']:
                seen.append(status['state'])
        return seen


@pytest.fixture
def setup():
    """Return a state machine with fake io and clock."""
    io, clock = FakeIo(), FakeClock()
    return TaskFsm(io, FsmConfig(back_off_m=0.0), clock), io, clock


def finish(fsm, io, success=True, error=''):
    """Report the result of the goal that was sent last."""
    return fsm.step_result(io.goals[-1][1], success, error)


def test_wake_turns_to_the_user_then_listens(setup):
    """A wake word turns the base, then waits for the command."""
    fsm, io, _ = setup
    assert fsm.wake(True, 60.0) == (True, True, '')
    assert io.goals == [('nav', 'nav_001', 'TURN', '', 60.0)]
    assert fsm.state == 'TURNING_TO_USER'
    finish(fsm, io)
    assert fsm.state == 'LISTENING'
    assert fsm.submit('TURN_OFF_LIGHT')[0]
    assert io.states() == ['TURNING_TO_USER', 'LISTENING', 'NAVIGATING']


def test_wake_without_a_useful_direction_listens_at_once(setup):
    """No direction, or a user already in front, means no turn."""
    fsm, io, _ = setup
    assert fsm.wake(False) == (True, False, '')
    assert fsm.state == 'LISTENING'
    assert fsm.control('', 'LISTEN_END') == (True, 'IDLE', '')
    assert fsm.wake(True, 4.0) == (True, False, '')
    assert fsm.state == 'LISTENING'
    assert io.goals == []


def test_second_wake_from_far_off_turns_again(setup):
    """A wake word well off straight ahead after the turn: it missed."""
    fsm, io, _ = setup
    fsm.wake(True, 60.0)
    finish(fsm, io)
    assert fsm.state == 'LISTENING'
    assert fsm.wake(True, -35.0) == (True, True, '')
    assert fsm.state == 'TURNING_TO_USER'
    assert io.goals[-1] == ('nav', 'nav_002', 'TURN', '', -35.0)
    finish(fsm, io)
    assert fsm.state == 'LISTENING'
    assert fsm.submit('TURN_OFF_LIGHT')[0]


def test_second_wake_from_nearly_ahead_keeps_listening(setup):
    """Below the threshold, or without a direction, there is no new turn."""
    fsm, io, clock = setup
    fsm.wake(True, 60.0)
    finish(fsm, io)
    clock.now += 20
    assert fsm.wake(True, fsm.config.realign_min_deg - 1) == (True, False, '')
    assert fsm.wake(False) == (True, False, '')
    assert fsm.wake(True, float('nan')) == (True, False, '')
    assert fsm.state == 'LISTENING' and len(io.goals) == 1
    # The wake word still gives the user more time to speak.
    clock.now += fsm.config.listen_timeout_s - 1
    fsm.tick()
    assert fsm.state == 'LISTENING'


def test_turning_again_can_be_switched_off(setup):
    """realign_min_deg of 0 keeps the old behaviour."""
    fsm, io, _ = setup
    fsm.config.realign_min_deg = 0.0
    fsm.wake(True, 60.0)
    finish(fsm, io)
    assert fsm.wake(True, 90.0) == (True, False, '')
    assert len(io.goals) == 1


def test_wake_during_a_hand_over_never_turns(setup):
    """The tray must stay facing the user, whatever the direction."""
    fsm, io, _ = setup
    fsm.wake(False)
    fsm.submit('THROW_TRASH')
    while fsm.state != 'WAIT_LOAD':
        finish(fsm, io)
    goals = len(io.goals)
    assert fsm.wake(True, 170.0) == (True, False, '')
    assert fsm.state == 'WAIT_LOAD' and len(io.goals) == goals


def test_failed_turn_still_listens(setup):
    """A turn that fails must not stop the robot hearing the command."""
    fsm, io, _ = setup
    fsm.wake(True, 90.0)
    finish(fsm, io, success=False, error='TIMEOUT')
    assert fsm.state == 'LISTENING'


def test_listening_times_out_to_idle(setup):
    """With no command, the robot goes back to waiting for a wake word."""
    fsm, io, clock = setup
    fsm.wake(False)
    clock.now += fsm.config.listen_timeout_s + 1
    fsm.tick()
    assert fsm.state == 'IDLE'


def test_wake_is_refused_while_moving(setup):
    """A wake word does not interrupt a task that is under way."""
    fsm, io, _ = setup
    fsm.submit('TURN_OFF_LIGHT')
    assert fsm.wake(True, 90.0) == (False, False, 'BUSY')
    assert len(io.goals) == 1


def test_cancel_during_the_turn_to_the_user(setup):
    """Stop during the wake turn ends the interaction."""
    fsm, io, _ = setup
    fsm.wake(True, 90.0)
    assert fsm.control('', 'CANCEL')[0]
    assert io.cancels == 1
    finish(fsm, io, success=False, error='CANCELED')
    assert fsm.state == 'IDLE'


def test_turn_off_light_flow(setup):
    """Go to the switch, operate it, come home."""
    fsm, io, _ = setup
    fsm.submit('TURN_OFF_LIGHT')
    assert io.goals[-1][2:4] == ('WAYPOINT', 'light_switch')
    finish(fsm, io)
    assert io.goals[-1] == (
        'arm', 'arm_002', 'TURN_OFF_LIGHT', 'light_switch', ''
    )
    assert fsm.state == 'MANIPULATING'
    finish(fsm, io)
    assert io.goals[-1][2:4] == ('WAYPOINT', 'home')
    assert fsm.state == 'RETURNING'
    finish(fsm, io)
    assert io.states() == [
        'NAVIGATING', 'MANIPULATING', 'RETURNING', 'COMPLETED', 'IDLE',
    ]


def test_throw_trash_collects_from_the_user_first(setup):
    """Drive to the user, wait for the trash, then go to the bin."""
    fsm, io, _ = setup
    fsm.submit('THROW_TRASH')
    assert io.goals[-1][2:4] == ('WAYPOINT', 'user_delivery')
    finish(fsm, io)
    assert fsm.state == 'WAIT_LOAD'
    assert len(io.goals) == 1

    # A wake word now must not turn the tray away from the user.
    assert fsm.wake(True, 170.0) == (True, False, '')
    assert fsm.state == 'WAIT_LOAD'
    assert len(io.goals) == 1
    assert fsm.control('', 'CONFIRM') == (True, 'NAVIGATING', '')
    assert io.goals[-1][2:4] == ('WAYPOINT', 'rubbish_bin')
    finish(fsm, io)
    assert io.goals[-1][2:4] == ('DROP_TRASH', 'rubbish_bin')
    finish(fsm, io)
    assert io.goals[-1][2:4] == ('WAYPOINT', 'home')
    finish(fsm, io)
    assert fsm.state == 'IDLE'


def test_fetch_waits_for_the_user_at_the_delivery_point(setup):
    """A fetch task goes home only after the user says they took it."""
    fsm, io, _ = setup
    fsm.submit('FETCH_TABLE', object_name='pen', description='red')
    assert io.goals[-1][3] == 'table'
    finish(fsm, io)
    assert io.goals[-1] == ('arm', 'arm_002', 'PICK_TO_TRAY', 'table', 'pen')
    finish(fsm, io)
    assert io.goals[-1][3] == 'user_delivery'
    finish(fsm, io)
    assert fsm.state == 'WAIT_TAKE'

    # The tray is not watched: only the user's word ends the wait.
    io.set_state(tray='EMPTY', stable=10.0)
    fsm.tick()
    assert fsm.state == 'WAIT_TAKE'
    assert fsm.control('', 'CONFIRM') == (True, 'RETURNING', '')
    assert io.goals[-1][3] == 'home'
    finish(fsm, io)
    assert fsm.state == 'IDLE'


def test_no_location_is_accepted_by_default(setup):
    """Gaze picks the task, not a place: every location is refused."""
    fsm, _, _ = setup
    assert fsm.location_waypoints() == {}
    for location in ('left', 'middle', 'right', 'table', 'box'):
        assert fsm.submit('FETCH_TABLE', 'pen', location=location) == (
            False, '', 'INVALID_LOCATION')
    assert fsm.submit('FETCH_BOX', 'pen', location='box') == (
        False, '', 'INVALID_LOCATION')
    assert fsm.state == 'IDLE'


def test_an_empty_location_keeps_the_usual_waypoint(setup):
    """An empty location (what the voice node sends) drives to 'table'."""
    fsm, io, _ = setup
    assert fsm.submit('FETCH_TABLE', 'pen', location='')[0]
    assert io.goals[-1][3] == 'table'
    assert fsm.task['location'] == ''


def test_table_waypoints_can_be_changed():
    """table_waypoints maps locations to any waypoint names."""
    io = FakeIo()
    fsm = TaskFsm(io, FsmConfig(table_waypoints=('left:desk_a', 'bad')),
                  FakeClock())
    assert fsm.location_waypoints() == {'left': 'desk_a'}
    assert fsm.submit('FETCH_TABLE', 'pen', location='left')[0]
    assert io.goals[-1][3] == 'desk_a'
    assert fsm.task['location'] == 'left'
    finish(fsm, io)
    assert io.goals[-1] == ('arm', 'arm_002', 'PICK_TO_TRAY', 'desk_a', 'pen')


def test_a_location_only_suits_fetch_table():
    """Only FETCH_TABLE takes a location, and only a known one."""
    fsm = TaskFsm(FakeIo(), FsmConfig(table_waypoints=('left:desk_a',)),
                  FakeClock())
    assert fsm.submit('FETCH_TABLE', 'pen', location='kitchen') == (
        False, '', 'INVALID_LOCATION')
    assert fsm.submit('FETCH_BOX', 'pen', location='left') == (
        False, '', 'INVALID_LOCATION')
    assert fsm.state == 'IDLE'


def test_location_waypoint_is_fine_positioned_when_listed():
    """A table waypoint in align_waypoints gets its fine positioning."""
    io = FakeIo()
    fsm = TaskFsm(io, FsmConfig(align_waypoints=('desk_a',),
                                table_waypoints=('left:desk_a',)),
                  FakeClock())
    fsm.submit('FETCH_TABLE', 'pen', location='left')
    finish(fsm, io)
    assert io.goals[-1][0] == 'align'
    assert io.goals[-1][2] == 'desk_a'


def test_confirm_only_counts_during_a_hand_over(setup):
    """CONFIRM outside WAIT_LOAD / WAIT_TAKE is refused."""
    fsm, io, _ = setup
    assert fsm.control('', 'CONFIRM') == (False, 'IDLE', 'NOT_WAITING')
    fsm.submit('TURN_OFF_LIGHT')
    assert fsm.control('', 'CONFIRM')[2] == 'NOT_WAITING'


def test_hand_over_times_out(setup):
    """The wait for the user is bounded."""
    fsm, io, clock = setup
    fsm.submit('THROW_TRASH')
    finish(fsm, io)
    finish(fsm, io)
    clock.now += fsm.config.wait_user_timeout_s + 1
    fsm.tick()
    assert fsm.state == 'FAILED'
    assert fsm.error == 'WAIT_LOAD_TIMEOUT'


def test_busy_and_invalid_tasks_are_rejected(setup):
    """Only one valid task runs at a time."""
    fsm, io, _ = setup
    assert fsm.submit('DANCE') == (False, '', 'INVALID_TASK')
    assert fsm.submit('FETCH_BOX') == (False, '', 'INVALID_TASK')
    assert fsm.submit('THROW_TRASH')[0]
    assert fsm.submit('TURN_OFF_LIGHT') == (False, '', 'BUSY')


def test_failure_stops_the_task_and_needs_a_reset(setup):
    """A failed step is not followed by the next one."""
    fsm, io, _ = setup
    fsm.submit('TURN_OFF_LIGHT')
    finish(fsm, io, success=False, error='ABORTED')
    assert fsm.state == 'FAILED'
    assert fsm.error == 'ABORTED'
    assert len(io.goals) == 1
    assert fsm.submit('THROW_TRASH') == (False, '', 'FAILED_NEEDS_RESET')
    assert fsm.control('', 'RESET') == (True, 'IDLE', '')
    assert fsm.submit('THROW_TRASH')[0]


def test_late_and_repeated_results_are_ignored(setup):
    """Only the running goal's result moves the task on."""
    fsm, io, _ = setup
    fsm.submit('TURN_OFF_LIGHT')
    first = io.goals[-1][1]
    assert fsm.step_result('nav_999', True) is False
    assert fsm.step_result(first, True) is True
    assert fsm.step_result(first, True) is False
    assert len(io.goals) == 2


def test_cancel_waits_for_the_stop_confirmation(setup):
    """CANCELED is only reported once the goal has ended."""
    fsm, io, _ = setup
    fsm.submit('TURN_OFF_LIGHT')
    assert fsm.control('', 'CANCEL') == (True, 'NAVIGATING', '')
    assert io.cancels == 1
    assert fsm.state == 'NAVIGATING'
    finish(fsm, io, success=False, error='CANCELED')
    assert io.states() == ['NAVIGATING', 'CANCELED', 'IDLE']
    assert len(io.goals) == 1


def test_cancel_without_confirmation_fails(setup):
    """An executor that never confirms leaves the task FAILED."""
    fsm, io, clock = setup
    fsm.submit('TURN_OFF_LIGHT')
    fsm.control('', 'CANCEL')
    clock.now += fsm.config.cancel_timeout_s + 1
    fsm.tick()
    assert fsm.state == 'FAILED'
    assert fsm.error == 'STOP_NOT_CONFIRMED'


def test_cancel_while_waiting_for_the_user(setup):
    """With nothing moving, cancel takes effect at once."""
    fsm, io, _ = setup
    fsm.submit('FETCH_BOX', object_name='pen')
    for _ in range(4):
        finish(fsm, io)
    assert fsm.state == 'WAIT_TAKE'
    assert fsm.control('task_001', 'CANCEL') == (True, 'IDLE', '')
    assert io.cancels == 0


def test_cancel_checks_the_task(setup):
    """Cancel needs a running task and the right id."""
    fsm, io, _ = setup
    assert fsm.control('', 'CANCEL') == (False, 'IDLE', 'NO_ACTIVE_TASK')
    fsm.submit('THROW_TRASH')
    assert fsm.control('task_042', 'CANCEL')[2] == 'TASK_MISMATCH'
    assert fsm.control('', 'DANCE')[2] == 'UNKNOWN_OPERATION'
    assert fsm.control('', 'RESET')[2] == 'NOT_FAILED'


def test_step_timeout_cancels_then_fails(setup):
    """A step that overruns is cancelled and the task fails."""
    fsm, io, clock = setup
    fsm.submit('TURN_OFF_LIGHT')
    clock.now += fsm.config.nav_timeout_s + fsm.config.result_margin_s + 1
    fsm.tick()
    assert io.cancels == 1
    assert fsm.state == 'NAVIGATING'
    finish(fsm, io, success=False, error='CANCELED')
    assert fsm.state == 'FAILED'
    assert fsm.error == 'TIMEOUT'


def test_missing_server_fails_after_a_short_wait(setup):
    """A step waits briefly for its action server, then gives up."""
    fsm, io, clock = setup
    io.nav_up = False
    fsm.submit('TURN_OFF_LIGHT')
    assert io.goals == []
    assert fsm.state == 'NAVIGATING'
    clock.now += 1.0
    io.nav_up = True
    fsm.tick()
    assert len(io.goals) == 1

    io.arm_up = False
    finish(fsm, io)
    assert len(io.goals) == 1
    clock.now += fsm.config.precondition_timeout_s + 1
    fsm.tick()
    assert fsm.state == 'FAILED'
    assert fsm.error == 'ARM_SERVER_UNAVAILABLE'


def checked(io, clock, **settings):
    """Return a state machine that checks /robot/state."""
    settings.setdefault('auto_stow_arm', False)
    return TaskFsm(io, FsmConfig(require_robot_state=True, back_off_m=0.0,
                                 **settings), clock)


def test_arms_out_are_stowed_before_the_base_moves():
    """auto_stow_arm: ask the station to stow once, then drive."""
    io, clock = FakeIo(), FakeClock()
    fsm = checked(io, clock, auto_stow_arm=True)
    io.set_state(arms_stowed=False)
    fsm.submit('TURN_OFF_LIGHT')
    assert io.goals == []
    assert io.arm_calls[-1] == ('stow',)
    clock.now += fsm.config.precondition_timeout_s + 1
    fsm.tick()
    fsm.tick()
    assert fsm.state == 'NAVIGATING'        # still waiting, not failed
    assert io.arm_calls.count(('stow',)) == 1
    io.set_state()
    fsm.tick()
    assert io.goals[-1][0] == 'nav'


def test_arms_that_never_stow_fail_after_the_stow_wait():
    """auto_stow_arm: still ARMS_NOT_STOWED if they never get there."""
    io, clock = FakeIo(), FakeClock()
    fsm = checked(io, clock, auto_stow_arm=True)
    io.set_state(arms_stowed=False)
    fsm.submit('TURN_OFF_LIGHT')
    clock.now += fsm.config.stow_wait_s + 1
    fsm.tick()
    assert fsm.state == 'FAILED'
    assert fsm.error == 'ARMS_NOT_STOWED'
    assert io.goals == []


def test_base_does_not_move_with_the_arms_out():
    """Interlock: the base waits for the arms to be stowed."""
    io, clock = FakeIo(), FakeClock()
    fsm = checked(io, clock)
    io.set_state(arms_stowed=False)
    fsm.submit('TURN_OFF_LIGHT')
    assert io.goals == []
    clock.now += fsm.config.precondition_timeout_s + 1
    fsm.tick()
    assert fsm.state == 'FAILED'
    assert fsm.error == 'ARMS_NOT_STOWED'


def test_arm_does_not_move_while_the_base_moves():
    """Interlock: the arm waits for the base to stop."""
    io, clock = FakeIo(), FakeClock()
    fsm = checked(io, clock)
    io.set_state()
    fsm.submit('TURN_OFF_LIGHT')
    io.set_state(base_stopped=False)
    finish(fsm, io)
    assert len(io.goals) == 1
    io.set_state()
    fsm.tick()
    assert io.goals[-1][0] == 'arm'


def test_unknown_state_blocks_motion():
    """No observation, or an old one, is treated as unsafe."""
    io, clock = FakeIo(), FakeClock()
    fsm = checked(io, clock)
    fsm.submit('TURN_OFF_LIGHT')
    assert io.goals == []
    io.set_state(age=3.0)
    fsm.tick()
    assert io.goals == []
    clock.now += fsm.config.precondition_timeout_s + 1
    fsm.tick()
    assert fsm.error == 'ROBOT_STATE_STALE'


def test_pick_is_verified_on_the_tray():
    """The arm reporting success is not enough: the tray must be loaded."""
    io, clock = FakeIo(), FakeClock()
    fsm = checked(io, clock)
    io.set_state(tray='EMPTY')
    fsm.submit('FETCH_BOX', object_name='pen')
    finish(fsm, io)
    finish(fsm, io)
    assert fsm.state == 'MANIPULATING'
    assert len(io.goals) == 2
    clock.now += fsm.config.precondition_timeout_s + 1
    fsm.tick()
    assert fsm.state == 'FAILED'
    assert fsm.error == 'VERIFICATION_FAILED'


def test_trash_needs_a_loaded_tray_and_an_empty_one_after():
    """DROP_TRASH is checked before and after."""
    io, clock = FakeIo(), FakeClock()
    fsm = checked(io, clock)
    io.set_state(tray='EMPTY')
    fsm.submit('THROW_TRASH')
    finish(fsm, io)
    finish(fsm, io)
    io.set_state(tray='LOADED')
    fsm.control('', 'CONFIRM')
    finish(fsm, io)
    assert io.goals[-1][2] == 'DROP_TRASH'
    finish(fsm, io)
    assert fsm.state == 'MANIPULATING'   # tray still reads LOADED
    io.set_state(tray='EMPTY')
    fsm.tick()
    assert fsm.state == 'RETURNING'


def test_tray_emptying_on_the_way_is_a_failure():
    """An item that vanishes in transit was dropped, not delivered."""
    io, clock = FakeIo(), FakeClock()
    fsm = checked(io, clock)
    io.set_state(tray='EMPTY')
    fsm.submit('FETCH_BOX', object_name='pen')
    finish(fsm, io)
    io.set_state(tray='LOADED')
    finish(fsm, io)
    assert io.goals[-1][3] == 'user_delivery'
    fsm.tick()   # the tray reads LOADED on the way
    io.set_state(tray='EMPTY')
    fsm.tick()
    assert io.cancels == 1
    finish(fsm, io, success=False, error='CANCELED')
    assert fsm.state == 'FAILED'
    assert fsm.error == 'TRAY_EMPTIED_IN_TRANSIT'


def test_a_stale_empty_tray_after_loading_is_not_a_failure():
    """Just after CONFIRM /robot/state may still say EMPTY: drive on."""
    io, clock = FakeIo(), FakeClock()
    fsm = checked(io, clock)
    io.set_state(tray='EMPTY')
    fsm.submit('THROW_TRASH')
    finish(fsm, io)
    assert fsm.state == 'WAIT_LOAD'
    fsm.control('', 'CONFIRM')
    fsm.tick()   # robot_state has not seen the load yet
    assert io.goals[-1][3] == 'rubbish_bin' and io.cancels == 0
    io.set_state(tray='LOADED')
    fsm.tick()
    assert io.cancels == 0 and fsm.state == 'NAVIGATING'
    io.set_state(tray='EMPTY')
    fsm.tick()   # now it was emptied on the way
    assert io.cancels == 1


def paused_setup(*steps, start_at=''):
    """Return a state machine with breakpoints after ``steps``."""
    io, clock = FakeIo(), FakeClock()
    config = FsmConfig(debug_pause_after=steps, debug_start_at=start_at,
                       back_off_m=0.0)
    return TaskFsm(io, config, clock), io, clock


def test_breakpoint_pauses_after_a_step_until_continue():
    """The task stops with nothing running, and CONTINUE carries on."""
    fsm, io, _ = paused_setup('go_to_user')
    fsm.submit('THROW_TRASH')
    assert fsm.status()['step'] == 'go_to_user'
    finish(fsm, io)
    assert fsm.state == 'PAUSED'
    assert fsm.status()['step'] == 'go_to_user'
    assert len(io.goals) == 1
    assert fsm.submit('TURN_OFF_LIGHT') == (False, '', 'BUSY')
    assert fsm.wake(True, 90.0) == (False, False, 'BUSY')
    assert fsm.control('', 'CONTINUE') == (True, 'WAIT_LOAD', '')
    assert fsm.state == 'WAIT_LOAD'


def test_pause_all_single_steps_and_skips_the_last_step():
    """'all' pauses after every step except the final one."""
    fsm, io, _ = paused_setup('all')
    fsm.submit('TURN_OFF_LIGHT')
    finish(fsm, io)
    assert fsm.state == 'PAUSED'
    fsm.control('', 'CONTINUE')
    finish(fsm, io)
    assert fsm.state == 'PAUSED'
    fsm.control('', 'CONTINUE')
    finish(fsm, io)
    assert fsm.state == 'IDLE'


def test_breakpoint_after_a_hand_over():
    """A wait step that the user confirms can be a breakpoint too."""
    fsm, io, _ = paused_setup('wait_load')
    fsm.submit('THROW_TRASH')
    finish(fsm, io)
    assert fsm.control('', 'CONFIRM') == (True, 'PAUSED', '')
    assert len(io.goals) == 1


def test_breakpoints_in_the_interaction():
    """The turn to the user and listening are steps like any other."""
    fsm, io, _ = paused_setup('turn_to_user', 'listen')
    fsm.wake(True, 60.0)
    finish(fsm, io)
    assert fsm.state == 'PAUSED'
    assert fsm.status()['step'] == 'turn_to_user'
    assert fsm.control('', 'CONTINUE') == (True, 'LISTENING', '')
    assert fsm.submit('TURN_OFF_LIGHT')[0]
    assert fsm.state == 'PAUSED'
    assert fsm.status()['step'] == 'listen'
    assert len(io.goals) == 1
    fsm.control('', 'CONTINUE')
    assert io.goals[-1][3] == 'light_switch'


def test_second_wake_at_the_turn_breakpoint_turns_again():
    """Paused after the turn, a far-off wake word turns and pauses again."""
    fsm, io, _ = paused_setup('turn_to_user')
    fsm.wake(True, 60.0)
    finish(fsm, io)
    assert fsm.state == 'PAUSED'
    assert fsm.wake(True, 5.0) == (False, False, 'BUSY')
    assert fsm.wake(True, 40.0) == (True, True, '')
    assert fsm.state == 'TURNING_TO_USER'
    finish(fsm, io)
    assert fsm.state == 'PAUSED'
    assert fsm.control('', 'CONTINUE') == (True, 'LISTENING', '')


def test_wake_at_a_task_breakpoint_does_not_turn():
    """Only the pause right after the turn to the user allows a new turn."""
    fsm, io, _ = paused_setup('go_to_switch')
    fsm.wake(False)
    fsm.submit('TURN_OFF_LIGHT')
    finish(fsm, io)
    assert fsm.state == 'PAUSED'
    assert fsm.wake(True, 90.0) == (False, False, 'BUSY')
    assert len(io.goals) == 1


def test_cancel_from_a_breakpoint():
    """CANCEL ends a paused task or a paused interaction."""
    fsm, io, _ = paused_setup('all')
    fsm.submit('TURN_OFF_LIGHT')
    finish(fsm, io)
    assert fsm.control('', 'CANCEL') == (True, 'IDLE', '')
    assert io.states()[-2:] == ['CANCELED', 'IDLE']
    fsm.wake(True, 60.0)
    finish(fsm, io)
    assert fsm.control('', 'CANCEL') == (True, 'IDLE', '')
    assert fsm.control('', 'CONTINUE') == (False, 'IDLE', 'NOT_PAUSED')


def test_start_at_skips_the_earlier_steps():
    """A task can begin part way, with the skipped steps taken as done."""
    fsm, io, _ = paused_setup(start_at='drop')
    fsm.submit('THROW_TRASH')
    assert io.goals == [('arm', 'arm_001', 'DROP_TRASH', 'rubbish_bin', '')]
    assert fsm.task['tray_loaded'] is True
    finish(fsm, io)
    assert io.goals[-1][3] == 'home'


def test_start_at_must_be_a_step_of_the_task():
    """A start step from another task is refused, not ignored."""
    fsm, io, _ = paused_setup(start_at='drop')
    assert fsm.submit('TURN_OFF_LIGHT') == (False, '', 'UNKNOWN_START_STEP')


# ---- starting a run before the wake word ----------------------------

@pytest.fixture
def gated():
    """Return a state machine where a wake word needs ARM first."""
    io, clock = FakeIo(), FakeClock()
    return TaskFsm(io, FsmConfig(wake_needs_start=True, back_off_m=0.0), clock), io, clock


def test_wake_word_starts_nothing_until_armed(gated):
    fsm, io, _ = gated
    assert fsm.wake(True, 60.0) == (False, False, 'NOT_STARTED')
    assert fsm.state == 'IDLE' and io.goals == []
    assert fsm.control('', 'ARM') == (True, 'WAIT_WAKE', '')
    assert fsm.wake(True, 60.0) == (True, True, '')
    assert fsm.state == 'TURNING_TO_USER'


def test_one_arm_is_good_for_one_task(gated):
    fsm, io, _ = gated
    fsm.control('', 'ARM')
    fsm.wake(False)
    assert fsm.state == 'LISTENING'
    assert fsm.submit('TURN_OFF_LIGHT')[0]
    for _ in range(3):
        finish(fsm, io)
    assert fsm.state == 'IDLE'
    assert fsm.wake(False) == (False, False, 'NOT_STARTED')


def _looping():
    io, clock = FakeIo(), FakeClock()
    config = FsmConfig(wake_needs_start=True, keep_running=True, back_off_m=0.0)
    return TaskFsm(io, config, clock), io, clock


def test_keep_running_takes_the_next_wake_word_after_a_task():
    fsm, io, _ = _looping()
    fsm.control('', 'ARM')
    for _ in range(2):          # two tasks, one Start
        fsm.wake(False)
        assert fsm.submit('TURN_OFF_LIGHT')[0]
        for _ in range(3):      # to the switch, switch off, home
            finish(fsm, io)
        assert fsm.state == 'WAIT_WAKE'
        assert fsm.wake(False) == (True, False, '')
        fsm.control('', 'LISTEN_END')


def test_keep_running_still_stops_after_a_failure_or_cancel():
    fsm, io, _ = _looping()
    fsm.control('', 'ARM')
    fsm.wake(False)
    fsm.submit('TURN_OFF_LIGHT')
    finish(fsm, io, success=False, error='BLOCKED')
    assert fsm.state == 'FAILED'
    fsm.control('', 'RESET')
    assert fsm.wake(False) == (False, False, 'NOT_STARTED')
    fsm.control('', 'ARM')
    fsm.wake(False)
    fsm.submit('TURN_OFF_LIGHT')
    fsm.control('', 'CANCEL')
    finish(fsm, io, success=False, error='CANCELED')
    assert fsm.state == 'IDLE'
    assert fsm.wake(False) == (False, False, 'NOT_STARTED')


def test_interaction_without_a_task_waits_for_the_wake_word_again(gated):
    """Nothing understood, or silence: the run is still to come."""
    fsm, _, clock = gated
    fsm.control('', 'ARM')
    fsm.wake(False)
    fsm.control('', 'LISTEN_END')
    assert fsm.state == 'WAIT_WAKE'
    fsm.wake(False)
    clock.now += fsm.config.listen_timeout_s + 1
    fsm.tick()
    assert fsm.state == 'WAIT_WAKE'
    assert fsm.wake(False) == (True, False, '')


def test_cancel_disarms(gated):
    fsm, _, _ = gated
    fsm.control('', 'ARM')
    assert fsm.control('', 'CANCEL') == (True, 'IDLE', '')
    assert fsm.wake(False) == (False, False, 'NOT_STARTED')
    # ... also once the interaction has begun.
    fsm.control('', 'ARM')
    fsm.wake(False)
    assert fsm.control('', 'CANCEL') == (True, 'IDLE', '')
    assert fsm.wake(False) == (False, False, 'NOT_STARTED')


def test_arm_is_refused_while_busy_or_failed(gated):
    fsm, io, _ = gated
    fsm.submit('TURN_OFF_LIGHT')
    assert fsm.control('', 'ARM') == (False, 'NAVIGATING', 'BUSY')
    finish(fsm, io, success=False, error='BLOCKED')
    assert fsm.control('', 'ARM') == (False, 'FAILED', 'FAILED_NEEDS_RESET')


def test_without_the_gate_any_wake_word_is_taken(setup):
    """The default: as before, and ARM is still allowed."""
    fsm, _, _ = setup
    assert fsm.wake(False) == (True, False, '')
    fsm.control('', 'CANCEL')
    assert fsm.control('', 'ARM') == (True, 'WAIT_WAKE', '')
    assert fsm.wake(False) == (True, False, '')


# --- fine positioning after a drive ----------------------------------------

@pytest.fixture
def aligning():
    """Return a state machine that aligns at the box and the table."""
    io, clock = FakeIo(), FakeClock()
    config = FsmConfig(align_waypoints=('box', 'table'), back_off_m=0.0)
    return TaskFsm(io, config, clock), io, clock


def test_align_starts_as_soon_as_the_drive_has_arrived(aligning):
    """Nav2 arriving at the source starts the fine positioning."""
    fsm, io, _ = aligning
    fsm.submit('FETCH_BOX', 'bottle')
    assert io.goals[-1][2:4] == ('WAYPOINT', 'box')
    finish(fsm, io)
    assert io.goals[-1] == ('align', 'align_002', 'box', 60.0)
    assert fsm.state == 'ALIGNING'
    assert fsm.step == 'go_to_source'
    assert fsm.status()['active_command_id'] == 'align_002'
    finish(fsm, io)
    assert io.goals[-1][:3] == ('arm', 'arm_003', 'PICK_TO_TRAY')
    assert fsm.state == 'MANIPULATING'


def test_align_only_at_the_listed_waypoints(aligning):
    """Other drives (to the user, home, the switch) are not followed."""
    fsm, io, _ = aligning
    fsm.submit('FETCH_TABLE', 'cup')
    finish(fsm, io)               # table
    finish(fsm, io)               # align
    finish(fsm, io)               # pick
    assert io.goals[-1][2:4] == ('WAYPOINT', 'user_delivery')
    finish(fsm, io)
    fsm.control('', 'CONFIRM')
    finish(fsm, io)               # home
    assert [goal[0] for goal in io.goals].count('align') == 1
    assert io.states() == [
        'NAVIGATING', 'ALIGNING', 'MANIPULATING', 'NAVIGATING', 'WAIT_TAKE',
        'RETURNING', 'COMPLETED', 'IDLE',
    ]


def test_no_align_unless_configured(setup):
    """With no align waypoints the arm follows the drive directly."""
    fsm, io, _ = setup
    fsm.submit('FETCH_BOX', 'bottle')
    finish(fsm, io)
    assert io.goals[-1][0] == 'arm'


def test_failed_drive_is_not_followed_by_an_align(aligning):
    """Only a drive that succeeded is fine-positioned."""
    fsm, io, _ = aligning
    fsm.submit('FETCH_BOX', 'bottle')
    finish(fsm, io, success=False, error='ABORTED')
    assert (fsm.state, fsm.error) == ('FAILED', 'ABORTED')
    assert len(io.goals) == 1


def test_align_failure_fails_the_task(aligning):
    """The arm is not started on an object the base could not reach."""
    fsm, io, _ = aligning
    fsm.submit('FETCH_BOX', 'bottle')
    finish(fsm, io)
    finish(fsm, io, success=False, error='OBJECT_LOST')
    assert (fsm.state, fsm.error) == ('FAILED', 'OBJECT_LOST')
    assert io.goals[-1][0] == 'align'


def test_align_waits_for_its_server(aligning):
    """A missing approach server is given a moment to come up."""
    fsm, io, clock = aligning
    io.align_up = False
    fsm.submit('FETCH_BOX', 'bottle')
    finish(fsm, io)
    assert fsm.state == 'ALIGNING'
    assert len(io.goals) == 1
    clock.now += 1.0
    io.align_up = True
    fsm.tick()
    assert io.goals[-1][0] == 'align'


def test_align_fails_when_its_server_stays_away(aligning):
    """Without the approach server the task stops before the arm."""
    fsm, io, clock = aligning
    io.align_up = False
    fsm.submit('FETCH_BOX', 'bottle')
    finish(fsm, io)
    clock.now += 3.0
    fsm.tick()
    assert (fsm.state, fsm.error) == ('FAILED', 'ALIGN_SERVER_UNAVAILABLE')


def test_align_can_be_canceled_and_times_out(aligning):
    """CANCEL and the timeout stop the fine positioning like any step."""
    fsm, io, clock = aligning
    fsm.submit('FETCH_BOX', 'bottle')
    finish(fsm, io)
    assert fsm.control('', 'CANCEL') == (True, 'ALIGNING', '')
    assert io.cancels == 1
    finish(fsm, io, success=False, error='CANCELED')
    assert fsm.state == 'IDLE'

    fsm.submit('FETCH_BOX', 'bottle')
    finish(fsm, io)
    clock.now += 60.0 + 5.0
    fsm.tick()
    assert io.cancels == 2
    finish(fsm, io, success=False, error='CANCELED')
    assert (fsm.state, fsm.error) == ('FAILED', 'TIMEOUT')


def test_breakpoint_after_the_drive_comes_after_its_align(aligning):
    """The step is only done, and paused after, once aligned."""
    fsm, io, _ = aligning
    fsm.config.debug_pause_after = ('go_to_source',)
    fsm.submit('FETCH_BOX', 'bottle')
    finish(fsm, io)
    assert fsm.state == 'ALIGNING'
    finish(fsm, io)
    assert fsm.state == 'PAUSED'
    assert fsm.control('', 'CONTINUE') == (True, 'MANIPULATING', '')


def test_skip_arm_without_hardware_preserves_navigation_and_handover():
    io = FakeIo()
    io.arm_up = False
    fsm = TaskFsm(io, FsmConfig(require_robot_state=True, use_arm=False),
                  FakeClock())
    assert fsm.submit('FETCH_TABLE', 'vial')[0]
    assert io.goals[-1][3] == 'table'
    finish(fsm, io)
    assert io.goals[-1][0] == 'nav'
    finish(fsm, io)
    finish(fsm, io)
    assert fsm.state == 'WAIT_TAKE'
    assert fsm.control('', 'CONFIRM')[0]
    assert io.goals[-1][3] == 'home'
    finish(fsm, io)
    assert all(goal[0] == 'nav' for goal in io.goals)
    assert ('step_skipped', {'step': 'pick', 'reason': 'ARM_DISABLED'}) in io.events
# ---- backing off after the arm ----------------------------------------


@pytest.fixture
def backing():
    """Return a state machine that backs off 0.3 m after the arm."""
    io, clock = FakeIo(), FakeClock()
    return TaskFsm(io, FsmConfig(back_off_m=0.3), clock), io, clock


def test_fetch_backs_off_after_the_pick_before_driving_on(backing):
    """The base leaves the object straight back, then drives to the user."""
    fsm, io, _ = backing
    fsm.submit('FETCH_BOX', 'cup')
    finish(fsm, io)               # box
    finish(fsm, io)               # pick
    assert io.goals[-1][2:5] == ('BACK', '', 0.3)
    assert fsm.state == 'NAVIGATING'
    assert fsm.status()['step'] == 'back_off'
    finish(fsm, io)               # back off
    assert io.goals[-1][2:4] == ('WAYPOINT', 'user_delivery')


@pytest.mark.parametrize('task, before', [
    ('TURN_OFF_LIGHT', 2),        # switch, switch_off
    ('THROW_TRASH', 4),           # user, wait_load, bin, drop
])
def test_every_arm_operation_is_followed_by_a_back_off(backing, task, before):
    fsm, io, _ = backing
    fsm.submit(task)
    for _ in range(before):
        if fsm.state == 'WAIT_LOAD':
            fsm.control('', 'CONFIRM')
        else:
            finish(fsm, io)
    assert io.goals[-1][2] == 'BACK'
    finish(fsm, io)
    assert io.goals[-1][2:4] == ('WAYPOINT', 'home')


def test_a_failed_back_off_fails_the_task(backing):
    fsm, io, _ = backing
    fsm.submit('TURN_OFF_LIGHT')
    finish(fsm, io)               # switch
    finish(fsm, io)               # switch_off
    finish(fsm, io, False, 'NO_ODOMETRY')
    assert fsm.state == 'FAILED'


def test_no_back_off_when_the_distance_is_zero(setup):
    fsm, io, _ = setup            # back_off_m=0
    fsm.submit('FETCH_BOX', 'cup')
    finish(fsm, io)               # box
    finish(fsm, io)               # pick
    assert io.goals[-1][2:4] == ('WAYPOINT', 'user_delivery')


# ---- the arm wakes on the way and sleeps afterwards ----------------------

def test_arm_prepares_while_driving_to_its_operation(setup):
    """The drive to the switch wakes the arm; after its operation it sleeps."""
    fsm, io, _ = setup
    fsm.submit('TURN_OFF_LIGHT')
    assert io.goals[-1][2:4] == ('WAYPOINT', 'light_switch')
    assert io.arm_calls == [('prepare', 'TURN_OFF_LIGHT')]
    finish(fsm, io)
    assert fsm.state == 'MANIPULATING'
    finish(fsm, io)
    # The last arm operation of the task is done: back to sleep at once,
    # not after the drive home.
    assert io.arm_calls[-1] == ('sleep',)
    assert fsm.state == 'RETURNING'
    finish(fsm, io)
    assert io.arm_calls == [('prepare', 'TURN_OFF_LIGHT'), ('sleep',)]


def test_only_the_drive_to_the_arm_prepares_it(setup):
    """THROW_TRASH: the drive to the user does not, the one to the bin does."""
    fsm, io, _ = setup
    fsm.submit('THROW_TRASH')
    assert io.goals[-1][2:4] == ('WAYPOINT', 'user_delivery')
    assert io.arm_calls == []
    finish(fsm, io)
    fsm.control('', 'CONFIRM')
    assert io.goals[-1][2:4] == ('WAYPOINT', 'rubbish_bin')
    assert io.arm_calls == [('prepare', 'DROP_TRASH')]
    assert io.prepare_targets == ['rubbish_bin']


def test_a_task_that_woke_the_arm_puts_it_to_sleep_however_it_ends(setup):
    """Canceled on the way, or failed: the arm goes back to sleep."""
    fsm, io, _ = setup
    fsm.submit('TURN_OFF_LIGHT')
    fsm.control('', 'CANCEL')
    finish(fsm, io)
    assert fsm.state == 'IDLE'
    assert io.arm_calls == [('prepare', 'TURN_OFF_LIGHT'), ('sleep',)]
    io.arm_calls.clear()
    fsm.submit('TURN_OFF_LIGHT')
    finish(fsm, io, success=False, error='NAV_FAILED')
    assert fsm.state == 'FAILED'
    assert io.arm_calls == [('prepare', 'TURN_OFF_LIGHT'), ('sleep',)]


def test_preparing_the_arm_can_be_switched_off():
    """prepare_arm false (or no arm): the goal on arrival loads by itself."""
    for config in (FsmConfig(back_off_m=0.0, prepare_arm=False),
                   FsmConfig(back_off_m=0.0, use_arm=False)):
        io = FakeIo()
        fsm = TaskFsm(io, config, FakeClock())
        fsm.submit('TURN_OFF_LIGHT')
        finish(fsm, io)
        if config.use_arm:
            assert io.goals[-1][0] == 'arm'
            finish(fsm, io)
        finish(fsm, io)
        assert fsm.state == 'IDLE'
        # The arm goal woke it, so it is still put to sleep after it.
        assert io.arm_calls == ([('sleep',)] if config.use_arm else [])


def test_a_task_whose_arm_steps_have_no_model_is_refused():
    from mlkdrg_control.task_fsm import FsmConfig, TaskFsm
    io = FakeIo()
    asked = []
    io.arm_model_problem = lambda operations: asked.append(operations) or 'NO_ARM_MODEL'
    fsm = TaskFsm(io, FsmConfig(), clock=FakeClock())
    accepted, task_id, error = fsm.submit('THROW_TRASH')
    assert (accepted, error) == (False, 'NO_ARM_MODEL') and asked
    assert fsm.state == 'IDLE' and not io.goals          # the base never set off
    io.arm_model_problem = lambda operations: ''
    assert fsm.submit('THROW_TRASH')[0]


def test_without_the_arm_the_models_are_not_checked():
    from mlkdrg_control.task_fsm import FsmConfig, TaskFsm
    io = FakeIo()
    io.arm_model_problem = lambda operations: 'NO_ARM_MODEL'
    fsm = TaskFsm(io, FsmConfig(use_arm=False), clock=FakeClock())
    assert fsm.submit('THROW_TRASH')[0]
