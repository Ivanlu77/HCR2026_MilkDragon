"""Tests for the parts of the debug console that need no ROS graph."""

import math
import threading
import time
from types import SimpleNamespace

from mlkdrg_control.debug_console import (
    DebugConsole,
    DRIVE_HOLD_S,
    DRIVE_MAX_ANGULAR,
    DRIVE_MAX_LINEAR,
    drive_velocity,
    find_usb,
    flows,
    local_addresses,
    nav_speed_percent,
    NAV_SPEED_MAX_PERCENT,
    NAV_SPEED_MIN_PERCENT,
    STEP_NEEDS,
)
from mlkdrg_control.task_fsm import TASK_FLOWS
import pytest


def test_flows_list_every_step_with_what_it_needs():
    """The page gets each task's steps in order, after the interaction."""
    table = flows()
    assert [s['name'] for s in table['interaction']] == [
        'turn_to_user', 'listen',
    ]
    for task, steps in TASK_FLOWS.items():
        assert [s['name'] for s in table['tasks'][task]] == [
            name for _, _, name in steps
        ]
        for step in table['tasks'][task]:
            assert step['needs'] == STEP_NEEDS[step['kind']]


def test_find_usb_matches_vendor_and_optional_product():
    """A product of None matches any product of that vendor."""
    devices = [
        {'idVendor': '2886', 'idProduct': '001a'},
        {'idVendor': '03e7', 'idProduct': '2485'},
    ]
    assert find_usb(devices, '03e7')['idProduct'] == '2485'
    assert find_usb(devices, '2886', '001a') is devices[0]
    assert find_usb(devices, '2886', '0018') is None


def test_local_addresses_reads_interface_and_address():
    """Each global IPv4 address is returned with its interface."""
    text = (
        '2: wlp2s0    inet 10.80.129.35/24 brd 10.80.129.255 scope global '
        'dynamic wlp2s0\\       valid_lft 3530sec preferred_lft 3530sec\n'
        '3: zt0    inet 10.215.255.119/24 scope global zt0\n'
    )
    assert local_addresses(text) == [
        ('wlp2s0', '10.80.129.35'), ('zt0', '10.215.255.119'),
    ]


def compass(report, running=True, topic=('ok', '50 Hz')):
    """Return what the console says about the compass in this situation."""
    console = SimpleNamespace(
        nodes={'phone_compass'} if running else set(),
        compass=None if report is None else (100.0, report),
        _owned=lambda key: False,
        _topic=lambda name, now: topic,
    )
    return DebugConsole.compass_state(console, 100.5)


def report(**changes):
    """Return a status as the compass node publishes it."""
    status = {
        'port': 5005, 'phone_ip': '', 'sender': '10.0.0.7',
        'ignored_sender': None, 'packet_age_s': 0.02, 'used_age_s': 0.02,
        'field_ut': 48.0, 'bearing_deg': 123.4,
    }
    status.update(changes)
    return status


def test_compass_off_when_nothing_runs():
    """No node and no data: the switch shows off."""
    state = compass(None, running=False, topic=('off', ''))
    assert (state['status'], state['connected']) == ('off', False)


def test_compass_connected_names_the_phone():
    """Fresh, used packets: connected, with the phone's address."""
    state = compass(report())
    assert (state['status'], state['connected']) == ('ok', True)
    assert state['phone'] == '10.0.0.7'
    assert '123' in state['detail']


def test_compass_running_without_a_phone_is_not_connected():
    """The node alone is not a connection."""
    state = compass(
        report(sender=None, packet_age_s=None, used_age_s=None,
               field_ut=None, bearing_deg=None),
        topic=('off', ''),
    )
    assert (state['status'], state['connected']) == ('warn', False)


def test_compass_packets_stopped():
    """A phone that went quiet is no longer connected."""
    state = compass(report(packet_age_s=8.0, used_age_s=8.0),
                    topic=('error', ''))
    assert (state['status'], state['connected']) == ('warn', False)


def test_compass_disturbed_is_connected_but_flagged():
    """Packets arrive but are rejected: connected, with a warning."""
    state = compass(report(used_age_s=None), topic=('off', ''))
    assert (state['status'], state['connected']) == ('warn', True)


def waiting_console(state='IDLE', nodes=('voice_node',), arm_error='',
                    localized=True, simulated=False):
    """Return a stand-in console in ``state`` that records what it does."""
    import threading

    console = SimpleNamespace(
        lock=threading.Lock(), nodes=set(nodes),
        status=SimpleNamespace(state=state) if state else None,
        notes=[], controls=[], debug=[], understanding=[],
        control_client=None,
        localized_at=100.0 if localized else None,
        remote={('move_to_server', 'simulate_navigation'): simulated},
    )
    console.set_debug = lambda pause_after, start_at: console.debug.append(
        (pause_after, start_at)
    ) or ''
    console.set_understanding = lambda *how: console.understanding.append(
        how
    ) or ''
    console._note = lambda level, text: console.notes.append((level, text))
    console._call = lambda client, request: console.controls.append(
        request.operation
    ) or SimpleNamespace(success=not arm_error, error=arm_error)
    return console


def test_start_arms_the_wake_word_and_never_wakes_the_robot():
    """Start sends ARM and the chosen task; the robot is not woken."""
    console = waiting_console()
    reply = DebugConsole.start(console, {
        'understand': 'preset', 'task_type': 'FETCH_BOX',
        'object_name': 'cup', 'pause_after': ['pick'],
        'start_at': 'pick',
    })
    assert reply == {'ok': True}
    assert console.controls == ['ARM']
    assert console.debug == [(['pick'], 'pick')]
    assert console.understanding == [('preset', 'FETCH_BOX', 'cup')]
    assert not hasattr(DebugConsole, 'wake_client')
    assert not hasattr(DebugConsole, '_submit_later')


def test_start_with_the_llm_leaves_the_task_to_the_voice_node():
    """No task and no start step are sent: the LLM chooses the task."""
    console = waiting_console()
    reply = DebugConsole.start(console, {
        'understand': 'llm', 'task_type': 'FETCH_BOX',
        'object_name': 'cup', 'start_at': 'pick',
    })
    assert reply == {'ok': True}
    assert console.debug == [([], '')]
    assert console.understanding == [('llm', '', '')]
    assert console.controls == ['ARM']

def test_legacy_manual_start_uses_spoken_keywords():
    console = waiting_console()
    reply = DebugConsole.start(console, {
        'understand': 'manual', 'task_type': 'FETCH_BOX',
    })
    assert reply == {'ok': True}
    assert console.understanding == [('llm', '', '')]



def test_start_by_hand_needs_one_of_the_tasks():
    console = waiting_console()
    reply = DebugConsole.start(console, {'understand': 'preset'})
    assert reply == {'ok': False, 'error': 'INVALID_TASK'}
    reply = DebugConsole.start(console, {'understand': 'guess'})
    assert reply == {'ok': False, 'error': 'INVALID_MODE'}
    assert console.controls == []


def test_start_is_refused_while_busy_or_offline():
    for state, error in (('NAVIGATING', 'BUSY'), ('LISTENING', 'BUSY'),
                         ('WAIT_WAKE', 'BUSY'),
                         ('FAILED', 'FAILED_NEEDS_RESET'),
                         ('', 'TASK_MANAGER_UNAVAILABLE')):
        console = waiting_console(state)
        reply = DebugConsole.start(console, {'task_type': 'FETCH_BOX'})
        assert reply == {'ok': False, 'error': error}
        assert console.controls == []


def test_start_needs_the_voice_node():
    """Without it nothing hears the wake word or submits the task."""
    console = waiting_console(nodes=())
    reply = DebugConsole.start(console, {'task_type': 'FETCH_BOX'})
    assert reply == {'ok': False, 'error': 'VOICE_NODE_UNAVAILABLE'}
    assert console.controls == []


def test_start_waits_until_the_robot_is_localized():
    """Localize first, then call: Start is refused until the map matched."""
    console = waiting_console(localized=False)
    reply = DebugConsole.start(console, {'task_type': 'FETCH_BOX'})
    assert reply == {'ok': False, 'error': 'NOT_LOCALIZED_YET'}
    assert console.controls == []
    # Simulated navigation needs no map; force skips the check.
    for console, body in (
            (waiting_console(localized=False, simulated=True), {}),
            (waiting_console(localized=False), {'force': True})):
        reply = DebugConsole.start(console, {'task_type': 'FETCH_BOX', **body})
        assert reply == {'ok': True}


def test_start_reports_what_the_task_manager_refuses():
    console = waiting_console(arm_error='BUSY')
    reply = DebugConsole.start(console, {'task_type': 'FETCH_BOX'})
    assert reply == {'ok': False, 'error': 'BUSY'}


def test_cancel_goes_to_the_task_manager():
    """Also while waiting for the wake word: that is a state there."""
    console = waiting_console('WAIT_WAKE')
    assert DebugConsole.control(console, {'operation': 'CANCEL'})['ok']
    assert console.controls == ['CANCEL']


def test_voice_lines_show_what_was_heard_and_what_it_became():
    """The page keeps the latest wake, words, meaning and result together."""
    from mlkdrg_control.debug_console import note_voice

    latest = {}
    for line in (
        'Wake word "MilkDragon": voice from +30 deg (confidence 0.90). '
        'turning to the voice, robot is TURNING_TO_USER',
        'Heard: "Yeah."',
        'Understood as: not a command [by rules]',
        'Result: asking the user to say it again',
        'Heard: "Turn off the light."',
    ):
        note_voice(latest, line)
    # The new sentence dropped the old meaning and result.
    assert latest['heard'] == 'Heard: "Turn off the light."'
    assert 'understood' not in latest and 'result' not in latest
    note_voice(latest, 'Understood as: task TURN_OFF_LIGHT [by rules]')
    note_voice(latest, 'Result: accepted as task_002')
    assert latest['understood'] == 'task TURN_OFF_LIGHT [by rules]'
    assert latest['result'] == 'accepted as task_002'
    note_voice(latest, 'Turn of +30 deg towards the voice finished in 1.0 s')
    assert len(latest) == 4
    note_voice(latest, 'Wake word "hey_nailong": no reliable direction. '
                       'not turning, robot is LISTENING')
    assert list(latest) == ['wake']


def test_drive_velocity_scales_keys_and_caps_the_speed():
    """Keys become velocities; no request can exceed the caps."""
    assert drive_velocity({'x': 1, 'linear': 0.1}) == (0.1, 0.0, 0.0)
    assert drive_velocity({'y': -1, 'turn': 1, 'linear': 0.1,
                           'angular': 0.5}) == (0.0, -0.1, 0.5)
    vx, vy, wz = drive_velocity({'x': 1, 'y': 1, 'linear': 0.2})
    assert math.isclose(math.hypot(vx, vy), 0.2) and wz == 0.0
    assert drive_velocity({'x': 9, 'turn': -9, 'linear': 9, 'angular': 9}) \
        == (DRIVE_MAX_LINEAR, 0.0, -DRIVE_MAX_ANGULAR)
    for bad in ({'x': 'fast'}, {'x': float('nan')}, {'linear': None},
                {'turn': True}):
        with pytest.raises(ValueError):
            drive_velocity(bad)


class FakePublisher:
    """Stands in for a ROS publisher with a number of subscribers."""

    def __init__(self, subscribers):
        self.subscribers = subscribers
        self.sent = []

    def get_subscription_count(self):
        return self.subscribers

    def publish(self, message):
        self.sent.append(
            (message.linear.x, message.linear.y, message.angular.z)
        )


def driving_console(mux_subscribers=0):
    """Return a console stand-in that can only drive."""
    console = SimpleNamespace(
        lock=threading.Lock(), driving=None,
        drive_direct=FakePublisher(1),
        drive_mux=FakePublisher(mux_subscribers),
    )
    for name in ('_drive_output', 'drive', '_drive_tick', 'stop_driving'):
        setattr(console, name,
                getattr(DebugConsole, name).__get__(console))
    return console


def test_drive_stops_once_when_the_keys_are_released():
    """Held keys are published every tick; a release sends one stop."""
    console = driving_console()
    console._drive_tick()
    assert console.drive_direct.sent == []      # silent until asked
    reply = console.drive({'x': 1, 'linear': 0.1})
    assert reply == {'ok': True, 'topic': '/cmd_vel', 'listening': True}
    console._drive_tick()
    console.drive({})
    console._drive_tick()
    console._drive_tick()
    assert console.drive_direct.sent == [(0.1, 0.0, 0.0), (0.0, 0.0, 0.0)]


def test_drive_stops_when_the_page_goes_silent(monkeypatch):
    """A command that is not repeated ends after DRIVE_HOLD_S."""
    console = driving_console()
    clock = [100.0]
    monkeypatch.setattr(time, 'monotonic', lambda: clock[0])
    console.drive({'turn': -1, 'angular': 0.5})
    clock[0] += DRIVE_HOLD_S / 2
    console._drive_tick()
    clock[0] += DRIVE_HOLD_S
    console._drive_tick()
    console._drive_tick()
    assert console.drive_direct.sent == [(0.0, 0.0, -0.5), (0.0, 0.0, 0.0)]


def test_drive_goes_through_twist_mux_when_it_runs():
    """With navigation up, the page drives as the keyboard does."""
    console = driving_console(mux_subscribers=1)
    assert console.drive({'y': 1})['topic'] == '/cmd_vel_teleop'
    console._drive_tick()
    assert console.drive_mux.sent and not console.drive_direct.sent
    assert not console.drive({'x': 'fast'})['ok']


def stop_console(state='NAVIGATING', safety_stop=True):
    sent = []
    console = SimpleNamespace(
        nodes={'safety_stop'} if safety_stop else set(),
        stop_pub=SimpleNamespace(publish=lambda m: sent.append(('stop', m))),
        estop_pub=SimpleNamespace(
            publish=lambda m: sent.append(('estop', m.data))),
        control_client=SimpleNamespace(
            service_is_ready=lambda: True,
            call_async=lambda r: sent.append(('control', r.operation))),
        stop_driving=lambda: sent.append(('stop_driving',)),
        go=lambda body: sent.append(('go', body)),
        arm_run=lambda body: sent.append(('arm_run', body)),
        approach_pub=SimpleNamespace(
            publish=lambda m: sent.append(('approach', m.data))),
        tools=SimpleNamespace(stop=lambda: sent.append(('tools',))),
        _task_running=lambda: state not in ('', 'IDLE'),
        _note=lambda *_: None,
        sent=sent,
    )
    console._stop_own_motion = (
        lambda: DebugConsole._stop_own_motion(console))
    return console


def test_stop_goes_to_the_safety_stop_and_ends_the_page_s_own_drives():
    console = stop_console()
    reply = DebugConsole.stop(console, {})
    assert reply == {'ok': True, 'handled_by_safety_stop': True}
    time.sleep(0.05)     # the tool is stopped from its own thread
    kinds = [entry[0] for entry in console.sent]
    assert kinds == ['stop', 'stop_driving', 'go', 'arm_run', 'approach',
                     'tools']
    assert ('go', {'stop': True}) in console.sent
    assert ('arm_run', {'stop': True}) in console.sent
    # The fine positioning is switched off, never on.
    assert ('approach', False) in console.sent
    # safety_stop cancels the task itself: it is not cancelled twice.
    assert 'control' not in kinds


def test_stop_cancels_the_task_itself_when_no_safety_stop_runs():
    console = stop_console(safety_stop=False)
    reply = DebugConsole.stop(console, {})
    assert reply == {'ok': True, 'handled_by_safety_stop': False}
    assert ('control', 'CANCEL') in console.sent
    idle = stop_console(state='IDLE', safety_stop=False)
    DebugConsole.stop(idle, {})
    assert ('control', 'CANCEL') not in idle.sent


def test_emergency_stop_latches_and_releases():
    console = stop_console()
    DebugConsole.emergency_stop(console, {})
    assert console.sent[0] == ('estop', True)
    assert ('stop_driving',) in console.sent
    released = stop_console()
    DebugConsole.emergency_stop(released, {'on': False})
    # Releasing sends nothing else: it must not look like a stop.
    assert released.sent == [('estop', False)]


def test_robot_observations_count_only_what_is_valid_and_fresh():
    message = SimpleNamespace(
        tray_state='LOADED',
        base_stopped=True, base_stopped_valid=True,
        arms_stowed=False, arms_stowed_valid=True,
        safety_ok=True, safety_ok_valid=False,
    )
    console = SimpleNamespace(
        robot_state=message, _topic=lambda topic, now: ('ok', '10 Hz'))
    assert DebugConsole.robot_observations(console) == {
        'tray': 'LOADED', 'base_stopped': True, 'arms_stowed': False,
        'safety_ok': None,
    }
    console._topic = lambda topic, now: ('error', 'no data for 3 s')
    assert DebugConsole.robot_observations(console) is None
    console.robot_state = None
    assert DebugConsole.robot_observations(console) is None


def teach_console(tmp_path, joints=(1.0, 2.0, 3.0, 4.0, 5.0, 60.0)):
    path = tmp_path / 'motions.yaml'
    console = SimpleNamespace(
        get_parameter=lambda name: SimpleNamespace(value=str(path)),
        arm_state=lambda: {'joints': None if joints is None
                           else list(joints)},
        prereq=(1.0, 'old'), _note=lambda *_: None, path=path,
    )
    return console


def test_teaching_saves_the_measured_pose_like_arm_teach(tmp_path):
    from mlkdrg_control import arm_motions
    console = teach_console(tmp_path)
    assert DebugConsole.arm_teach(console, {'what': 'stow'})['ok']
    for _ in range(2):
        assert DebugConsole.arm_teach(
            console, {'what': 'add', 'operation': 'PICK_TO_TRAY'})['ok']
    assert DebugConsole.arm_teach(
        console, {'what': 'undo', 'operation': 'PICK_TO_TRAY'})['ok']
    motions = arm_motions.load(console.path)
    assert motions['stow'] == [1.0, 2.0, 3.0, 4.0, 5.0, 60.0]
    assert len(motions['operations']['PICK_TO_TRAY']) == 1
    # What the page shows is read again after a change.
    assert console.prereq == (0.0, None)
    assert DebugConsole.arm_teach(
        console, {'what': 'clear', 'operation': 'PICK_TO_TRAY'})['ok']
    assert arm_motions.load(console.path)['operations']['PICK_TO_TRAY'] == []


def test_teaching_refuses_what_it_cannot_save(tmp_path):
    silent = teach_console(tmp_path, joints=None)
    assert DebugConsole.arm_teach(silent, {'what': 'stow'}) == {
        'ok': False, 'error': 'NO_JOINT_STATES'}
    assert not silent.path.exists()
    console = teach_console(tmp_path)
    assert DebugConsole.arm_teach(
        console, {'what': 'add', 'operation': 'DANCE'})['error'] == (
        'UNKNOWN_OPERATION')
    assert DebugConsole.arm_teach(
        console, {'what': 'forget'})['error'] == 'UNKNOWN_TEACH_COMMAND'


def test_nav_speed_is_a_bounded_percentage():
    """The page's navigation speed is clamped and must be a number."""
    assert nav_speed_percent({'percent': 60}) == 60.0
    assert nav_speed_percent({'percent': 0}) == NAV_SPEED_MIN_PERCENT
    assert nav_speed_percent({'percent': 250}) == NAV_SPEED_MAX_PERCENT
    for bad in ({}, {'percent': 'fast'}, {'percent': True},
                {'percent': float('nan')}):
        with pytest.raises(ValueError):
            nav_speed_percent(bad)


def test_simulated_arm_needs_no_taught_motions():
    """With sim_robot, untaught arm poses are not listed as missing."""
    from types import SimpleNamespace
    gaps = {'FETCH_BOX': [('stow', ''), ('motion', 'PICK_TO_TRAY'),
                          ('reference', 'home')]}
    value = {'arm': {}, 'slots': [], 'gaps': gaps}
    console = SimpleNamespace(nodes={'task_manager'}, remote={})
    strip = DebugConsole._without_arm_gaps.__get__(console)
    assert strip(value) is value
    console.nodes.add('sim_robot')
    assert strip(value)['gaps'] == {'FETCH_BOX': [('reference', 'home')]}
    console.nodes.remove('sim_robot')
    console.remote['task_manager', 'use_arm'] = False
    assert strip(value)['gaps'] == {'FETCH_BOX': [('reference', 'home')]}
    assert value['gaps'] == gaps    # the cached value is left alone


def test_flows_tell_where_a_fetch_from_a_table_can_go():
    """FETCH_TABLE's source step can drive to the table looked at."""
    where = flows()['locations']['FETCH_TABLE']
    assert where['step'] == 'go_to_source'
    assert where['waypoints']['left'] == 'table_left'
    assert where['waypoints']['middle'] == 'table'


def test_gaze_and_table_lines_belong_to_the_command_just_heard():
    """A new command drops the previous gaze and table lines."""
    from mlkdrg_control.debug_console import note_voice
    latest = {}
    note_voice(latest, 'Heard: "bring me that"')
    note_voice(latest, 'Gaze: left (70% of 20 frames)')
    note_voice(latest, 'Table: left | gaze')
    assert latest['gaze'] == 'left (70% of 20 frames)'
    assert latest['table'] == 'left | gaze'
    note_voice(latest, 'Heard: "turn off the light"')
    assert 'gaze' not in latest and 'table' not in latest
    note_voice(latest, 'Gaze unavailable: /gaze/decide is not available')
    assert latest['gaze'].startswith('Gaze unavailable')


def _gaze_console(nodes, report=None, use_gaze=None):
    console = SimpleNamespace(
        nodes=set(nodes), children={}, lock=threading.Lock(),
        gaze=None if report is None else (time.monotonic(), report),
        remote={('voice_node', 'use_gaze'): use_gaze})
    console._owned = DebugConsole._owned.__get__(console)
    return DebugConsole.gaze_state.__get__(console)(time.monotonic())


def test_gaze_state_says_whether_the_camera_is_lent():
    """Off, starting, watching, and a voice node that does not ask."""
    assert _gaze_console([])['status'] == 'off'
    assert _gaze_console(['gaze_node'])['detail'].startswith('starting')
    watching = _gaze_console(
        ['gaze_node', 'voice_node'],
        {'session': 'running', 'table': 'right', 'page': 'http://x:8091'},
        use_gaze=True)
    assert watching['status'] == 'ok'
    assert watching['table'] == 'right'
    assert 'lent to gaze' in watching['detail']
    unused = _gaze_console(['gaze_node', 'voice_node'],
                           {'session': 'idle'}, use_gaze=False)
    assert unused['status'] == 'warn'
    broken = _gaze_console(['gaze_node'], {'session': 'error'})
    assert broken['status'] == 'error'
    exited = _gaze_console(['gaze_node'], {'session': 'idle',
                                           'problem': 'gaze.py exited (1)'})
    assert exited['status'] == 'error'
    assert 'mediapipe' in exited['hint']


def test_gaze_state_with_its_own_camera():
    """Its own OAK-D: nothing is lent, and a slow link is a warning."""
    always = _gaze_console(
        ['gaze_node', 'voice_node'],
        {'session': 'running', 'mode': 'always', 'usb_speed': 'SUPER'},
        use_gaze=True)
    assert always['status'] == 'ok' and always['mode'] == 'always'
    assert 'lent' not in always['detail'] and always['usb_speed'] == 'SUPER'
    slow = _gaze_console(
        ['gaze_node', 'voice_node'],
        {'session': 'idle', 'mode': 'on_demand',
         'slow_link': 'navigation camera on USB 480 Mbit/s'},
        use_gaze=True)
    assert slow['status'] == 'warn' and 'USB 3' in slow['hint']
    broken = _gaze_console(['gaze_node'], {'session': 'error',
                                           'mode': 'always'})
    assert broken['status'] == 'error' and 'plugged in' in broken['hint']
