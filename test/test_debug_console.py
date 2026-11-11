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


def waiting_console(state='IDLE', nodes=('voice_node',)):
    """Return a stand-in console in ``state`` that records what it does."""
    import threading

    console = SimpleNamespace(
        lock=threading.Lock(), pending=None, nodes=set(nodes),
        status=SimpleNamespace(state=state) if state else None,
        submitted=[], notes=[], controls=[],
        set_debug=lambda pause_after, start_at: '',
    )
    console._submit_later = console.submitted.append
    console._note = lambda level, text: console.notes.append((level, text))
    console._event = lambda level, source, text: console.notes.append(
        (level, text)
    )
    console._call = lambda client, request: console.controls.append(
        request.operation
    ) or SimpleNamespace(success=True, error='')
    console.control_client = None
    return console


def status(console, state):
    console.status = SimpleNamespace(state=state)
    DebugConsole._on_status(console, console.status)


def test_start_waits_for_the_wake_word_and_never_wakes_the_robot():
    """Start only remembers the task: nothing is sent until a real wake."""
    console = waiting_console()
    reply = DebugConsole.start(console, {'task_type': 'TURN_OFF_LIGHT'})
    assert reply == {'ok': True}
    assert console.pending['task_type'] == 'TURN_OFF_LIGHT'
    assert console.submitted == []
    assert not hasattr(DebugConsole, 'wake_client')
    # Idle status messages while waiting do not drop the task.
    status(console, 'IDLE')
    assert console.pending is not None


def test_task_is_submitted_after_a_real_wake():
    """Wake word, turn, breakpoint, then LISTENING: the task goes in."""
    console = waiting_console()
    DebugConsole.start(console, {'task_type': 'THROW_TRASH'})
    for state in ('TURNING_TO_USER', 'PAUSED'):
        status(console, state)
        assert console.submitted == []
    status(console, 'LISTENING')
    assert [task['task_type'] for task in console.submitted] == [
        'THROW_TRASH'
    ]
    assert console.pending is None


def test_interaction_that_ends_early_drops_the_task():
    """Woken, then back to IDLE without listening: nothing is submitted."""
    console = waiting_console()
    DebugConsole.start(console, {'task_type': 'THROW_TRASH'})
    status(console, 'TURNING_TO_USER')
    status(console, 'IDLE')
    assert console.pending is None and console.submitted == []


def test_start_while_listening_submits_at_once():
    """The user already woke the robot by voice."""
    console = waiting_console('LISTENING')
    assert DebugConsole.start(console, {'task_type': 'THROW_TRASH'})['ok']
    assert len(console.submitted) == 1 and console.pending is None


def test_start_is_refused_while_busy_or_offline():
    """No task is remembered unless the robot is idle."""
    for state, error in (('NAVIGATING', 'BUSY'),
                         ('', 'TASK_MANAGER_UNAVAILABLE')):
        console = waiting_console(state)
        reply = DebugConsole.start(console, {'task_type': 'THROW_TRASH'})
        assert reply == {'ok': False, 'error': error}
        assert console.pending is None


def test_start_warns_when_the_voice_node_is_not_running():
    """Without the voice node no wake word can arrive."""
    console = waiting_console(nodes=())
    DebugConsole.start(console, {'task_type': 'THROW_TRASH'})
    assert any(level == 'WARN' for level, _ in console.notes)


def test_cancel_while_waiting_only_stops_waiting():
    """Nothing runs yet, so no CANCEL reaches the Task Manager."""
    console = waiting_console()
    DebugConsole.start(console, {'task_type': 'THROW_TRASH'})
    assert DebugConsole.control(console, {'operation': 'CANCEL'})['ok']
    assert console.pending is None and console.controls == []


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
