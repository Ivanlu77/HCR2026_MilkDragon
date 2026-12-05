"""The wake word chooses what the robot waits for: words or a look."""

import json
import threading
import time
from types import SimpleNamespace

from mlkdrg_control.voice_node import VoiceNode
from std_msgs.msg import String

PARAMS = {'use_gaze': True, 'gaze_wake_words': ['hey_nailong'],
          'look_only': True, 'gaze_hold_s': 15.0, 'gaze_max_s': 28.0,
          'wake_wiggle': False, 'min_doa_confidence': 0.5, 'wake_test': False,
          'fixed_turn_deg': 0.0,
          'gaze_tasks': ['left:TURN_OFF_LIGHT', 'right:THROW_TRASH',
                         'table:FETCH_TABLE', 'box:FETCH_BOX']}


def _node(**params):
    """A VoiceNode stand-in: its methods, fake ROS calls, a call record."""
    values = dict(PARAMS, **params)
    calls, reports, requests = [], [], []
    node = SimpleNamespace(
        expect='command', state='LISTENING', turning=False,
        turn_over=threading.Event(), decision_lock=threading.Lock(),
        listening_since=None, watching_since=None, decided_by_gaze=False,
        interaction=0,
        wake_client='wake', open_client='open', release_client='release',
        submit_client='submit', calls=calls, reports=reports,
        requests=requests,
        wake_pub=SimpleNamespace(publish=lambda message: None))
    node.get_parameter = lambda name: SimpleNamespace(value=values[name])

    def call(client, request, timeout=3.0):
        calls.append(client)
        if client == 'submit':
            requests.append(request)
        if client == 'wake':
            return SimpleNamespace(accepted=True, turning=False,
                                   state='WAIT_WAKE', error='')
        return SimpleNamespace(success=True, message='', accepted=True,
                               task_id='t1', error='')
    node._call = call
    node.report = lambda text, warn=False: reports.append(text)
    node.log = lambda *args, **kwargs: None
    node.log_command = lambda *args, **kwargs: None
    node.say = lambda text: None
    node.control = lambda operation: calls.append(operation)
    for name in ('_on_wake', '_listen_check', '_end_look', '_open_camera',
                 '_release_camera', '_end_listening', '_on_dwell',
                 '_gaze_tasks', '_gaze_command', 'on_event'):
        setattr(node, name, getattr(VoiceNode, name).__get__(node))
    return node


def _wait_for(condition):
    deadline = time.monotonic() + 2.0
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)
    return condition()


def test_milk_dragon_waits_for_words_without_asking_for_the_camera():
    node = _node()
    node._on_wake({'wake_word': 'MilkDragon'}, None)
    assert node.expect == 'command'
    node.listening_since = time.monotonic()
    assert node._listen_check() is None     # listen and transcribe
    time.sleep(0.05)
    assert 'open' not in node.calls


def test_nailong_opens_the_camera_and_waits_for_a_look_only():
    node = _node()
    node._on_wake({'wake_word': 'hey_nailong'}, None)
    assert node.expect == 'look'
    assert _wait_for(lambda: 'open' in node.calls)
    node.listening_since = time.monotonic()
    assert node._listen_check() == 'look'   # no speech-to-text
    # Words are not the command now.
    assert node.on_event('command', text='bring me water',
                         user_direction=None) is None
    assert 'submit' not in node.calls


def test_a_look_decides_only_after_nailong():
    look = json.dumps({'table': 'right', 'held_s': 2.0})
    words = _node()
    words._on_wake({'wake_word': 'MilkDragon'}, None)
    words.listening_since = time.monotonic()
    words._on_dwell(String(data=look))
    assert not words.decided_by_gaze
    gaze = _node()
    gaze._on_wake({'wake_word': 'hey_nailong'}, None)
    gaze.listening_since = time.monotonic()
    gaze._on_dwell(String(data=look))
    assert gaze.decided_by_gaze
    assert _wait_for(lambda: 'submit' in gaze.calls)
    assert gaze._listen_check() == 'stop'


def _look_at(region, **params):
    """Wake with "Hey Nailong", hold a look at region; return the node."""
    node = _node(**params)
    node._on_wake({'wake_word': 'hey_nailong'}, None)
    node.listening_since = time.monotonic()
    node._on_dwell(String(data=json.dumps({'table': region, 'held_s': 2.0})))
    return node


def test_each_region_looked_at_submits_its_task():
    """Light, bin, table and box: a 2 s look submits the region's task."""
    for region, task_type in (('left', 'TURN_OFF_LIGHT'),
                              ('right', 'THROW_TRASH'),
                              ('table', 'FETCH_TABLE'),
                              ('box', 'FETCH_BOX')):
        node = _look_at(region)
        assert _wait_for(lambda: node.requests)
        request = node.requests[0]
        assert request.task_type == task_type and request.location == ''


def test_a_fetch_by_gaze_is_described_and_shown_on_the_console():
    """A fetch needs an object or a description: the look gives one."""
    node = _look_at('box')
    assert _wait_for(lambda: node.requests)
    request = node.requests[0]
    assert request.object_name == ''
    assert request.description == 'chosen by gaze'
    assert 'Table: box | gaze' in node.reports
    light = _look_at('left')
    assert _wait_for(lambda: light.requests)
    assert light.requests[0].description == ''
    assert not any(line.startswith('Table:') for line in light.reports)


def test_gaze_tasks_entries_may_have_spaces():
    """' table : FETCH_TABLE ' is read as table -> FETCH_TABLE."""
    node = _node(gaze_tasks=[' table : FETCH_TABLE ', 'box:NOT_A_TASK'])
    assert node._gaze_tasks() == {'table': 'FETCH_TABLE'}


def test_no_look_in_time_ends_the_listening_and_closes_the_camera():
    node = _node(gaze_hold_s=0.0)
    node._on_wake({'wake_word': 'hey_nailong'}, None)
    node.listening_since = time.monotonic()
    # The time to look starts once the camera is watching.
    assert node._listen_check() == 'look'
    node.watching_since = time.monotonic()
    assert node._listen_check() == 'stop'
    assert _wait_for(lambda: 'LISTEN_END' in node.calls)
    assert 'release' in node.calls
    assert any('No look at a region' in line for line in node.reports)


def test_camera_that_never_opens_ends_the_listening_at_the_limit():
    node = _node(gaze_max_s=0.0)
    node._on_wake({'wake_word': 'hey_nailong'}, None)
    node.listening_since = time.monotonic()
    assert node._listen_check() == 'stop'
    assert _wait_for(lambda: 'LISTEN_END' in node.calls)
    assert any('did not open' in line for line in node.reports)


def test_nailong_without_gaze_falls_back_to_words():
    node = _node(use_gaze=False)
    node._on_wake({'wake_word': 'hey_nailong'}, None)
    assert node.expect == 'command'
    assert any('gaze is off' in line for line in node.reports)


def _gaze_node(own_camera=True, open_on_request=True):
    from mlkdrg_control.gaze_node import GazeNode
    values = {'session_states': ['TURNING_TO_USER', 'LISTENING'],
              'open_on_request': open_on_request}
    done = []
    node = SimpleNamespace(
        own_camera=own_camera, keep_open=False, wanted=False, opened_at=0.0,
        task_state='WAIT_WAKE', session='idle', listen_started=0.0,
        dwell_sent=False, done=done)
    node.get_parameter = lambda name: SimpleNamespace(value=values[name])
    node._acquire = lambda: done.append('open')
    node._release = lambda: done.append('close')
    for name in ('_on_status', '_on_open', '_on_request',
                 '_session_states'):
        setattr(node, name, getattr(GazeNode, name).__get__(node))
    return node


def test_gaze_camera_opens_only_when_asked_and_closes_after_listening():
    from std_srvs.srv import Trigger
    node = _gaze_node()
    status = lambda state: node._on_status(SimpleNamespace(state=state))  # noqa: E731
    status('TURNING_TO_USER')          # a Milk Dragon wake word
    status('LISTENING')
    assert _wait_for(lambda: True) and node.done == []
    status('WAIT_WAKE')
    node._on_open(Trigger.Request(), Trigger.Response())   # Hey Nailong
    assert node.wanted and _wait_for(lambda: node.done == ['open'])
    status('TURNING_TO_USER')
    status('LISTENING')
    status('NAVIGATING')               # the look decided, the task drives
    assert _wait_for(lambda: node.done == ['open', 'close'])
    assert not node.wanted


def test_gaze_camera_opens_on_every_wake_word_and_closes_before_the_task():
    node = _gaze_node(open_on_request=False)

    def status(state):
        node._on_status(SimpleNamespace(state=state))

    status('TURNING_TO_USER')
    assert node.wanted and _wait_for(lambda: node.done == ['open'])
    status('LISTENING')
    status('NAVIGATING')
    assert _wait_for(lambda: node.done == ['open', 'close'])
    assert not node.wanted
    status('LISTENING')                # no turn: opens on LISTENING
    assert _wait_for(lambda: node.done == ['open', 'close', 'open'])
    status('WAIT_WAKE')
    assert _wait_for(lambda: node.done == ['open', 'close', 'open', 'close'])


def test_gaze_node_opens_on_every_wake_word_by_default():
    import inspect
    from mlkdrg_control.gaze_node import GazeNode
    assert "declare('open_on_request', False)" in inspect.getsource(
        GazeNode.__init__)


def test_port_owner_names_what_holds_the_gaze_port():
    import socket

    from mlkdrg_control.gaze_node import port_owner
    with socket.socket() as server:
        server.bind(('127.0.0.1', 0))
        server.listen()
        port = server.getsockname()[1]
        assert port_owner('127.0.0.1', port).startswith('pid ')
    assert port_owner('127.0.0.1', port) == ''


def test_warm_camera_stops_on_a_slow_link():
    from mlkdrg_control import gaze_node as module
    from mlkdrg_control.gaze_node import GazeNode
    started, warnings = [], []
    node = SimpleNamespace(
        warm=True, session='idle', process=None, slow_link='',
        last_pose={'session': 'idle', 'camera': 'open', 'usb_speed': 'SUPER'},
        get_logger=lambda: SimpleNamespace(warning=warnings.append))
    values = {'nav_device': 'NAV'}
    node.get_parameter = lambda name: SimpleNamespace(value=values[name])
    node._start_process = lambda: started.append(node.warm)
    for name in ('_slow_link', '_cool'):
        setattr(node, name, getattr(GazeNode, name).__get__(node))
    speeds = {'NAV': 5000.0}
    original = module.oak_devices.usb_speed
    module.oak_devices.usb_speed = lambda serial: speeds.get(serial)
    try:
        assert node._slow_link() == ''
        node.last_pose['usb_speed'] = 'HIGH'
        reason = node._slow_link()
        assert '480' in reason
        node._cool(reason)
    finally:
        module.oak_devices.usb_speed = original
    assert not node.warm and started == [False]
    assert node.slow_link == reason and warnings


def test_gaze_py_gets_warm_camera_only_when_warm():
    import inspect
    from mlkdrg_control.gaze_node import GazeNode
    source = inspect.getsource(GazeNode._start_process)
    assert ("if self.warm:\n            command.append('--warm-camera')"
            in source)
    assert "declare('warm_camera', True)" in inspect.getsource(
        GazeNode.__init__)


def _wake_request(node, turn_to):
    """Run a wake word heard from turn_to (radians); return the Wake request."""
    sent = []
    call = node._call

    def record(client, request, timeout=3.0):
        if client == 'wake':
            sent.append(request)
        return call(client, request, timeout)
    node._call = record
    node._on_wake({'wake_word': 'MilkDragon'}, turn_to)
    return sent[0]


def test_fixed_turn_ignores_the_microphone_direction():
    node = _node(fixed_turn_deg=180.0)
    node.state = 'WAIT_WAKE'
    request = _wake_request(node, 0.5)
    assert request.has_direction
    assert abs(request.yaw_degrees - 180.0) < 1e-6
    # Also without a reliable direction.
    node = _node(fixed_turn_deg=180.0)
    node.state = 'WAIT_WAKE'
    assert abs(_wake_request(node, None).yaw_degrees - 180.0) < 1e-6


def test_fixed_turn_does_not_turn_again_while_listening():
    node = _node(fixed_turn_deg=180.0)
    node.state = 'LISTENING'
    assert not _wake_request(node, 0.5).has_direction


def test_no_fixed_turn_turns_to_the_voice():
    node = _node()
    node.state = 'WAIT_WAKE'
    request = _wake_request(node, 0.5)
    assert request.has_direction
    assert abs(request.yaw_degrees - 28.6479) < 1e-3
