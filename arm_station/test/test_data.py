"""Tests for recording data: the leader link, the data worker's parts, the settings."""

from commands import data_worker
from commands.leader_link import (
    goal_message, KEYS, LinkClient, parse_command, parse_state,
    state_message, torque_message,
)
import json
from pathlib import Path
import sys
import textwrap
import time
from types import SimpleNamespace

from arm_station import config as settings
from arm_station.worker import DataWorker
import pytest

POSE = {key: float(i) for i, key in enumerate(KEYS)}


# ---- the leader link ----------------------------------------------------------

def test_a_state_message_carries_every_joint_and_bad_ones_are_dropped():
    state = parse_state(state_message(7, POSE, True, 'x'))
    assert state == {'seq': 7, 'action': POSE, 'torque': True, 'error': 'x'}
    missing = dict(POSE)
    missing.pop(KEYS[3])
    assert parse_state(state_message(1, missing, False)) is None
    bad = json.dumps({'action': {**POSE, KEYS[0]: float('nan')}})
    assert parse_state(bad) is None
    assert parse_state(b'not json') is None


def test_commands_to_the_leaders_round_trip():
    goal = {KEYS[0]: 1.5, 'unknown.pos': 3.0}
    assert parse_command(goal_message(goal)) == ('goal', {KEYS[0]: 1.5})
    assert parse_command(torque_message(True)) == ('torque', True)
    assert parse_command(b'{"cmd": "goal", "goal": {}}') is None
    assert parse_command(b'{"cmd": "launch"}') is None


class FakeZmq:
    """Just enough of pyzmq for LinkClient without sockets."""

    def Context(self):     # noqa: N802 - pyzmq's name
        return SimpleNamespace(term=lambda: None)


def test_the_client_gives_the_newest_state_and_its_age():
    now = [100.0]
    client = LinkClient('host', zmq=FakeZmq(), clock=lambda: now[0])
    assert client.latest() == (None, None)
    client.receive(b'garbage')
    assert client.latest() == (None, None)
    client.receive(state_message(1, POSE, False))
    now[0] += 0.3
    state, age = client.latest()
    assert state['action'] == POSE and age == pytest.approx(0.3)
    assert client.address == ('tcp://host:5571', 'tcp://host:5572')


# ---- recording by hand -----------------------------------------------------------

class FakeTeleop:
    def __init__(self, pose):
        self.pose = dict(pose)
        self.stale = False
        self.torque = []
        self.feedback = []
        self.action_features = {key: float for key in KEYS}
        self.feedback_features = dict(self.action_features)

    def get_action(self):
        return dict(self.pose)

    def enable_torque(self):
        self.torque.append(True)

    def disable_torque(self):
        self.torque.append(False)

    def send_feedback(self, goal):
        self.feedback.append(goal)
        self.pose.update(goal)

    def age_s(self):
        return 0.01


class FakeRobot:
    def __init__(self, pose):
        self.pose = dict(pose)
        self.sent = []

    def get_observation(self):
        return {**self.pose, 'head': 'picture'}

    def send_action(self, action):
        self.sent.append(dict(action))
        self.pose.update(action)


class FakeDataset:
    def __init__(self):
        self.num_episodes = 3
        self.buffer = []
        self.saved = []

    def add_frame(self, frame):
        self.buffer.append(frame)

    def save_episode(self):
        self.saved.append(list(self.buffer))
        self.buffer = []
        self.num_episodes += 1

    def clear_episode_buffer(self):
        self.buffer = []


def make_session(leader, follower, **kwargs):
    now = [0.0]
    robot, teleop, dataset = FakeRobot(follower), FakeTeleop(leader), FakeDataset()
    session = data_worker.RecordSession(
        robot, teleop, dataset,
        process=lambda obs, action: (obs, action, action),
        frame=lambda obs, action: {'obs': obs, 'action': action},
        task='Do it.', fps=30, max_episode_s=kwargs.get('max_s', 60.0),
        clock=lambda: now[0], sleep=lambda s: None)
    return session, robot, teleop, dataset, now


def test_opening_moves_the_leaders_to_the_followers_then_lets_them_go():
    far = {key: value + 30.0 for key, value in POSE.items()}
    session, robot, teleop, dataset, _ = make_session(far, POSE)
    session.tick()
    assert session.phase == 'FOLLOWING'
    assert teleop.torque == [True, False]
    assert teleop.feedback[-1] == pytest.approx(POSE)
    assert robot.sent == []         # the followers did not move


def test_the_followers_never_jump_to_far_away_leaders():
    session, robot, teleop, dataset, _ = make_session(POSE, POSE)
    session.tick()                  # aligned
    teleop.pose = {key: value + 40.0 for key, value in POSE.items()}
    session.tick()                  # far: a ramp, not one step
    assert len(robot.sent) > 10
    steps = [abs(a[KEYS[0]] - b[KEYS[0]]) for a, b in zip(robot.sent, robot.sent[1:])]
    assert max(steps) < 2.0
    assert robot.pose == pytest.approx(teleop.pose)


def test_an_episode_is_recorded_between_start_and_save():
    session, robot, teleop, dataset, now = make_session(POSE, POSE)
    assert session.handle({'cmd': 'start'}) == (False, 'NOT_FOLLOWING')
    session.tick()
    session.tick()
    assert dataset.buffer == []     # following, not recording
    assert session.handle({'cmd': 'start'}) == (True, '')
    for _ in range(5):
        session.tick()
    assert session.status()['frames'] == 5
    assert session.handle({'cmd': 'save'}) == (True, '')
    assert len(dataset.saved) == 1 and len(dataset.saved[0]) == 5
    assert session.phase == 'FOLLOWING' and session.saved == 1
    assert session.handle({'cmd': 'save'}) == (False, 'NOT_RECORDING')


def test_discard_halt_and_an_empty_save_keep_nothing():
    session, robot, teleop, dataset, now = make_session(POSE, POSE)
    session.tick()
    session.handle({'cmd': 'start'})
    session.tick()
    assert session.handle({'cmd': 'discard'}) == (True, '')
    assert dataset.buffer == [] and dataset.saved == []
    session.handle({'cmd': 'start'})
    assert session.handle({'cmd': 'save'}) == (False, 'EMPTY_EPISODE')
    session.handle({'cmd': 'start'})
    session.tick()
    assert session.handle({'cmd': 'halt'}) == (True, '')
    assert session.phase == 'HALTED' and dataset.buffer == []
    sent = len(robot.sent)
    session.tick()
    assert len(robot.sent) == sent  # halted: the followers hold
    assert session.handle({'cmd': 'resume'}) == (True, '')
    assert session.phase == 'ALIGNING'
    assert dataset.saved == [] and session.discarded == 3


def test_silent_leaders_end_the_recording_and_the_followers_hold():
    session, robot, teleop, dataset, now = make_session(POSE, POSE)
    session.tick()
    session.handle({'cmd': 'start'})
    session.tick()
    teleop.stale = True
    sent = len(robot.sent)
    session.tick()
    assert len(robot.sent) == sent
    assert session.phase == 'FOLLOWING' and dataset.buffer == []
    assert session.handle({'cmd': 'start'}) == (False, 'LEADER_SILENT')


def test_a_long_episode_is_saved_when_its_time_is_up():
    session, robot, teleop, dataset, now = make_session(POSE, POSE, max_s=2.0)
    session.tick()
    session.handle({'cmd': 'start'})
    session.tick()
    now[0] = 2.5
    session.tick()
    assert len(dataset.saved) == 1 and session.phase == 'FOLLOWING'


# ---- DAgger's buttons ----------------------------------------------------------------

class FakeEvents:
    def __init__(self):
        self.phase = SimpleNamespace(value='autonomous')
        self.requests = []
        self.stop_recording = SimpleNamespace(set=lambda: self.requests.append('stop'))

    def request_transition(self, event):
        self.requests.append(event)


def make_control():
    events, dataset, teleop = FakeEvents(), FakeDataset(), FakeTeleop(POSE)
    # As in LeRobot: the writer holds the episode buffer, not the dataset.
    dataset.writer = SimpleNamespace(episode_buffer={'size': 0})
    buffer = dataset.writer.episode_buffer

    def add(frame):
        buffer['size'] += 1

    def clear():
        buffer['size'] = 0

    def save(parallel_encoding=True):
        assert parallel_encoding is False   # forked encoders deadlock
        dataset.saved.append(buffer['size'])
        dataset.num_episodes += 1
        clear()

    dataset.add_frame, dataset.clear_episode_buffer = add, clear
    dataset.save_episode = save
    control = data_worker.DaggerControl(events, dataset, teleop)
    control.running = True
    return control, events, dataset, teleop


def test_the_buttons_ask_for_dagger_transitions_only_in_their_phase():
    control, events, dataset, teleop = make_control()
    assert control.handle({'cmd': 'correct'}) == (False, 'DAGGER_NOT_PAUSED')
    assert control.handle({'cmd': 'pause'}) == (True, '')
    events.phase.value = 'paused'
    teleop.stale = True
    assert control.handle({'cmd': 'correct'}) == (False, 'LEADER_SILENT')
    teleop.stale = False
    assert control.handle({'cmd': 'correct'}) == (True, '')
    assert control.handle({'cmd': 'resume'}) == (True, '')
    assert events.requests == ['pause_resume', 'correction', 'pause_resume']


def test_a_discarded_correction_is_not_saved_and_a_kept_one_is():
    control, events, dataset, teleop = make_control()
    events.phase.value = 'correcting'
    dataset.add_frame({})
    dataset.add_frame({})
    assert control.handle({'cmd': 'discard'}) == (True, '')
    dataset.save_episode()          # what DAgger does at the transition
    assert dataset.saved == [] and control.discarded == 1
    dataset.add_frame({})
    assert control.handle({'cmd': 'save'}) == (True, '')
    dataset.save_episode()
    assert len(dataset.saved) == 1 and control.saved == 1
    dataset.save_episode()          # the run's last save, nothing in it
    assert len(dataset.saved) == 1


def test_halt_pauses_the_policy_and_drops_an_unfinished_correction():
    control, events, dataset, teleop = make_control()
    assert control.handle({'cmd': 'halt'}) == (True, '')
    assert events.requests == ['pause_resume']
    events.phase.value = 'correcting'
    assert control.handle({'cmd': 'stop'}) == (True, '')
    assert control.discard_next and events.requests[-2:] == ['correction', 'stop']


def test_silent_leaders_end_a_correction():
    control, events, dataset, teleop = make_control()
    events.phase.value = 'correcting'
    teleop.stale = True
    control.watch_leader()
    assert control.discard_next and events.requests == ['correction']


def test_takeover_pauses_then_starts_the_correction_once_paused():
    control, events, dataset, teleop = make_control()
    assert control.handle({'cmd': 'takeover'}) == (True, '')
    assert events.requests == ['pause_resume']
    assert control.status()['next'] == 'correct'
    assert control.follow_up() is None          # still autonomous: wait
    events.phase.value = 'paused'               # LeRobot took the pause
    assert control.follow_up() == {'cmd': 'correct', 'ok': True, 'error': '',
                                   'phase': 'PAUSED'}
    assert events.requests == ['pause_resume', 'correction']
    assert control.follow_up() is None and control.status()['next'] == ''


def test_takeover_with_silent_leaders_stays_paused():
    control, events, dataset, teleop = make_control()
    control.handle({'cmd': 'takeover'})
    events.phase.value = 'paused'
    teleop.stale = True
    assert control.follow_up()['error'] == 'LEADER_SILENT'
    assert events.requests == ['pause_resume'] and control.then is None


def test_giveback_saves_then_gives_the_arms_back_once_saved():
    control, events, dataset, teleop = make_control()
    events.phase.value = 'correcting'
    dataset.add_frame({})
    assert control.handle({'cmd': 'giveback'}) == (True, '')
    assert events.requests == ['correction'] and not control.discard_next
    dataset.save_episode()                      # LeRobot saves at the transition
    events.phase.value = 'paused'
    assert control.follow_up()['cmd'] == 'resume'
    assert events.requests == ['correction', 'pause_resume']
    assert control.saved == 1


def test_one_click_commands_from_paused_and_where_they_make_no_sense():
    control, events, dataset, teleop = make_control()
    events.phase.value = 'paused'
    assert control.handle({'cmd': 'takeover'}) == (True, '')
    assert control.handle({'cmd': 'giveback'}) == (True, '')
    assert events.requests == ['correction', 'pause_resume'] and control.then is None
    events.phase.value = 'correcting'
    assert control.handle({'cmd': 'takeover'}) == (
        False, 'DAGGER_CANNOT_TAKEOVER_IN_CORRECTING')
    events.phase.value = 'autonomous'
    assert control.handle({'cmd': 'giveback'}) == (
        False, 'DAGGER_CANNOT_GIVEBACK_IN_AUTONOMOUS')


def test_another_button_or_the_end_of_the_run_drops_a_pending_step():
    control, events, dataset, teleop = make_control()
    control.handle({'cmd': 'takeover'})
    control.handle({'cmd': 'stop'})
    assert control.then is None
    control.handle({'cmd': 'takeover'})
    control.running = False                     # the run ended
    assert control.follow_up() is None and control.then is None


def test_the_mode_comes_first_and_commands_end_with_close(monkeypatch):
    from commands import orphan
    ends = []
    monkeypatch.setattr(orphan, 'exit_if_stuck', lambda: ends.append(1))
    assert data_worker.split_mode(['--mode=dagger', '--a=1']) == ('dagger', ['--a=1'])
    with pytest.raises(ValueError):
        data_worker.split_mode(['--a=1'])
    import queue
    commands = queue.Queue()
    data_worker.read_commands(['{"cmd": "start"}\n', '\n'], commands)
    assert [commands.get(), commands.get()] == [{'cmd': 'start'}, {'cmd': 'close'}]
    assert ends == [1]      # stdin closed: arm_station has gone


def test_a_worker_whose_close_hangs_exits_by_itself():
    import subprocess
    code = ('import threading, sys; sys.path.insert(0, %r)\n'
            'from commands import orphan\n'
            'orphan.exit_if_stuck(0.2)\n'
            'threading.Event().wait(30)\n') % str(Path(data_worker.__file__).parents[1])
    done = subprocess.run([sys.executable, '-c', code], timeout=20)
    assert done.returncode == 3


# ---- the settings and the command --------------------------------------------------

def checkpoint(folder, kind):
    folder.mkdir(parents=True)
    (folder / 'config.json').write_text(json.dumps({'type': kind}))
    return str(folder)


def make_config(tmp_path):
    config = settings.Config(
        left_port='/dev/left', right_port='/dev/right',
        left_wrist_camera='/dev/lw', right_wrist_camera='2',
        lerobot_python='/venv/bin/python', data_dir=str(tmp_path / 'data'),
        data_gripper_torque=200)
    config.models['box'] = settings.Policy(
        path=checkpoint(tmp_path / 'box', 'act'), instruction='box')
    return config


def test_dataset_names_are_checked_and_dagger_ones_marked():
    assert settings.dataset_name('record', 'jay/light_more') == 'jay/light_more'
    assert settings.dataset_name('dagger', 'jay/box') == 'jay/rollout_box'
    assert settings.dataset_name('dagger', 'jay/rollout_box') == 'jay/rollout_box'
    for bad in ('box', '../x/y', 'jay/a b', 'jay/../x', ''):
        with pytest.raises(ValueError):
            settings.dataset_name('record', bad)


def test_the_record_command_uses_the_training_hardware_and_the_laptop_leaders(tmp_path):
    config = make_config(tmp_path)
    command = settings.data_command(config, 'record', 'jay/box_more', 'Open the box.')
    assert command[:4] == ['/venv/bin/python', '-m', 'commands.data_worker',
                           '--mode=record']
    for arg in settings.robot_args(config):
        assert arg in command
    assert '--robot.left_arm_config.max_gripper_torque=200' in command
    assert '--teleop.type=remote_so_leader' in command
    assert '--teleop.host=192.168.50.1' in command
    assert f'--dataset.root={tmp_path}/data/jay/box_more' in command
    assert '--dataset.single_task=Open the box.' in command
    assert not any(arg.startswith('--policy') for arg in command)


def test_the_dagger_command_runs_act_as_the_policy_worker_does(tmp_path):
    config = make_config(tmp_path)
    command = settings.data_command(config, 'dagger', 'jay/box', 'Open the box.', 'box')
    assert '--strategy.type=dagger' in command
    assert '--strategy.record_autonomous=false' in command
    assert '--dataset.repo_id=jay/rollout_box' in command
    assert '--resume=false' in command
    for arg in settings.ACT_WORKER_ARGS:
        assert arg in command
    root = tmp_path / 'data' / 'jay' / 'rollout_box' / 'meta'
    root.mkdir(parents=True)
    (root / 'info.json').write_text('{}')
    command = settings.data_command(config, 'dagger', 'jay/box', 'Open the box.', 'box')
    assert '--resume=true' in command


def test_the_dagger_command_runs_smolvla_on_tensorrt_with_guided_rtc(tmp_path):
    config = make_config(tmp_path)
    config.smolvla_backend = 'tensorrt'
    path = tmp_path / 'vla'
    path.mkdir()
    (path / 'config.json').write_text(json.dumps({'type': 'smolvla', 'chunk_size': 50}))
    config.models['vla'] = settings.Policy(path=str(path), instruction='T')
    command = settings.data_command(config, 'dagger', 'jay/vla', 'T', 'vla')
    for arg in ('--device=cpu', '--inference.type=rtc', '--inference.rtc.enabled=true',
                '--inference.rtc.mode=guided', '--inference.rtc.execution_horizon=20',
                '--inference.queue_threshold=20', '--policy.n_action_steps=50',
                '--use_torch_compile=false', '--strategy.type=dagger'):
        assert arg in command
    assert f'--device={config.device}' not in command
    worker = settings.worker_command(config, 'vla')
    assert [a for a in worker if a.startswith('--inference.')] == [
        a for a in command if a.startswith('--inference.')]


def test_the_packaged_settings_know_the_data_settings():
    for path in (settings.Path(__file__).resolve().parents[1] / 'config' / 'arm_station.yaml',
                 settings.Path(__file__).resolve().parents[2] / 'config' / 'arm_local.yaml'):
        config = settings.load(path)
        assert config.leader_host and config.data_dir.startswith('/')


# ---- the station's handle on the worker ---------------------------------------

WORKER = textwrap.dedent("""
    import json, sys
    def emit(event, **f):
        print('@@ ' + json.dumps({'event': event, **f}), flush=True)
    emit('loading', mode='record'); print('LeRobot says hello', flush=True)
    emit('ready', mode='record', repo_id='jay/x', root='/d/jay/x', episodes=2, task='T')
    emit('status', phase='FOLLOWING', episodes=2, frames=0)
    for line in sys.stdin:
        cmd = json.loads(line)['cmd']
        if cmd == 'start':
            emit('ack', cmd='start', ok=True, error='')
            emit('status', phase='RECORDING', episodes=2, frames=3)
        elif cmd == 'save':
            emit('saved', episodes=3, frames=3)
            emit('status', phase='FOLLOWING', episodes=3, frames=0)
        elif cmd == 'close':
            emit('ack', cmd='close', ok=True, error='')
            break
    emit('closed', failed=False)
""")


def test_the_data_worker_handle_follows_open_record_close(tmp_path):
    data = DataWorker([sys.executable, '-c', WORKER], str(tmp_path),
                      tmp_path / 'd.log', 'record', 'jay/x', 'T')
    assert data.wait_for(lambda d: d.state == 'OPEN', 5)
    assert data.live() and data.info['episodes'] == 2
    data.send(cmd='start')
    assert data.wait_for(lambda d: d.status.get('phase') == 'RECORDING', 5)
    data.send(cmd='save')
    assert data.wait_for(lambda d: d.status.get('episodes') == 3, 5)
    assert [e['event'] for e in data.summary()['events']] == ['ack', 'saved']
    data.close()
    assert data.wait_for(lambda d: not d.alive(), 5)
    assert data.wait_for(lambda d: d.state == 'CLOSED', 5)
    assert not data.live()
    assert 'LeRobot says hello' in (tmp_path / 'd.log').read_text()


def test_a_data_worker_that_dies_has_failed(tmp_path):
    crash = 'import sys; print("@@ {\\"event\\": \\"loading\\"}"); sys.exit(4)'
    data = DataWorker([sys.executable, '-c', crash], str(tmp_path),
                      tmp_path / 'c.log', 'record', 'jay/x', 'T')
    assert data.wait_for(lambda d: d.state == 'FAILED', 5)
    assert '4' in data.error
    time.sleep(0.05)
    assert not data.live()


def test_dagger_takes_act_and_smolvla_on_tensorrt_only():
    station_node = pytest.importorskip('arm_station.station_node')
    station = SimpleNamespace(config=settings.Config(smolvla_backend='tensorrt'))
    kind = station_node.ArmStation._dagger_kind
    assert kind(station, 'act') and kind(station, 'smolvla')
    assert not kind(station, '') and not kind(station, 'pi0')
    station.config.smolvla_backend = 'torch'
    assert kind(station, 'act') and not kind(station, 'smolvla')
    assert {'takeover', 'giveback'} <= set(station_node.DATA_COMMANDS)


def test_a_correction_is_saved_from_the_writers_buffer():
    control, events, dataset, teleop = make_control()
    for _ in range(4):
        dataset.add_frame({})
    assert control.status()['frames'] == 4
    dataset.save_episode()
    assert dataset.saved == [4] and control.saved == 1
    dataset.save_episode()      # the run's last save: nothing buffered
    assert dataset.saved == [4] and control.saved == 1


def test_a_finalized_dataset_is_reopened_for_the_next_run(monkeypatch):
    import sys
    import types

    calls = []

    class Resumed:
        def __init__(self, repo_id, root, **kwargs):
            calls.append((repo_id, root, kwargs))
            self.save_episode = lambda: None

    fake = types.ModuleType('lerobot.datasets')
    fake.LeRobotDataset = SimpleNamespace(resume=Resumed)
    monkeypatch.setitem(sys.modules, 'lerobot', types.ModuleType('lerobot'))
    monkeypatch.setitem(sys.modules, 'lerobot.datasets', fake)
    data = SimpleNamespace(
        video_encoding_batch_size=1, rgb_encoder=None, depth_encoder=None,
        streaming_encoding=True, encoder_queue_maxsize=30, encoder_threads=2,
        num_image_writer_processes=0, num_image_writer_threads_per_camera=4)
    cfg = SimpleNamespace(dataset=data)
    robot = SimpleNamespace(cameras={'head': 0, 'left_wrist': 1, 'right_wrist': 2})
    open_one = SimpleNamespace(_is_finalized=False, repo_id='u/r', root='/d')
    assert data_worker.reopen_dataset(cfg, robot, open_one) is open_one
    done = SimpleNamespace(_is_finalized=True, repo_id='u/r', root='/d')
    again = data_worker.reopen_dataset(cfg, robot, done)
    assert isinstance(again, Resumed)
    assert calls[0][:2] == ('u/r', '/d')
    assert calls[0][2]['image_writer_threads'] == 12
    assert calls[0][2]['streaming_encoding'] is True
