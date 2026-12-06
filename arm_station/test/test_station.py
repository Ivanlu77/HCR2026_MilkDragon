"""Tests for the arm station's ROS-free parts."""

import base64
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import textwrap
import time
from threading import RLock
from types import SimpleNamespace

from commands.act_async import configure_chunk_blending

from arm_station import config as settings
from arm_station import head_relay
from arm_station.supervisor import (
    check_problem, Inputs, load_problem, PolicyProcess, run_json,
    run_problem, start_problem, stop_reason,
)
from arm_station.worker import PolicyWorker
import pytest

PACKAGED = Path(__file__).resolve().parents[1] / 'config' / (
    'arm_station.yaml')
STOW = {side: {joint: 0.0 for joint in settings.JOINTS}
        for side in settings.SIDES}


def checkpoint(folder, kind):
    folder.mkdir(parents=True)
    (folder / 'config.json').write_text(json.dumps({'type': kind}))
    return folder


def make_config(tmp_path):
    config = settings.Config(
        left_port=str(tmp_path / 'left'), right_port=str(tmp_path / 'right'),
        left_wrist_camera=str(tmp_path / 'lw'),
        right_wrist_camera='2', lerobot_python='/venv/bin/python')
    config.policies['PICK_TO_TRAY'] = settings.Policy(
        path=str(checkpoint(tmp_path / 'act', 'act')), duration_s=60,
        instruction='Pick it.', extra_args=['--policy.n_action_steps=50'])
    config.policies['DROP_TRASH'] = settings.Policy(path='')
    return config


def good_inputs(config):
    return Inputs(
        main_age_s=0.1, base_stopped=True, head_age_s=0.05,
        devices={name: True for name in (
            'left_arm', 'right_arm', 'left_wrist', 'right_wrist')},
        ready=settings.ready_operations(config), stow_set=True)


# ---- config --------------------------------------------------------------

def test_the_packaged_settings_load():
    config = settings.load(PACKAGED)
    assert set(config.policies) == set(settings.OPERATIONS)
    assert config.policies['PICK_TO_TRAY'].duration_s == 60
    assert not config.lerobot_python.startswith('~')


def test_settings_refuse_typos(tmp_path):
    path = tmp_path / 'a.yaml'
    path.write_text('left_prot: /dev/x\n')
    with pytest.raises(ValueError):
        settings.load(path)
    path.write_text('policies:\n  PICK: {path: x}\n')
    with pytest.raises(ValueError):
        settings.load(path)
    path.write_text('policies:\n  PICK_TO_TRAY: {pth: x}\n')
    with pytest.raises(ValueError):
        settings.load(path)


def test_only_checkpoints_that_exist_are_ready(tmp_path):
    config = make_config(tmp_path)
    config.policies['TURN_OFF_LIGHT'] = settings.Policy(
        path=str(tmp_path / 'missing'))
    assert settings.ready_operations(config) == {'PICK_TO_TRAY': 'act'}


def test_models_by_name_and_the_operations_that_use_them(tmp_path):
    for name in ('table', 'light', 'box'):
        checkpoint(tmp_path / name, 'act')
    path = tmp_path / 'a.yaml'
    path.write_text(textwrap.dedent(f"""\
        models:
          table: {{path: {tmp_path / 'table'}, duration_s: 60,
                  extra_args: [--policy.n_action_steps=50]}}
          light: {{path: {tmp_path / 'light'}, duration_s: 30}}
          bin: {{path: {tmp_path / 'missing'}}}
          box: {{path: {tmp_path / 'box'}, duration_s: 45}}
        policies:
          PICK_TO_TRAY: table
          TURN_OFF_LIGHT: light
          DROP_TRASH: ""
        """))
    config = settings.load(path)
    assert list(config.models) == ['table', 'light', 'bin', 'box']
    assert settings.ready_models(config) == {
        'table': 'act', 'light': 'act', 'box': 'act'}
    # DROP_TRASH has no model: a task's step there is refused.
    assert settings.ready_operations(config) == {
        'PICK_TO_TRAY': 'act', 'TURN_OFF_LIGHT': 'act'}
    assert settings.model_of(config, 'box') == 'box'
    assert settings.model_of(config, 'PICK_TO_TRAY') == 'table'
    assert settings.model_of(config, 'DROP_TRASH') == ''
    assert settings.model_of(config, 'nothing') == ''
    assert settings.operations_of(config, 'table') == ['PICK_TO_TRAY']
    assert settings.operations_of(config, 'box') == []
    # The operation and its model run the same checkpoint.
    assert settings.rollout_command(config, 'PICK_TO_TRAY', '', 5.0) == (
        settings.rollout_command(config, 'table', '', 5.0))
    assert f'--policy.path={tmp_path / "box"}' in settings.rollout_command(
        config, 'box', '', 5.0)
    assert settings.duration(config, 'TURN_OFF_LIGHT', 0.0) == 30.0
    assert settings.duration(config, 'box', 0.0) == 45.0


def test_a_policy_must_name_a_model_that_is_there(tmp_path):
    path = tmp_path / 'a.yaml'
    path.write_text('models:\n  table: {path: x}\n'
                    'policies:\n  PICK_TO_TRAY: tabel\n')
    with pytest.raises(ValueError):
        settings.load(path)
    path.write_text('models:\n  PICK_TO_TRAY: {path: x}\n')
    with pytest.raises(ValueError):
        settings.load(path)
    path.write_text('models:\n  "my model": {path: x}\n')
    with pytest.raises(ValueError):
        settings.load(path)


def test_an_older_file_names_each_model_after_its_operation(tmp_path):
    checkpoint(tmp_path / 'act', 'act')
    path = tmp_path / 'a.yaml'
    path.write_text(f'policies:\n  PICK_TO_TRAY: {{path: {tmp_path / "act"}}}\n'
                    '  DROP_TRASH: {path: ""}\n')
    config = settings.load(path)
    assert settings.ready_models(config) == {'PICK_TO_TRAY': 'act'}
    assert settings.model_of(config, 'PICK_TO_TRAY') == 'PICK_TO_TRAY'
    assert settings.ready_operations(config) == {'PICK_TO_TRAY': 'act'}


def test_both_packaged_settings_have_their_models():
    """Both settings include all four task models, including table."""
    config = settings.load(PACKAGED)
    assert list(config.models) == ['table', 'light', 'bin', 'box']
    assert config.operation_models == {
        'PICK_TO_TRAY': 'table', 'TURN_OFF_LIGHT': 'light',
        'DROP_TRASH': 'bin'}
    local = Path(__file__).resolve().parents[2] / 'config' / 'arm_local.yaml'
    config = settings.load(local)
    assert list(config.models) == ['table', 'light', 'bin', 'box',
                                   'smolvla_table', 'smolvla_light', 'smolvla_bin', 'smolvla_box',
                                   'smolvla_table_fp32', 'smolvla_light_fp32', 'smolvla_bin_fp32',
                                   'smolvla_box_fp32'] + [
        f'act_multi_{stamp}_{task}' for stamp in ('1205', '1206')
        for task in ('table', 'light', 'bin', 'box')]
    assert config.smolvla_backend == 'tensorrt'
    assert config.smolvla_trt_precision == 'mixed'
    assert {name: settings.trt_precision(config, name) for name in config.models
            if name.startswith('smolvla_')} == {
        f'smolvla_{task}{suffix}': precision for task in ('table', 'light', 'bin', 'box')
        for suffix, precision in (('', 'mixed'), ('_fp32', 'fp32'))}
    assert config.operation_models == {
        'PICK_TO_TRAY': 'smolvla_table', 'TURN_OFF_LIGHT': 'smolvla_light', 'DROP_TRASH': 'smolvla_bin'}
    assert settings.model_for_goal(config, 'PICK_TO_TRAY', 'box') == 'smolvla_box'
    assert settings.model_for_goal(config, 'PICK_TO_TRAY', 'table') == 'smolvla_table'
    assert all(p.path.endswith('/assets') if name.startswith('smolvla_')
               else p.path.endswith('/pretrained_model') for name, p in config.models.items())


def test_devices_are_there_when_their_nodes_exist(tmp_path):
    config = make_config(tmp_path)
    (tmp_path / 'left').write_text('')
    found = settings.devices(config)
    assert found['left_arm'] and not found['right_arm']
    assert not found['left_wrist']


def test_the_policy_fits_in_the_goal_timeout(tmp_path):
    config = make_config(tmp_path)
    assert settings.duration(config, 'PICK_TO_TRAY', 0.0) == 60.0
    assert settings.duration(config, 'PICK_TO_TRAY', 200.0) == 60.0
    # 45 s to load and 10 s to come back: 80 s leave 25 s to act.
    assert settings.duration(config, 'PICK_TO_TRAY', 80.0) == 25.0
    assert settings.duration(config, 'PICK_TO_TRAY', 30.0) == 0.0


def test_the_rollout_command_is_the_dual_arm_one(tmp_path):
    config = make_config(tmp_path)
    command = settings.rollout_command(
        config, 'PICK_TO_TRAY', 'Pick the vial.', 25.0)
    assert command[:3] == ['/venv/bin/python', '-m', 'commands.mixed_rollout']
    assert '--robot.type=mixed_so_follower' in command
    assert f'--robot.left_arm_config.port={tmp_path / "left"}' in command
    assert '--task=Pick the vial.' in command
    assert '--duration=25.0' in command
    assert command[-1] == '--policy.n_action_steps=50'
    left = next(arg for arg in command
                if arg.startswith('--robot.left_arm_config.cameras='))
    right = next(arg for arg in command
                 if arg.startswith('--robot.right_arm_config.cameras='))
    assert f"index_or_path: '{tmp_path / 'lw'}'" in left
    assert 'index_or_path: 2,' in right       # a number stays a number
    head = next(arg for arg in command if arg.startswith('--robot.cameras='))
    assert 'type: zmq' in head and 'port: 5555' in head
    assert 'camera_name: head' in head
    # No instruction from the main Jetson: the policy's own.
    assert '--task=Pick it.' in settings.rollout_command(
        config, 'PICK_TO_TRAY', '', 25.0)


def test_stow_pose_is_saved_and_compared(tmp_path):
    path = tmp_path / 'stow.yaml'
    assert settings.load_stow(path) is None
    settings.save_stow(path, STOW)
    assert settings.load_stow(path) == STOW
    near = {side: {'responding': True, 'joints': {
        joint: 5.0 for joint in settings.JOINTS}} for side in settings.SIDES}
    assert settings.stowed(near, STOW, 8.0) is True
    near['right']['joints']['elbow_flex'] = 30.0
    assert settings.stowed(near, STOW, 8.0) is False
    near['right'] = {'responding': False, 'joints': None}
    assert settings.stowed(near, STOW, 8.0) is None
    assert settings.stowed(None, STOW, 8.0) is None
    assert settings.stowed(near, None, 8.0) is None


# ---- when to start, when to stop --------------------------------------

def test_start_is_refused_for_each_missing_piece(tmp_path):
    config = make_config(tmp_path)
    assert start_problem(good_inputs(config), 'PICK_TO_TRAY', config) == ''
    cases = [
        ({'busy': True}, 'ARM_BUSY'),
        ({'estop_latched': True}, 'ESTOP_LATCHED'),
        ({'estop_latched': True, 'busy': True}, 'ESTOP_LATCHED'),
        ({'stop_active': True}, 'SAFETY_STOP'),
        ({'main_age_s': None}, 'MAIN_JETSON_SILENT'),
        ({'main_age_s': 3.0}, 'MAIN_JETSON_SILENT'),
        ({'base_stopped': False}, 'BASE_NOT_STOPPED'),
        ({'devices': {'left_arm': True, 'right_arm': False}},
         'ARM_NOT_CONNECTED'),
        ({'devices': {'left_arm': True, 'right_arm': True,
                      'left_wrist': True}}, 'WRIST_CAMERA_MISSING'),
        ({'head_age_s': 2.0}, 'NO_HEAD_IMAGES'),
        ({'stow_set': False}, 'NO_STOW_POSE'),
    ]
    for change, expected in cases:
        inputs = good_inputs(config)
        for name, value in change.items():
            setattr(inputs, name, value)
        assert start_problem(inputs, 'PICK_TO_TRAY', config) == expected
    assert start_problem(good_inputs(config), 'DROP_TRASH', config) == (
        'NO_POLICY')


def test_the_arms_must_answer_and_start_stowed():
    reading = {side: {'responding': True} for side in settings.SIDES}
    assert check_problem(reading, True) == ''
    assert check_problem(reading, False) == 'NOT_STOWED_AT_START'
    assert check_problem(reading, None) == 'NOT_STOWED_AT_START'
    reading['left']['responding'] = False
    assert check_problem(reading, True) == 'ARM_NOT_RESPONDING'
    assert check_problem(None, True) == 'ARM_NOT_RESPONDING'


def test_a_running_policy_stops_for_the_right_reason(tmp_path):
    config = make_config(tmp_path)
    inputs = good_inputs(config)
    assert stop_reason(inputs, config, False, False) == ''
    assert stop_reason(inputs, config, True, False) == 'CANCELED'
    assert stop_reason(inputs, config, False, True) == 'TIMEOUT'
    inputs.head_age_s = 1.5
    assert stop_reason(inputs, config, False, False) == 'HEAD_IMAGES_LOST'
    inputs.main_age_s = 1.5
    assert stop_reason(inputs, config, False, False) == 'MAIN_JETSON_LOST'
    inputs.stop_active = True
    assert stop_reason(inputs, config, False, False) == 'SAFETY_STOP'
    # The hard stop wins over everything.
    inputs.estop_latched = True
    assert stop_reason(inputs, config, True, True) == 'ESTOP_HOLD'


# ---- the process -------------------------------------------------------

STAND_IN = textwrap.dedent("""
    import signal, sys, time
    def stop(*_):
        print('going back', flush=True)
        sys.exit(0)
    signal.signal(signal.SIGINT, stop)
    print('acting', flush=True)
    time.sleep(30)
""")


def test_stop_lets_the_policy_end_and_kill_does_not(tmp_path):
    command = [sys.executable, '-c', STAND_IN]
    process = PolicyProcess(command, str(tmp_path), tmp_path / 'a.log')
    time.sleep(0.5)
    assert process.running()
    process.stop()
    process.stop()                      # once only
    assert process.wait(timeout=5) == 0
    assert 'going back' in process.tail()
    assert 'going back' in (tmp_path / 'a.log').read_text()

    process = PolicyProcess(command, str(tmp_path), tmp_path / 'b.log')
    time.sleep(0.5)
    process.kill()
    assert process.wait(timeout=5) == -9
    assert process.killed and 'going back' not in process.tail()


def test_run_json_takes_the_last_json_line(tmp_path):
    script = 'print("loading"); print(\'{"left": {"responding": true}}\')'
    assert run_json([sys.executable, '-c', script], str(tmp_path)) == {
        'left': {'responding': True}}
    assert run_json([sys.executable, '-c', 'print("no")'],
                    str(tmp_path)) is None
    assert run_json(['/does/not/exist'], str(tmp_path)) is None


# ---- head relay ----------------------------------------------------------

def test_the_head_picture_reaches_lerobot_in_rgb():
    cv2 = pytest.importorskip('cv2')
    np = pytest.importorskip('numpy')
    picture = np.zeros((480, 640, 3), np.uint8)
    picture[:, :, 2] = 200                       # red, in OpenCV's BGR
    jpeg = cv2.imencode('.jpg', picture)[1].tobytes()
    converted = head_relay.to_lerobot_jpeg(jpeg)
    # LeRobot decodes with imdecode and no conversion: it must get RGB.
    seen = cv2.imdecode(np.frombuffer(converted, np.uint8), cv2.IMREAD_COLOR)
    assert seen[240, 320, 0] > 150 and seen[240, 320, 2] < 50
    message = head_relay.message(converted, now=12.5)
    assert message['timestamps'] == {'head': 12.5}
    assert base64.b64decode(message['images']['head']) == converted
    assert head_relay.to_lerobot_jpeg(b'not a jpeg') is None


def test_rate_and_age():
    now = [10.0]
    rate = head_relay.Rate(clock=lambda: now[0])
    assert rate.age() is None and rate.hz() == 0
    for _ in range(10):
        rate.add()
        now[0] += 0.1
    assert rate.age() == pytest.approx(0.1)
    assert rate.hz() == pytest.approx(5.0)


# ---- the policy kept loaded ---------------------------------------------

def test_loading_needs_the_arms_and_running_needs_the_robot(tmp_path):
    config = make_config(tmp_path)
    inputs = good_inputs(config)
    assert load_problem(inputs, 'PICK_TO_TRAY') == ''
    assert load_problem(inputs, 'DROP_TRASH') == 'NO_POLICY'
    assert load_problem(inputs) == ''           # any operation
    # Loading does not care about the base or the heartbeat...
    inputs.base_stopped, inputs.main_age_s = False, None
    assert load_problem(inputs, 'PICK_TO_TRAY') == ''
    # ...but LeRobot reads a head picture as it connects.
    head, inputs.head_age_s = inputs.head_age_s, None
    assert load_problem(inputs, 'PICK_TO_TRAY') == 'NO_HEAD_IMAGES'
    inputs.head_age_s = head
    # ...a run does.
    assert run_problem(inputs, config) == 'MAIN_JETSON_SILENT'
    inputs.main_age_s = 0.1
    assert run_problem(inputs, config) == 'BASE_NOT_STOPPED'
    inputs.stow_set = False
    assert load_problem(inputs, 'PICK_TO_TRAY') == 'NO_STOW_POSE'


def test_the_worker_command_keeps_the_rollout_hardware_settings(tmp_path):
    config = make_config(tmp_path)
    command = settings.worker_command(config, 'PICK_TO_TRAY', 'Pick it.')
    rollout = settings.rollout_command(config, 'PICK_TO_TRAY', 'Pick it.', 0)
    assert command[:3] == ['/venv/bin/python', '-m', 'commands.policy_worker']
    assert command[3:-4] == rollout[3:-1]


# A stand-in for commands/policy_worker.py: the same lines in and out.
WORKER = textwrap.dedent("""
    import json, sys, time
    def emit(event, **f):
        print('@@ ' + json.dumps({'event': event, **f}), flush=True)
    emit('loading'); print('some LeRobot log line', flush=True)
    emit('loaded', load_s=0.5, policy_type='act', gpu_mb=200.0)
    emit('ready', at_start_pose=True)
    for line in sys.stdin:
        cmd = json.loads(line)['cmd']
        if cmd == 'start':
            emit('running', task=json.loads(line)['task'], duration_s=5.0)
            emit('stats', gpu_mb=210.0, rss_mb=1900.0, cpu_percent=70.0,
                 inference_ms=64.0, inference_hz=0.6, control_hz=30.0)
        elif cmd == 'stop':
            emit('returning'); time.sleep(0.1); emit('ready', at_start_pose=True)
        elif cmd == 'unload':
            emit('unloading'); emit('unloaded', failed=False); break
""")


def test_the_worker_handle_follows_load_run_stop_unload(tmp_path):
    worker = PolicyWorker([sys.executable, '-c', WORKER], str(tmp_path),
                          tmp_path / 'w.log', 'PICK_TO_TRAY')
    assert worker.wait_for(lambda w: w.state == 'READY', 5)
    assert worker.loaded() and worker.load_s == 0.5
    assert worker.policy_type == 'act' and worker.at_start_pose
    worker.start('Pick it.', 5)
    assert worker.wait_for(lambda w: w.state == 'RUNNING', 5)
    assert worker.instruction == 'Pick it.' and worker.duration_s == 5.0
    assert worker.elapsed_s() is not None and not worker.at_start_pose
    assert worker.wait_for(lambda w: w.stats.get('control_hz') == 30.0, 5)
    worker.stop()
    assert worker.wait_for(lambda w: w.state == 'READY', 5)
    assert worker.at_start_pose and worker.elapsed_s() is None
    worker.unload()
    assert worker.wait_for(lambda w: not w.alive(), 5)
    assert worker.wait_for(lambda w: w.exit_code is not None, 5)
    assert worker.state == 'UNLOADED' and not worker.loaded()
    assert 'some LeRobot log line' in (tmp_path / 'w.log').read_text()
    assert worker.tail() == ['some LeRobot log line']


def test_a_killed_worker_is_unloaded_and_a_dead_one_failed(tmp_path):
    worker = PolicyWorker([sys.executable, '-c', WORKER], str(tmp_path),
                          tmp_path / 'k.log', 'PICK_TO_TRAY')
    assert worker.wait_for(lambda w: w.state == 'READY', 5)
    worker.kill()
    assert worker.wait_for(lambda w: w.exit_code is not None, 5)
    assert worker.state == 'UNLOADED' and worker.killed

    crash = 'import sys; print("@@ {\\"event\\": \\"loading\\"}"); sys.exit(3)'
    worker = PolicyWorker([sys.executable, '-c', crash], str(tmp_path),
                          tmp_path / 'c.log', 'PICK_TO_TRAY')
    assert worker.wait_for(lambda w: w.exit_code is not None, 5)
    assert worker.state == 'FAILED' and '3' in worker.error



def test_the_rate_can_be_read_while_arrivals_come_in():
    from arm_station.head_relay import Rate
    import threading
    rate, stop, failures = Rate(), threading.Event(), []

    def arrive():
        while not stop.is_set():
            rate.add()

    thread = threading.Thread(target=arrive)
    thread.start()
    try:
        for _ in range(20000):
            rate.hz()
            rate.age()
    except RuntimeError as error:
        failures.append(error)
    finally:
        stop.set()
        thread.join()
    assert not failures


def test_going_to_stow_is_slow_smooth_and_ends_on_the_pose():
    import importlib
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    tool = importlib.import_module('commands.arm_tool')
    rest = {joint: 0.0 for joint in tool.JOINTS}
    out = dict(rest, shoulder_lift=-60.0, gripper=40.0)
    start, target = {'left': out, 'right': rest}, {'left': rest, 'right': rest}
    goals = tool.plan_stow(start, target, speed_deg_s=20.0, min_s=4.0)
    assert len(goals) == 4 * 30                       # 60 deg at 20 deg/s: 3 s < 4 s
    assert goals[-1] == target
    lift = [g['left']['shoulder_lift'] for g in goals]
    speeds = [abs(b - a) * 30 for a, b in zip([-60.0] + lift, lift)]
    assert max(speeds) <= 1.5 * 60.0 / 4.0 + 1e-6      # smoothstep peak
    assert speeds[0] < 0.5                            # no jump at the start
    far = tool.plan_stow({'left': dict(rest, elbow_flex=120.0), 'right': rest},
                         target, speed_deg_s=20.0, min_s=4.0)
    assert len(far) == 6 * 30                         # 120 deg at 20 deg/s


def test_act_worker_uses_async_twenty_step_chunks(tmp_path):
    config = make_config(tmp_path)
    command = settings.worker_command(config, 'PICK_TO_TRAY')
    assert '--inference.type=rtc' in command
    assert '--inference.rtc.enabled=false' in command
    assert '--inference.queue_threshold=10' in command
    assert command.count('--policy.n_action_steps=20') == 1
    assert '--policy.n_action_steps=50' not in command


def test_non_act_worker_keeps_its_inference_settings(tmp_path):
    config = make_config(tmp_path)
    config.policies['PICK_TO_TRAY'] = settings.Policy(
        path=str(checkpoint(tmp_path / 'smolvla', 'smolvla')))
    command = settings.worker_command(config, 'PICK_TO_TRAY')
    assert '--inference.type=rtc' not in command
    assert '--policy.n_action_steps=20' not in command


def test_act_chunk_blending_uses_capture_cursor():
    @dataclass(frozen=True)
    class Observation:
        capture_time: float
        action_cursor: int | None = None
        execution_generation: int | None = None

    queue = SimpleNamespace(snapshot=lambda: SimpleNamespace(cursor=3))
    runtime = SimpleNamespace(
        queue=queue, generation=2, lock=RLock(), begin=lambda obs: obs)
    engine = SimpleNamespace(
        _runtime=runtime, _canonical_action_dim=2,
        _policy_spec=SimpleNamespace(execution_steps=20),
        _obs_lock=RLock(), _obs_holder={})
    robot = SimpleNamespace(
        action_features={'left.pos': None, 'right.pos': None},
        observation_time=12.0)
    configure_chunk_blending(engine, robot)
    engine.notify_observation({'left': [1.0]})
    queue.snapshot = lambda: SimpleNamespace(cursor=5)
    captured = runtime.begin(Observation(12.0))
    assert (captured.action_cursor, captured.execution_generation) == (3, 2)
    assert runtime.begin(Observation(11.0)) is None
    assert (runtime.chunk_merge, runtime.blend_steps,
            runtime.blend_weight, runtime.blend_indices) == (
                'aligned', 6, 0.5, (0, 1))


# ---- preloaded models ----------------------------------------------------

def preload_config(tmp_path):
    config = settings.Config(preload_models=True)
    for name, kind in (('table', 'act'), ('light', 'act'),
                       ('vla', 'smolvla'), ('bin', 'act')):
        config.models[name] = settings.Policy(
            path=str(checkpoint(tmp_path / name, kind)))
    config.models['box'] = settings.Policy(path=str(tmp_path / 'missing'))
    config.operation_models = {'PICK_TO_TRAY': 'table', 'DROP_TRASH': 'bin'}
    config.policies = {op: config.models[m]
                       for op, m in config.operation_models.items()}
    return config


def test_preloading_takes_every_ready_act_model(tmp_path):
    config = preload_config(tmp_path)
    assert settings.preload_first(config) == 'table'
    # The worker's own model first; SmolVLA and missing checkpoints out.
    assert settings.preload_order(config, 'table') == ['table', 'light', 'bin']
    assert settings.preload_order(config, 'bin') == ['bin', 'table', 'light']
    env = settings.preload_env(config, 'table')
    assert env['ARM_STATION_MODEL'] == 'table'
    assert [m['name'] for m in json.loads(env['ARM_STATION_MODELS'])] == [
        'light', 'bin']
    assert json.loads(env['ARM_STATION_MODELS'])[0]['path'] == str(
        tmp_path / 'light')


def test_both_packaged_settings_know_preload_models():
    for path in (PACKAGED, PACKAGED.parents[2] / 'config' / 'arm_local.yaml'):
        assert isinstance(settings.load(path).preload_models, bool)


MULTI_WORKER = textwrap.dedent("""
    import json, sys
    def emit(event, **f):
        print('@@ ' + json.dumps({'event': event, **f}), flush=True)
    emit('loading')
    emit('loaded', load_s=3.0, policy_type='act', gpu_mb=800.0,
         models=['table', 'light'], model='table', skipped={'bad': 'joints'},
         warm_up_s={'table': 0.9, 'light': 0.1})
    emit('ready', at_start_pose=True)
    for line in sys.stdin:
        cmd = json.loads(line)
        if cmd['cmd'] == 'start':
            emit('running', task=cmd['task'], model=cmd.get('model', 'table'),
                 duration_s=cmd['duration_s'])
        elif cmd['cmd'] == 'stop':
            emit('returning'); emit('ready', at_start_pose=True)
        elif cmd['cmd'] == 'unload':
            emit('unloaded', failed=False); break
""")


def test_the_worker_handle_runs_any_preloaded_model(tmp_path):
    worker = PolicyWorker([sys.executable, '-c', MULTI_WORKER],
                          str(tmp_path), tmp_path / 'm.log', 'table')
    assert worker.wait_for(lambda w: w.state == 'READY', 5)
    assert worker.models == ['table', 'light']
    assert worker.has('light') and not worker.has('bad')
    assert worker.skipped == {'bad': 'joints'}
    worker.start('Press it.', 5, 'light')
    assert worker.wait_for(lambda w: w.state == 'RUNNING', 5)
    assert worker.model == 'light' and worker.instruction == 'Press it.'
    worker.stop()
    assert worker.wait_for(lambda w: w.state == 'READY', 5)
    assert worker.model == 'light'      # the last one run
    worker.unload()
    assert worker.wait_for(lambda w: not w.alive(), 5)


def test_the_relay_repeats_the_last_picture_but_does_not_count_it():
    class Socket:
        def __init__(self):
            self.sent = []

        def send_json(self, data):
            self.sent.append(data)

    relay = head_relay.HeadRelay.__new__(head_relay.HeadRelay)
    relay.name, relay.socket = 'head', Socket()
    relay.received = head_relay.Rate()
    relay.send_lock = RLock()
    relay.last = relay.sent_at = None
    assert not relay.repeat(0.0)                 # nothing to repeat yet
    import cv2
    import numpy as np
    jpeg = cv2.imencode('.jpg', np.zeros((8, 8, 3), np.uint8))[1].tobytes()
    assert relay.publish(jpeg)
    assert not relay.repeat(10.0)                # just sent
    assert relay.repeat(0.0)
    assert len(relay.socket.sent) == 2
    assert relay.socket.sent[0]['images'] == relay.socket.sent[1]['images']
    assert len(relay.received.times) == 1        # only the real arrival


def test_calibration_comes_from_the_repository(tmp_path):
    """Both settings files point LeRobot at the repository's calibration."""
    repo = Path(__file__).resolve().parents[2]
    expected = repo / 'extra_dependnecies' / 'calibration'
    for path in (repo / 'config' / 'arm_local.yaml',
                 repo / 'arm_station' / 'config' / 'arm_station.yaml'):
        config = settings.load(path)
        assert Path(config.calibration_dir) == expected, path
        assert settings.calibration_env(config) == {
            'HF_LEROBOT_CALIBRATION': str(expected)}
    # Relative to the real file behind a symlink, as installed.
    real = tmp_path / 'src' / 'arm.yaml'
    real.parent.mkdir()
    real.write_text('calibration_dir: ../calib\nrobot_id: arm9\n')
    (tmp_path / 'link.yaml').symlink_to(real)
    config = settings.load(tmp_path / 'link.yaml')
    assert config.calibration_dir == str(tmp_path / 'calib')
    # A missing file stops the station rather than using another copy.
    with pytest.raises(ValueError, match='arm9_left.json'):
        settings.calibration_env(config)
    assert settings.calibration_env(settings.Config()) == {}


def test_a_goal_at_a_target_uses_that_targets_model(tmp_path):
    for name in ('box', 'light'):
        checkpoint(tmp_path / name, 'act')
    path = tmp_path / 'arm.yaml'
    path.write_text(textwrap.dedent(f"""
        models:
          box: {{path: {tmp_path / 'box'}}}
          light: {{path: {tmp_path / 'light'}}}
        policies:
          PICK_TO_TRAY: ""
          TURN_OFF_LIGHT: light
        target_models:
          box: box
    """))
    config = settings.load(path)
    assert settings.model_for_goal(config, 'PICK_TO_TRAY', 'box') == 'box'
    assert settings.model_for_goal(config, 'PICK_TO_TRAY', 'table') == ''
    assert settings.model_for_goal(config, 'TURN_OFF_LIGHT', '') == 'light'
    assert settings.duration(config, 'box', 0) == 60.0
    path.write_text(path.read_text().replace('box: box', 'box: nope'))
    with pytest.raises(ValueError):
        settings.load(path)
