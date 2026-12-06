"""ACT Multi in arm_station: one checkpoint, a model name per task.

Settings and worker-side contracts only: no model weights, CUDA or ROS.
"""
import json
from types import SimpleNamespace

import pytest

from arm_station import config as settings

TASKS = {'table': 'Pick and place the vial from the table to the platform.',
         'light': 'Reach and switch off the light.',
         'bin': 'Throw the trash from the platform to the bin.',
         'box': 'Open the box and move the vial from box to platform.'}


def checkpoint(folder, kind, **extra):
    folder.mkdir(parents=True)
    (folder / 'config.json').write_text(json.dumps({'type': kind, **extra}))
    return folder


def multi_config(tmp_path, preload=False):
    """ACT table and light, and two ACT Multi checkpoints with four tasks each."""
    config = settings.Config(preload_models=preload)
    for name in ('table', 'light'):
        config.models[name] = settings.Policy(
            path=str(checkpoint(tmp_path / name, 'act')))
    for stamp in ('1205', '1206'):
        path = checkpoint(tmp_path / f'multi_{stamp}', 'act_multi', chunk_size=100,
                          task_names=list(TASKS.values()))
        for task, sentence in TASKS.items():
            config.models[f'act_multi_{stamp}_{task}'] = settings.Policy(
                path=str(path), instruction=sentence)
    return config


def test_tasks_of_one_checkpoint_share_it(tmp_path):
    config = multi_config(tmp_path)
    assert settings.same_checkpoint(config, 'act_multi_1206_table', 'act_multi_1206_bin')
    assert not settings.same_checkpoint(config, 'act_multi_1206_table', 'act_multi_1206_table')
    assert not settings.same_checkpoint(config, 'act_multi_1205_table', 'act_multi_1206_table')
    # Plain ACT never shares, even with the same folder.
    config.models['table_again'] = settings.Policy(path=config.models['table'].path)
    assert not settings.same_checkpoint(config, 'table', 'table_again')


def test_a_worker_takes_every_task_of_its_checkpoint(tmp_path):
    config = multi_config(tmp_path)
    assert settings.worker_models(config, 'act_multi_1206_light') == [
        'act_multi_1206_light', 'act_multi_1206_table', 'act_multi_1206_bin',
        'act_multi_1206_box']
    assert settings.worker_models(config, 'table') == ['table']
    entries = json.loads(settings.preload_env(config, 'act_multi_1206_light', False)[
        'ARM_STATION_MODELS'])
    # The other tasks load nothing: they name the loaded one.
    assert [(e['name'], e.get('same_as')) for e in entries] == [
        ('act_multi_1206_table', 'act_multi_1206_light'),
        ('act_multi_1206_bin', 'act_multi_1206_light'),
        ('act_multi_1206_box', 'act_multi_1206_light')]


def test_preloading_loads_each_multi_checkpoint_once(tmp_path):
    config = multi_config(tmp_path, preload=True)
    entries = json.loads(settings.preload_env(config, 'act_multi_1205_table')[
        'ARM_STATION_MODELS'])
    loads = [e['name'] for e in entries if 'same_as' not in e]
    assert loads == ['act_multi_1206_table']          # the other checkpoint
    owners = {e['name']: e.get('same_as') for e in entries}
    assert owners['act_multi_1205_box'] == 'act_multi_1205_table'
    assert owners['act_multi_1206_box'] == 'act_multi_1206_table'
    # ACT models keep their own worker (another type).
    assert 'table' not in owners and 'light' not in owners


def test_multi_runs_synchronously_with_its_own_sentence(tmp_path):
    config = multi_config(tmp_path)
    config.models['act_multi_1206_bin'].extra_args = ['--inference.type=rtc',
                                                      '--policy.n_action_steps=20']
    assert settings.fixed_instruction(config, 'act_multi_1206_bin')
    assert not settings.fixed_instruction(config, 'table')
    command = settings.worker_command(config, 'act_multi_1206_bin')
    # A whole 100-step chunk per prediction, and nothing of ACT's async setup.
    assert [a for a in command if a.startswith(('--inference.', '--policy.n_action_steps='))] == [
        '--inference.type=sync', '--policy.n_action_steps=100']
    assert f'--task={TASKS["bin"]}' in command
    # Plain ACT keeps its async chunks.
    act = settings.worker_command(config, 'table')
    for arg in settings.ACT_WORKER_ARGS:
        assert arg in act


def test_cameras_are_checked_at_the_checkpoint_size():
    from commands.act_multi_support import checkpoint_sized
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.utils.feature_spec import FeatureSpec

    config = SimpleNamespace(input_features={
        'observation.images.head': PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
        'observation.state': PolicyFeature(type=FeatureType.STATE, shape=(12,))})
    head = FeatureSpec(name='observation.images.head', shape=(480, 640, 3), dtype='uint8',
                       kind='rgb', semantics='camera')
    state = FeatureSpec(name='observation.state', shape=(12,), dtype='float32', semantics='joints')
    sized = checkpoint_sized(config, (head, state))
    assert sized[0].shape == (224, 224, 3) and sized[1] is state
    with pytest.raises(ValueError):     # a camera that is not a picture
        checkpoint_sized(config, (FeatureSpec(name='observation.images.head', shape=(480, 640),
                                              dtype='uint8', semantics='camera'),))


# ---- the done check (commands/act_multi_done.py) ---------------------------

JOINTS = [f'{side}_{joint}.pos' for side in ('left', 'right') for joint in
          ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper')]


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


class FakePolicy:
    """The task-complete head says ``self.p``."""

    def __init__(self, sentences):
        self.p = 0.0
        self.config = SimpleNamespace(use_task_complete_head=True, task_names=list(sentences),
                                      image_features={'observation.images.head': None})

    def predict_task_completion(self, observation):
        import torch
        assert observation['observation.images.head'].shape == (1, 3, 4, 6)
        return torch.tensor([self.p])


class FakeEngine:
    _device = 'cpu'

    def __init__(self):
        self.frames = []

    def get_action(self, frame):
        self.frames.append(frame)
        return 'action'


def watch_for(sentences=TASKS.values(), **kwargs):
    from commands.act_multi_done import DoneWatch
    clock, policy, engine, stops, reports = FakeClock(), FakePolicy(sentences), FakeEngine(), [], []
    watch = DoneWatch(policy, engine, JOINTS, JOINTS, stop_run=lambda: stops.append(clock()),
                      report=lambda **f: reports.append(f), clock=clock, thread=False, **kwargs)
    return watch, clock, policy, engine, stops, reports


def frame_at(positions):
    import numpy as np
    return {'observation.images.head': np.zeros((4, 6, 3), dtype=np.uint8),
            'observation.state': np.array(positions, dtype=np.float32)}


def end_pose(task):
    from commands.act_multi_done import end_target
    from commands.act_multi_end_states import DEFAULT_END_RANGES_PATH, EndStateRanges
    target = end_target(EndStateRanges(DEFAULT_END_RANGES_PATH), task, JOINTS)
    return [(lo + hi) / 2 for lo, hi in zip(target.lower, target.upper)], target


def test_end_ranges_are_found_by_sentence_whatever_the_index():
    _, target = end_pose(TASKS['light'])
    assert target.task_index == 1 and target.task_name == TASKS['light']   # 1205's numbering
    from commands.act_multi_done import end_target
    from commands.act_multi_end_states import DEFAULT_END_RANGES_PATH, EndStateRanges
    with pytest.raises(ValueError):
        end_target(EndStateRanges(DEFAULT_END_RANGES_PATH), 'Dance.', JOINTS)


def test_a_run_ends_after_three_dones_and_half_a_second_in_the_end_pose():
    watch, clock, policy, engine, stops, reports = watch_for()
    rest, _ = end_pose(TASKS['bin'])
    away = [value + 40 for value in rest]
    watch.begin(TASKS['bin'])
    assert engine.get_action(frame_at(away)) == 'action'     # passed on, and kept
    policy.p = 0.9
    for _ in range(3):                  # done three times in a row, arms away
        assert not watch.check()
        clock.now += 0.2
    assert reports[-1]['confirmed'] and len(reports[-1]['outside']) == 12 and not stops
    for _ in range(3):                  # back in the end pose 0.0, 0.2, 0.4 s: not yet
        engine.get_action(frame_at(rest))   # the control loop's frames keep coming
        assert not watch.check()
        clock.now += 0.2
    engine.get_action(frame_at(rest))
    assert watch.check() and watch.done and stops == [clock.now]
    assert watch.check() and len(stops) == 1        # only once


def test_a_miss_restarts_the_count_and_a_stale_frame_is_not_checked():
    watch, clock, policy, engine, stops, reports = watch_for()
    rest, _ = end_pose(TASKS['table'])
    watch.begin(TASKS['table'])
    engine.get_action(frame_at(rest))
    for p in (0.9, 0.9, 0.5, 0.9, 0.9):
        policy.p = p
        watch.check()
        clock.now += 0.1
    assert reports[-1]['hits'] == 2 and not reports[-1]['confirmed']
    count = len(reports)
    clock.now += 1.0                    # the control loop stopped handing frames
    assert not watch.check() and len(reports) == count


def test_a_task_without_a_range_runs_by_its_duration():
    watch, clock, policy, engine, stops, reports = watch_for()
    watch.begin('Dance.')
    engine.get_action(frame_at([0.0] * 12))
    policy.p = 1.0
    assert not watch.check() and not stops
    assert reports[-1]['enabled'] is False


def test_the_station_says_how_far_the_check_is():
    from arm_station.worker import PolicyWorker
    worker = PolicyWorker.__new__(PolicyWorker)
    import threading
    worker.cond, worker.state, worker.last_end = threading.Condition(), 'RUNNING', ''
    worker.done_check = {'enabled': True, 'probability': 0.42, 'hits': 1, 'need': 3, 'confirmed': False}
    assert worker.done_note() == 'done check 0.42 (1/3 in a row)'
    worker.done_check.update(probability=0.93, confirmed=True, outside=['left_gripper'])
    assert 'waiting for the end pose: left_gripper out' in worker.done_note()
    worker.state, worker.last_end = 'RETURNING', 'task_done'
    assert worker.done_note() == 'task done: the run ended early'
    worker.last_end = 'duration'
    assert worker.done_note() == ''


def test_the_done_threshold_is_a_setting(tmp_path):
    config = multi_config(tmp_path)
    assert config.act_multi_done_threshold == 0.6       # 0.8 rarely latched on our table runs
    assert settings.inference_env(config)['ARM_STATION_ACT_MULTI_DONE_THRESHOLD'] == '0.6'
    path = tmp_path / 'arm.yaml'
    path.write_text('act_multi_done_threshold: 0.7\n')
    assert settings.load(str(path)).act_multi_done_threshold == 0.7
    path.write_text('act_multi_done_threshold: 1.5\n')
    with pytest.raises(ValueError):
        settings.load(str(path))


# ---- tasks follow the model in use ------------------------------------------

def follow_config(tmp_path):
    """SmolVLA in the settings for every step; ACT, SmolVLA FP32 and ACT Multi too."""
    config = multi_config(tmp_path)
    for name in ('table', 'light'):
        config.models[name].instruction = TASKS[name]
    for suffix in ('', '_fp32'):
        for task in ('table', 'light', 'box'):
            config.models[f'vla_{task}{suffix}'] = settings.Policy(
                path=str(checkpoint(tmp_path / f'vla_{task}{suffix}', 'act')),
                instruction=TASKS[task])
    config.operation_models = {'PICK_TO_TRAY': 'vla_table', 'TURN_OFF_LIGHT': 'vla_light'}
    config.policies = {op: config.models[m] for op, m in config.operation_models.items()}
    config.target_models = {'box': 'vla_box'}
    return config


def test_a_step_runs_its_task_in_the_family_in_use(tmp_path):
    config = follow_config(tmp_path)
    follow = lambda op, current, target='': settings.follow_model(
        config, settings.model_for_goal(config, op, target), current)
    # ACT Multi: the other tasks of the same checkpoint (not the other one).
    assert follow('PICK_TO_TRAY', 'act_multi_1206_light') == 'act_multi_1206_table'
    assert follow('PICK_TO_TRAY', 'act_multi_1206_light', 'box') == 'act_multi_1206_box'
    assert follow('TURN_OFF_LIGHT', 'act_multi_1205_bin') == 'act_multi_1205_light'
    # By name: one word apart.
    assert follow('TURN_OFF_LIGHT', 'vla_table_fp32') == 'vla_light_fp32'
    assert follow('TURN_OFF_LIGHT', 'table') == 'light'
    # A family without the task, or nothing in use: no model (no fallback).
    config.models.pop('vla_box_fp32')
    assert follow('PICK_TO_TRAY', 'vla_table_fp32', 'box') == ''
    assert follow('PICK_TO_TRAY', '') == ''
    assert settings.goal_operations(config, '') == {}
    assert settings.goal_operations(config, 'act_multi_1205_bin') == {
        'PICK_TO_TRAY': 'act_multi', 'TURN_OFF_LIGHT': 'act_multi'}
    # Following off: the settings, as before.
    config.follow_loaded_model = False
    assert follow('PICK_TO_TRAY', 'act_multi_1206_light') == 'vla_table'
    assert follow('PICK_TO_TRAY', '') == 'vla_table'
