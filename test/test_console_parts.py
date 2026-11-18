"""Tests for the console's ROS-free parts: files, tools, pictures."""

import sys
import time

from mlkdrg_control import (
    arm_motions,
    console_camera,
    console_prereq,
    console_tools,
    robot_env,
)
from mlkdrg_control.task_fsm import TASK_FLOWS
import pytest


def test_arm_state_counts_taught_poses(tmp_path):
    path = tmp_path / 'motions.yaml'
    assert console_prereq.arm_state(path) == {
        'stow': False, 'error': '',
        'operations': {name: 0 for name in arm_motions.OPERATIONS},
    }
    arm_motions.save({'stow': [0.0] * 6, 'operations': {
        'PICK_TO_TRAY': [[1.0] * 6, [2.0] * 6]}}, path)
    state = console_prereq.arm_state(path)
    assert state['stow'] and state['operations']['PICK_TO_TRAY'] == 2
    assert state['operations']['DROP_TRASH'] == 0
    path.write_text('stow: [1, 2]\n')
    assert console_prereq.arm_state(path)['error']


def test_align_state_reads_slots_models_and_references(tmp_path):
    slots = tmp_path / 'slots.yaml'
    slots.write_text(
        'model: m.pt\nslots:\n  box: {target: cardboard_box}\n'
        '  table: {target: pill_bottle}\n  bin: {target: ""}\n')
    (tmp_path / 'm.pt').write_bytes(b'not a zip')   # counts as having it
    (tmp_path / 'mlkdrg_object_reference_box.yaml').write_text(
        'label: cardboard_box\ndepth_m: 0.5200   # forward\n')
    state = console_prereq.align_state(slots, [tmp_path], tmp_path)
    assert [s['slot'] for s in state] == ['box', 'table', 'bin']
    assert state[0]['ready'] and state[0]['depth_m'] == pytest.approx(0.52)
    assert state[1]['ready'] and state[1]['depth_m'] is None
    assert not state[2]['ready'] and state[2]['why'] == 'no target'
    assert console_prereq.align_state(tmp_path / 'none', [], tmp_path) == []


def test_task_gaps_name_what_a_run_would_fail_on():
    arm = {'stow': False, 'operations': {'PICK_TO_TRAY': 3}}
    slots = [
        {'slot': 'box', 'ready': True, 'depth_m': None},
        {'slot': 'light_switch', 'ready': False, 'depth_m': None},
    ]
    assert console_prereq.task_gaps(TASK_FLOWS['FETCH_BOX'], arm, slots) == [
        ('stow', ''), ('reference', 'box')]
    # An object the detector does not know is skipped, not a failure.
    assert console_prereq.task_gaps(
        TASK_FLOWS['TURN_OFF_LIGHT'], dict(arm, stow=True), slots,
    ) == [('motion', 'TURN_OFF_LIGHT')]
    ready = {'stow': True, 'operations': {'PICK_TO_TRAY': 1}}
    slots[0]['depth_m'] = 0.5
    assert console_prereq.task_gaps(TASK_FLOWS['FETCH_BOX'], ready, slots) == []


def test_robot_env_keeps_the_other_lines(tmp_path):
    path = tmp_path / 'robot.env'
    assert robot_env.read(path) == robot_env.DEFAULTS
    path.write_text('# mine\nMLKDRG_MODE=mapping  # for now\nOTHER=1\n'
                    'MLKDRG_ARGS="console_host:=0.0.0.0"\n')
    assert robot_env.read(path)['MLKDRG_MODE'] == 'mapping'
    assert robot_env.read(path)['MLKDRG_ARGS'] == 'console_host:=0.0.0.0'
    robot_env.write({'MLKDRG_MODE': 'task', 'MLKDRG_ARM': 'sim',
                     'MLKDRG_ARGS': 'voice:=false map:=lab'}, path)
    text = path.read_text()
    assert '# mine' in text and 'OTHER=1' in text
    assert robot_env.read(path) == {
        'MLKDRG_MODE': 'task', 'MLKDRG_ARM': 'sim',
        'MLKDRG_HARDWARE': 'true', 'MLKDRG_ARGS': 'voice:=false map:=lab'}


@pytest.mark.parametrize('settings', [
    {'MLKDRG_MODE': 'fly'}, {'PATH': '/tmp'}, {'MLKDRG_HARDWARE': 'yes'},
    {'MLKDRG_ARGS': 'rm -rf'}, {'MLKDRG_ARGS': 'a:=$(reboot)'},
    {'MLKDRG_ARGS': 'a:=1; reboot'}, {'MLKDRG_ARGS': 'x:="1"'},
])
def test_robot_env_refuses_what_the_service_script_would_misread(
        settings, tmp_path):
    with pytest.raises(ValueError):
        robot_env.write(settings, tmp_path / 'robot.env')
    assert not (tmp_path / 'robot.env').exists()


def test_tool_arguments_are_checked():
    assert console_tools.arguments('direction', {}) == []
    assert console_tools.arguments(
        'mouse_distance', {'counts': '12000', 'direction': -1},
    ) == ['--ros-args', '-p', 'counts:=12000', '-p', 'direction:=-1']
    for values in ({'counts': 10 ** 9}, {'counts': '1; reboot'},
                   {'speed': 1}):
        with pytest.raises(ValueError):
            console_tools.arguments('mouse_distance', values)
    assert console_tools.positional('record', {
        'dataset': 'ivan/light_01', 'task': 'Turn off the light.',
    }) == ['ivan/light_01', 'Turn off the light.']
    for texts in ({}, {'dataset': '../x', 'task': 'a'},
                  {'dataset': 'a/b', 'task': ''}):
        with pytest.raises(ValueError):
            console_tools.positional('record', texts)


def test_tool_runner_keeps_the_output_and_stops_with_ctrl_c():
    script = ('import time, sys\nprint("ready", flush=True)\n'
              'try:\n    time.sleep(30)\n'
              'except KeyboardInterrupt:\n    print("stopped the base")\n')
    runner = console_tools.ToolRunner(
        lambda executable: [sys.executable, '-c', script])
    assert runner.start('nothing') == 'UNKNOWN_TOOL'
    assert runner.start('direction') == ''
    assert runner.start('mouse_rotation') == 'TOOL_RUNNING'
    end = time.monotonic() + 5
    while 'ready' not in runner.state()['lines'] and time.monotonic() < end:
        time.sleep(0.02)
    assert runner.state()['running'] == 'direction'
    runner.stop()
    end = time.monotonic() + 5
    while (not runner.state()['lines'][-1].startswith('[finished')
           and time.monotonic() < end):
        time.sleep(0.02)
    state = runner.state()
    assert state['running'] == '' and state['last'] == 'direction'
    assert 'stopped the base' in state['lines']


def test_raw_pictures_become_jpeg():
    pytest.importorskip('cv2')
    data = bytes(range(256)) * 3 * 4        # 32 x 8, three channels
    jpeg = console_camera.to_jpeg(32, 8, 'rgb8', 96, data)
    assert jpeg[:2] == b'\xff\xd8'
    assert console_camera.to_jpeg(32, 8, 'mono8', 32, data)[:2] == b'\xff\xd8'
    # Padded rows (step wider than the picture) are handled.
    assert console_camera.to_jpeg(30, 8, 'bgr8', 96, data)[:2] == b'\xff\xd8'
    assert console_camera.to_jpeg(32, 8, '32FC1', 128, data) is None
    assert console_camera.to_jpeg(32, 80, 'rgb8', 96, data) is None


def test_training_photos_are_saved_full_size_per_object(tmp_path):
    """A photo lands in its object's folder at full size; names are checked."""
    cv2 = pytest.importorskip('cv2')
    data = bytes(range(256)) * 12           # 32 x 32 x 3 bytes
    first = console_camera.save_photo(tmp_path, 'Dragon_Drawing', 32, 32,
                                      'rgb8', 96, data, when=1000.5)
    again = console_camera.save_photo(tmp_path, 'dragon_drawing', 32, 32,
                                      'rgb8', 96, data, when=1000.5)
    assert first.parent == again.parent == tmp_path / 'dragon_drawing'
    assert first != again                   # same moment, both kept
    assert cv2.imread(str(first)).shape == (32, 32, 3)
    assert console_camera.photo_counts(tmp_path) == {'dragon_drawing': 2}
    assert console_camera.photo_counts(tmp_path / 'none') == {}
    for bad in ('', 'two words', '../up', 'x' * 41, None):
        with pytest.raises(ValueError):
            console_camera.photo_object(bad)
    assert console_camera.save_photo(tmp_path, 'box', 32, 8, '32FC1', 128,
                                     bytes(1024)) is None
