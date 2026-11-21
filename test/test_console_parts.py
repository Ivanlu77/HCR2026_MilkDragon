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


def test_load_reads_cpu_share_and_memory(tmp_path):
    from mlkdrg_control import console_load
    (tmp_path / 'meminfo').write_text(
        'MemTotal:  8000 kB\nMemFree: 1000 kB\nMemAvailable:  2000 kB\n')
    (tmp_path / 'stat').write_text(
        'cpu  100 0 100 800 0 0 0 0 0 0\ncpu0 1\ncpu1 1\n')
    load = console_load.Load(tmp_path)
    first = load.read()
    assert first['cpu_percent'] is None and first['cores'] == 2
    assert first['mem_used'] == 6000 * 1024 and first['mem_percent'] == 75.0
    # 100 more busy jiffies out of 400: a quarter.
    (tmp_path / 'stat').write_text(
        'cpu  200 0 100 1100 0 0 0 0 0 0\ncpu0 1\ncpu1 1\n')
    assert load.read()['cpu_percent'] == 25.0
    assert console_load.Load(tmp_path / 'none').read()['cpu_percent'] is None


def test_oak_devices_reads_link_speed_by_serial(tmp_path):
    from mlkdrg_control import oak_devices
    for name, product, speed, serial in (
            ('2-1.2', 'f63b', '5000', oak_devices.GAZE_OAK),
            ('1-2.1.4.1', '2485', '480', '03e72485'),
            ('1-3', '0bda', '480', oak_devices.NAV_OAK)):   # not an OAK
        folder = tmp_path / name
        folder.mkdir()
        (folder / 'idVendor').write_text('03e7\n' if product != '0bda'
                                         else '0bda\n')
        (folder / 'idProduct').write_text(product)
        (folder / 'speed').write_text(speed + '\n')
        (folder / 'serial').write_text(serial + '\n')
    assert oak_devices.usb_speed(oak_devices.GAZE_OAK, tmp_path) == 5000
    # The navigation camera is not open: only its boot loader shows.
    assert oak_devices.usb_speed(oak_devices.NAV_OAK, tmp_path) is None
    assert oak_devices.NAV_OAK != oak_devices.GAZE_OAK


def test_the_navigation_driver_opens_the_navigation_oak():
    from pathlib import Path

    from mlkdrg_control import oak_devices
    import yaml
    config = yaml.safe_load((Path(__file__).parents[1] / 'config'
                             / 'oakd_slam.yaml').read_text())
    driver = config['/oak']['ros__parameters']['driver']
    assert str(driver['i_device_id']) == oak_devices.NAV_OAK


def test_wake_turn_tool_runs_the_turn_demo_from_the_checkout():
    from mlkdrg_control import console_tools
    from mlkdrg_control.debug_console import WAKE_TURN_SCRIPT
    assert console_tools.TOOLS['wake_turn']['executable'] == '@wake_turn'
    assert WAKE_TURN_SCRIPT.name == 'turn_demo.py'
    assert WAKE_TURN_SCRIPT.is_file()


def test_wake_turn_lines_say_how_sure_the_robot_was(capsys):
    import sys
    from mlkdrg_control.debug_console import WAKE_TURN_SCRIPT
    sys.path.insert(0, str(WAKE_TURN_SCRIPT.parent))
    import turn_demo
    records = [
        {'turn_to_deg': 45.2, 'wake_event': {
            'wake_word': 'MilkDragon', 'doa_confidence': 0.97,
            'score': 0.41}},
        {'turn_to_deg': None, 'wake_event': {
            'wake_word': 'hey_nailong', 'doa_confidence': 0.33}},
    ]
    turn_demo.follow_wakes = lambda: iter(records)
    turn_demo.wake_loop(lambda degrees: (degrees, ''), 10.0)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith('WAKE MilkDragon +45 deg')
    assert 'word score 0.41' in lines[0]
    assert lines[1] == 'TURNED +45 of +45'
    assert lines[2].startswith('NODIR hey_nailong')
    assert 'confidence 0.33' in lines[2]
