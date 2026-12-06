"""Tests for the main Jetson's side of the arm Jetson link (no ROS graph)."""

from types import SimpleNamespace

from mlkdrg_control import arm_head_camera, arm_instructions, console_arm
from mlkdrg_control.console_prereq import task_gaps
from mlkdrg_control.robot_state import RobotStateTracker
from mlkdrg_control.task_fsm import TASK_FLOWS
import pytest


class Clock:
    """A clock the test moves by hand."""

    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def test_console_lists_the_models_and_the_loaded_one():
    summary = console_arm.station_summary(station(
        models=['table', 'light', 'bin', 'box'],
        model_types=['act', 'act', '', 'act'],
        model_operations=['PICK_TO_TRAY', 'TURN_OFF_LIGHT', 'DROP_TRASH'],
        operation_models=['table', 'light', 'bin'],
        model_state='READY', loaded_model='box', loaded_operation=''), 0.2)
    assert summary['models'] == {
        'table': 'act', 'light': 'act', 'bin': '', 'box': 'act'}
    assert summary['operation_models']['DROP_TRASH'] == 'bin'
    assert summary['model']['model'] == 'box'
    # An older station loads by operation: each one is a model.
    old = console_arm.station_summary(station(
        model_state='READY', loaded_operation='PICK_TO_TRAY'), 0.2)
    assert old['models'] == {
        'PICK_TO_TRAY': 'smolvla', 'TURN_OFF_LIGHT': '', 'DROP_TRASH': ''}
    assert old['operation_models']['PICK_TO_TRAY'] == 'PICK_TO_TRAY'
    assert old['model']['model'] == 'PICK_TO_TRAY'


def station(**fields):
    """Return an ArmStationStatus stand-in with sensible defaults."""
    values = {
        'state': 'IDLE', 'detail': '', 'operation': '',
        'left_arm_connected': True, 'right_arm_connected': True,
        'left_arm_responding': True, 'right_arm_responding': True,
        'left_wrist_camera_connected': True,
        'right_wrist_camera_connected': True,
        'check_age_s': 4.0, 'head_image_hz': 29.0, 'head_image_age_s': 0.03,
        'operations_ready': ['PICK_TO_TRAY'], 'policy_types': ['smolvla'],
        'stow_pose_set': True, 'arms_stowed': True, 'arms_stowed_valid': True,
        'estop_latched': False, 'main_link_ok': True,
        'finished_count': 0, 'last_operation': '', 'last_success': False,
        'last_error': '',
    }
    values.update(fields)
    return SimpleNamespace(**values)


# ---- arm_instructions --------------------------------------------------

def test_instructions_fill_in_the_object_and_the_place(tmp_path):
    path = tmp_path / 'arm.yaml'
    path.write_text('PICK_TO_TRAY: "Pick the {object} at the {place}."\n'
                    'DROP_TRASH: Drop it.\n')
    table = arm_instructions.load(path)
    assert arm_instructions.instruction(
        table, 'PICK_TO_TRAY', 'pill bottle', 'light_switch') == (
        'Pick the pill bottle at the light switch.')
    assert arm_instructions.instruction(table, 'PICK_TO_TRAY') == (
        'Pick the object at the .')
    assert arm_instructions.instruction(table, 'TURN_OFF_LIGHT') == ''
    assert arm_instructions.load(tmp_path / 'missing.yaml') == {}


def test_instructions_refuse_unknown_operations_and_empty_sentences(tmp_path):
    path = tmp_path / 'arm.yaml'
    path.write_text('PICK_TO_TRAI: Pick it.\n')
    with pytest.raises(ValueError):
        arm_instructions.load(path)
    path.write_text('PICK_TO_TRAY: ""\n')
    with pytest.raises(ValueError):
        arm_instructions.load(path)


def test_a_waypoint_sentence_wins_over_the_operations_own(tmp_path):
    path = tmp_path / 'arm.yaml'
    path.write_text('PICK_TO_TRAY: From the table.\n'
                    'PICK_TO_TRAY@box: From the box.\n')
    table = arm_instructions.load(path)
    assert arm_instructions.instruction(
        table, 'PICK_TO_TRAY', '', 'box') == 'From the box.'
    assert arm_instructions.instruction(
        table, 'PICK_TO_TRAY', '', 'table') == 'From the table.'
    path.write_text('PICK_TO_TRAI@box: From the box.\n')
    with pytest.raises(ValueError):
        arm_instructions.load(path)


def test_the_packaged_instructions_cover_every_operation():
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / 'config' / (
        'arm_instructions.yaml')
    table = arm_instructions.load(path)
    assert {key.split('@')[0] for key in table} == set(
        arm_instructions.OPERATIONS)
    # The four tasks' sentences, as in their training data.
    assert arm_instructions.instruction(table, 'PICK_TO_TRAY', '', 'box') == (
        'Open the box and move the vial from box to platform.')
    assert arm_instructions.instruction(table, 'PICK_TO_TRAY', '', 'table') == (
        'Pick and place the vial from the table to the platform.')


# ---- robot_state -------------------------------------------------------

def test_robot_state_needs_the_arm_jetson_for_the_arms():
    clock = Clock()
    tracker = RobotStateTracker(clock=clock)
    tracker.odom(0.0, 0.0, 0.0)
    state = tracker.state()
    assert state['base_stopped_valid'] and state['base_stopped']
    assert state['safety_ok_valid'] and state['safety_ok']
    # Nothing heard from the arm Jetson: the arms are not known.
    assert not state['arms_stowed_valid']
    tracker.station_status(station())
    assert tracker.state()['arms_stowed_valid']
    assert tracker.state()['arms_stowed']
    # It goes silent: not known again, so the base will not drive.
    clock.now += 2.0
    assert not tracker.state()['arms_stowed_valid']


def test_robot_state_reports_an_arm_at_work_as_not_stowed():
    tracker = RobotStateTracker(clock=Clock())
    tracker.station_status(station(state='RUNNING', arms_stowed=True))
    state = tracker.state()
    assert state['arms_stowed_valid'] and not state['arms_stowed']
    tracker.station_status(station(arms_stowed_valid=False))
    assert not tracker.state()['arms_stowed_valid']


def test_robot_state_lets_the_base_drive_while_the_arm_gets_ready():
    # Off (the default): loading, unloading and moving are all "not stowed".
    tracker = RobotStateTracker(clock=Clock())
    for state in ('LOADING', 'UNLOADING', 'MOVING'):
        tracker.station_status(station(state=state, arms_stowed=True))
        assert not tracker.state()['arms_stowed']
    # Loading or unloading from the stow pose leaves the arms there.
    tracker = RobotStateTracker(clock=Clock(), load_counts_stowed=True)
    for state in ('LOADING', 'UNLOADING'):
        tracker.station_status(station(state=state, arms_stowed=True))
        assert tracker.state()['arms_stowed']
        tracker.station_status(station(state=state, arms_stowed=False))
        assert not tracker.state()['arms_stowed']
    for state in ('MOVING', 'RUNNING', 'HOLDING'):
        tracker.station_status(station(state=state, arms_stowed=True))
        assert not tracker.state()['arms_stowed']
    # On their way to the stow pose, whatever was known before.
    tracker = RobotStateTracker(clock=Clock(), moving_counts_stowed=True)
    tracker.station_status(station(state='MOVING', arms_stowed=False,
                                   arms_stowed_valid=False))
    state = tracker.state()
    assert state['arms_stowed_valid'] and state['arms_stowed']
    # Asleep, the station says what it last read.
    tracker.station_status(station(state='ASLEEP', arms_stowed=True))
    assert tracker.state()['arms_stowed']


def test_console_head_camera_is_off_while_the_arm_sleeps():
    summary = console_arm.station_summary(
        station(state='ASLEEP', head_image_hz=0.0), 0.2, 0.0)
    rows = console_arm.checks(summary, '127.0.0.1', None, 0.0, local=True)
    assert statuses(rows)['arm_head'] == 'off'
    assert statuses(rows)['arm_station'] == 'ok'


def test_console_head_camera_paused_while_preloaded_and_idle():
    """READY with every model loaded asks for no head pictures: not red."""
    summary = console_arm.station_summary(
        station(state='READY', model_state='READY', head_image_hz=0.0),
        0.2, 0.0)
    rows = console_arm.checks(summary, '192.168.50.2', True, 0.0,
                              head_wanted=False)
    assert statuses(rows)['arm_head'] == 'off'
    # Wanted but not sent: the OAK-D side is broken.
    rows = console_arm.checks(summary, '192.168.50.2', True, 0.0,
                              head_wanted=True)
    assert statuses(rows)['arm_head'] == 'error'


def test_robot_state_base_moving_stale_and_stopped():
    clock = Clock()
    tracker = RobotStateTracker(clock=clock)
    tracker.odom(0.2, 0.0, 0.0)
    assert not tracker.state()['base_stopped']
    clock.now += 1.0
    assert not tracker.state()['base_stopped_valid']
    tracker.stop(True)
    assert not tracker.state()['safety_ok']


def test_the_tray_follows_the_arm_jetson_and_the_user():
    clock = Clock()
    tracker = RobotStateTracker(clock=clock)
    # The first status only sets where counting starts.
    tracker.station_status(station(
        finished_count=4, last_operation='PICK_TO_TRAY', last_success=True))
    assert tracker.state()['tray_state'] == 'EMPTY'
    tracker.station_status(station(
        finished_count=5, last_operation='PICK_TO_TRAY', last_success=True))
    assert tracker.state()['tray_state'] == 'LOADED'
    # The same count again changes nothing.
    tracker.station_status(station(
        finished_count=5, last_operation='DROP_TRASH', last_success=True))
    assert tracker.state()['tray_state'] == 'LOADED'
    # The user takes it.
    tracker.task_status('WAIT_TAKE')
    clock.now += 1.0
    tracker.task_status('NAVIGATING')
    state = tracker.state()
    assert state['tray_state'] == 'EMPTY'
    assert state['empty_stable_seconds'] == pytest.approx(0.0)
    # A failed drop leaves it as it is; a good one empties it.
    tracker.task_status('WAIT_LOAD')
    tracker.task_status('NAVIGATING')
    assert tracker.state()['tray_state'] == 'LOADED'
    tracker.station_status(station(
        finished_count=6, last_operation='DROP_TRASH', last_success=False))
    assert tracker.state()['tray_state'] == 'LOADED'
    tracker.station_status(station(
        finished_count=7, last_operation='DROP_TRASH', last_success=True))
    assert tracker.state()['tray_state'] == 'EMPTY'
    # A restarted station counts from 0 again: that is not an operation.
    tracker.station_status(station(
        finished_count=0, last_operation='', last_success=False))
    tracker.station_status(station(
        finished_count=1, last_operation='PICK_TO_TRAY', last_success=True))
    assert tracker.state()['tray_state'] == 'LOADED'


# ---- arm_head_camera ---------------------------------------------------

def test_head_camera_cuts_the_middle_at_the_output_ratio():
    assert arm_head_camera.crop_box(1280, 720, 640, 480) == (160, 0, 960, 720)
    assert arm_head_camera.crop_box(640, 480, 640, 480) == (0, 0, 640, 480)
    assert arm_head_camera.crop_box(640, 640, 640, 480) == (0, 80, 640, 480)


def test_head_camera_picture_has_the_output_size():
    np = pytest.importorskip('numpy')
    pytest.importorskip('cv2')
    wide = np.zeros((720, 1280, 3), dtype=np.uint8)
    assert arm_head_camera.prepare(wide, 640, 480).shape == (480, 640, 3)
    assert arm_head_camera.prepare(
        wide, 640, 480, crop=False).shape == (480, 640, 3)


def test_head_camera_pad_keeps_scale_and_field_of_view():
    np = pytest.importorskip('numpy')
    pytest.importorskip('cv2')
    assert arm_head_camera.pad_box(640, 400, 640, 480) == (0, 40, 640, 400)
    assert arm_head_camera.pad_box(1280, 800, 640, 480) == (0, 40, 640, 400)
    picture = np.full((400, 640, 3), 200, dtype=np.uint8)
    out = arm_head_camera.prepare(picture, 640, 480, fit='pad')
    assert out.shape == (480, 640, 3)
    assert out[:40].max() == 0 and out[440:].max() == 0
    assert (out[40:440] == 200).all()
    with pytest.raises(ValueError):
        arm_head_camera.prepare(picture, 640, 480, fit='zoom')


# ---- console_arm -------------------------------------------------------

def statuses(rows):
    return {row[0]: row[2] for row in rows}


def test_console_tells_cable_from_ros_from_devices():
    # No cable: ping fails and nothing arrives.
    rows = console_arm.checks(None, '192.168.50.2', False, 30.0)
    assert statuses(rows) == {'arm_net': 'error', 'arm_station': 'error'}
    # Ping works, no status: the hint is about ROS, not the cable.
    rows = console_arm.checks(None, '192.168.50.2', True, 30.0)
    assert statuses(rows)['arm_net'] == 'ok'
    assert 'ROS_DOMAIN_ID' in rows[1][4]
    # All there.
    summary = console_arm.station_summary(station(), 0.2, 0.01)
    found = statuses(console_arm.checks(summary, 'h', True, 30.0))
    assert set(found.values()) == {'ok'}
    assert {'arm_left', 'arm_right', 'wrist_left', 'wrist_right',
            'arm_head', 'arm_policy'} <= set(found)


def test_console_names_each_device_the_arm_jetson_misses():
    summary = console_arm.station_summary(station(
        left_arm_connected=False, right_arm_responding=False,
        right_wrist_camera_connected=False, head_image_hz=1.0,
        operations_ready=[], policy_types=[], stow_pose_set=False,
        main_link_ok=False, state='HOLDING', estop_latched=True,
    ), 0.2, 2.0)
    found = statuses(console_arm.checks(summary, 'h', True, 30.0))
    assert found['arm_left'] == 'error' and found['arm_right'] == 'error'
    assert found['wrist_left'] == 'ok' and found['wrist_right'] == 'error'
    assert found['arm_head'] == 'warn' and found['arm_policy'] == 'error'
    assert found['arm_stow'] == 'warn' and found['arm_clock'] == 'warn'
    assert found['arm_back'] == 'error' and found['arm_station'] == 'error'
    # Not sent from here at all.
    found = statuses(console_arm.checks(summary, 'h', True, 0.0))
    assert found['arm_head'] == 'error'


def test_console_local_station_has_no_network_or_clock_rows():
    # arm:=local: not started yet, no ping row, a hint about this Jetson.
    rows = console_arm.checks(None, '127.0.0.1', None, 30.0, local=True)
    assert statuses(rows) == {'arm_station': 'error'}
    assert 'arm_local.yaml' in rows[0][4]
    # Running, with a large "skew" that must not count here.
    summary = console_arm.station_summary(station(), 0.2, 2.0)
    found = statuses(console_arm.checks(summary, '127.0.0.1', None, 30.0,
                                        local=True))
    assert 'arm_net' not in found and 'arm_clock' not in found
    assert set(found.values()) == {'ok'}


def test_console_reads_the_arm_prerequisites_from_the_station():
    assert console_arm.prerequisites(None)['error']
    stale = console_arm.station_summary(station(), 5.0)
    assert console_arm.prerequisites(stale)['operations']['PICK_TO_TRAY'] == 0
    fresh = console_arm.station_summary(station(), 0.1)
    arm = console_arm.prerequisites(fresh)
    assert arm == {'stow': True, 'error': '', 'loaded': None, 'operations': {
        'PICK_TO_TRAY': 1, 'TURN_OFF_LIGHT': 0, 'DROP_TRASH': 0}}
    assert fresh['operations']['PICK_TO_TRAY'] == 'smolvla'
    assert task_gaps(TASK_FLOWS['FETCH_BOX'], arm, []) == []
    assert task_gaps(TASK_FLOWS['THROW_TRASH'], arm, []) == [
        ('motion', 'DROP_TRASH')]


def test_pinger_reports_the_exit_code():
    answers = SimpleNamespace(returncode=0)
    pinger = console_arm.Pinger('h', run=lambda *a, **k: answers)
    assert pinger.once()
    answers.returncode = 1
    assert not pinger.once()
    assert not console_arm.Pinger('', run=lambda *a, **k: answers).once()

    def broken(*_args, **_kwargs):
        raise OSError('no ping')
    assert not console_arm.Pinger('h', run=broken).once()


def test_a_camera_at_the_limit_is_not_thinned_by_its_jitter():
    period = 1.0 / 30.0

    def sent(times):
        count, next_due = 0, 0.0
        for now in times:
            send, next_due = arm_head_camera.due(now, next_due, period)
            count += send
        return count

    # 30 Hz with +-5 ms jitter: every frame goes.
    assert sent([1 + i * period + (0.005 if i % 2 else -0.005)
                 for i in range(300)]) == 300
    # Faster cameras are thinned to 30 Hz.
    assert 299 <= sent([1 + i / 60.0 for i in range(600)]) <= 301
    assert 299 <= sent([1 + i / 45.0 for i in range(450)]) <= 301
    # After a gap it does not catch up with a burst.
    assert sent([1.0, 5.0, 5.001, 5.002]) == 2


def test_console_reads_the_loaded_policy_from_the_status():
    # An older station: no policy worker.
    assert console_arm.station_summary(station(), 0.2)['model']['state'] == ''
    summary = console_arm.station_summary(station(
        model_state='RUNNING', loaded_operation='PICK_TO_TRAY',
        loaded_policy_type='act', load_s=1.62, gpu_mem_mb=217.4,
        worker_rss_mb=1928.0, worker_cpu_percent=72.0, inference_ms=135.6,
        inference_hz=0.5, control_hz=28.0, run_elapsed_s=3.04,
        run_duration_s=60.0, instruction='Pick it.', load_blocker='',
        start_blocker='ARM_BUSY'), 0.2)
    model = summary['model']
    assert model['state'] == 'RUNNING' and model['operation'] == 'PICK_TO_TRAY'
    assert model['gpu_mb'] == 217 and model['elapsed_s'] == 3.0
    assert model['load_s'] == 1.6 and model['start_blocker'] == 'ARM_BUSY'
    idle = console_arm.station_summary(station(
        model_state='UNLOADED', load_s=-1.0, run_elapsed_s=-1.0), 0.2)
    assert idle['model']['load_s'] is None
    assert idle['model']['elapsed_s'] is None


def test_jetson_summary_freshness_and_skew():
    from mlkdrg_control import console_arm
    assert console_arm.jetson_summary(None, 10.0, 100.0) == {
        'seen': False, 'fresh': False}
    page = console_arm.jetson_summary(
        (9.0, {'time': 100.5, 'cpu': {'percent': 12}}), 10.0, 100.0)
    assert page['fresh'] and page['skew_s'] == 0.5
    assert page['cpu'] == {'percent': 12}
    stale = console_arm.jetson_summary((1.0, {}), 10.0, 100.0)
    assert stale['seen'] and not stale['fresh'] and stale['skew_s'] is None
