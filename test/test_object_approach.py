"""Tests for object_approach: tracking, hysteresis, control, reference."""

from mlkdrg_control.object_approach import (
    ApproachGoal,
    Axis,
    control,
    load_reference,
    ObjectTracker,
    save_reference,
)
import pytest

P = {'centre_first_m': 0.05, 'min_depth_m': 0.30}


def axes():
    return (Axis(0.5, 0.01, 0.02, 0.012, 0.04),
            Axis(0.5, 0.01, 0.02, 0.012, 0.04))


# --- ObjectTracker ---------------------------------------------------------

def test_tracker_needs_min_samples_before_estimating():
    t = ObjectTracker(min_samples=3)
    t.update(0.0, 0.60, 0.0)
    t.update(0.1, 0.61, 0.0)
    assert t.estimate(0.1) is None
    t.update(0.2, 0.59, 0.0)
    depth, lateral, n = t.estimate(0.2)
    assert n == 3 and depth == pytest.approx(0.60)


def test_tracker_median_removes_depth_noise():
    t = ObjectTracker()
    for i, d in enumerate([0.43, 0.45, 0.41, 0.44, 0.42]):
        t.update(i * 0.1, d, 0.0)
    assert t.estimate(0.4)[0] == pytest.approx(0.43)


def test_tracker_rejects_single_outlier():
    t = ObjectTracker()
    for i in range(4):
        t.update(i * 0.1, 0.60, 0.0)
    assert t.update(0.4, 1.50, 0.0) == 'rejected'
    assert t.estimate(0.4)[0] == pytest.approx(0.60)


def test_tracker_relocks_when_object_really_moved():
    t = ObjectTracker(relock_count=3)
    for i in range(4):
        t.update(i * 0.1, 0.60, 0.0)
    results = [t.update(0.4 + i * 0.1, 1.00, 0.20) for i in range(3)]
    assert results == ['rejected', 'rejected', 'relocked']
    assert t.estimate(0.6)[0] == pytest.approx(1.00)


def test_tracker_goes_stale_without_detections():
    t = ObjectTracker(window_s=1.0)
    for i in range(3):
        t.update(i * 0.1, 0.60, 0.0)
    assert t.estimate(0.5) is not None
    assert t.estimate(1.5) is None          # nothing recent: hold still
    assert t.age(1.5) == pytest.approx(1.3)


# --- Axis hysteresis -------------------------------------------------------

def test_axis_settles_tight_and_restarts_only_beyond_start_band():
    a = Axis(0.5, 0.01, 0.02, 0.012, 0.04)
    assert a.command(0.05) > 0.0
    assert a.command(0.008) == 0.0          # inside stop band: settled
    assert a.command(0.015) == 0.0          # noise inside start band
    assert a.command(0.025) > 0.0           # beyond start band: moves


def test_axis_min_and_max_command():
    a = Axis(0.5, 0.01, 0.02, 0.012, 0.04)
    assert a.command(0.015) == pytest.approx(0.012)
    assert a.command(-1.0) == pytest.approx(-0.04)


# --- control ---------------------------------------------------------------

def test_object_left_of_centre_strafes_left_only():
    strafe, drive = axes()
    vx, vy, phase = control(1.0, 0.20, 0.43, strafe, drive, P)
    assert phase == 'centring' and vx == 0.0 and vy == pytest.approx(0.04)


def test_object_right_of_centre_strafes_right():
    strafe, drive = axes()
    _, vy, _ = control(0.43, -0.10, 0.43, strafe, drive, P)
    assert vy < 0.0


def test_centred_and_too_far_drives_forward():
    strafe, drive = axes()
    vx, vy, phase = control(1.0, 0.0, 0.43, strafe, drive, P)
    assert phase == 'depth' and vx == pytest.approx(0.04) and vy == 0.0


def test_reaches_within_one_centimetre():
    strafe, drive = axes()
    # 2.2 cm short (the old deadband stopped here): still drives.
    vx, _, _ = control(0.448, 0.0, 0.426, strafe, drive, P)
    assert vx > 0.0
    assert control(0.432, 0.0, 0.426, strafe, drive, P)[2] == 'at target'


def test_holds_the_saved_sideways_offset():
    """At home the box is off to one side: that offset is the target."""
    strafe, drive = axes()
    # Saved 24 cm right of centre, seen in the middle: slide left (+y)
    # so the box moves right in the image.
    _, vy, phase = control(0.79, 0.0, 0.79, strafe, drive, P, -0.24)
    assert vy > 0.0 and phase == 'centring'
    strafe, drive = axes()
    assert control(0.79, -0.24, 0.79, strafe, drive, P, -0.24)[2] == (
        'at target')


def test_never_drives_closer_than_min_depth():
    strafe, drive = axes()
    vx, _, _ = control(0.45, 0.0, 0.30, strafe, drive,
                       dict(P, min_depth_m=0.5))
    assert vx == 0.0


# --- reference file --------------------------------------------------------

def test_reference_round_trip(tmp_path):
    path = tmp_path / 'ref.yaml'
    save_reference(path, 'bottle', 0.4265, 0.004, (270, 24, 354, 297), 6)
    assert load_reference(path) == (
        'bottle', pytest.approx(0.4265), pytest.approx(0.004))


def test_reads_first_capture_format(tmp_path):
    path = tmp_path / 'old.yaml'
    path.write_text('label: bottle\ndepth_m: 0.4265  # c\n'
                    'bearing_rad: 0.00976\nbox_px: [1, 2, 3, 4]\n')
    # No offset saved: hold the object in the middle of the image.
    assert load_reference(path) == ('bottle', pytest.approx(0.4265), 0.0)


# --- ApproachGoal ----------------------------------------------------------

def goal():
    return ApproachGoal(100.0, timeout_s=60.0, settle_s=1.0, lost_fail_s=5.0)


def test_goal_is_done_after_staying_at_the_target():
    g = goal()
    assert g.update(100.1, 'centring', 0.0) == ''
    assert g.update(103.0, 'at target', 0.0) == ''
    assert g.update(103.9, 'at target', 0.0) == ''
    assert g.update(104.0, 'at target', 0.0) == 'DONE'


def test_goal_settle_time_restarts_when_the_base_moves_again():
    g = goal()
    g.update(103.0, 'at target', 0.0)
    assert g.update(103.5, 'depth', 0.0) == ''
    assert g.update(104.2, 'at target', 0.0) == ''
    assert g.update(105.2, 'at target', 0.0) == 'DONE'


def test_goal_fails_when_the_object_stays_unseen():
    g = goal()
    # Never seen at all: the time counts from the start of the goal.
    assert g.update(104.9, None, float('inf')) == ''
    assert g.update(105.0, None, float('inf')) == 'OBJECT_LOST'
    # Seen, then lost.
    g = goal()
    assert g.update(110.0, 'depth', 0.1) == ''
    assert g.update(113.0, None, 3.0) == ''
    assert g.update(115.1, None, 5.1) == 'OBJECT_LOST'


def test_goal_times_out():
    g = goal()
    assert g.update(159.9, 'depth', 0.0) == ''
    assert g.update(160.0, 'depth', 0.0) == 'TIMEOUT'
