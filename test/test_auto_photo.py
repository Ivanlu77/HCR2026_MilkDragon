"""Tests for auto_photo: the views around the object and the drive step."""

import math

from mlkdrg_control.auto_photo import (
    centre_depth,
    drive_command,
    reached,
    travel,
    view_grid,
    view_pose,
)
import numpy as np
import pytest


def test_grid_counts_and_snake_order():
    views = view_grid(1.0, 1.0, 3, 30.0, 2, 10.0)
    assert len(views) == 3 * 5 * 3
    distances = sorted({round(v[0], 3) for v in views})
    assert distances == [1.0, 1.5, 2.0]
    # Along the arc one way at the first distance, back at the next.
    first_row = [v[1] for v in views if v[0] == 1.0][::3]
    second_row = [v[1] for v in views if round(v[0], 3) == 1.5][::3]
    assert first_row == sorted(first_row)
    assert second_row == sorted(second_row, reverse=True)


def test_grid_without_arc_or_aim_is_one_line_of_distances():
    assert view_grid(0.8, 0.4, 2, 30.0, 0, 0.0) == [
        (0.8, 0.0, 0.0), (1.2000000000000002, 0.0, 0.0)]


def test_straight_ahead_view_backs_up_and_faces_the_object():
    start = (1.0, 2.0, math.pi / 2)      # facing +y, object at (1, 3)
    x, y, yaw = view_pose(start, 1.0, (1.5, 0.0, 0.0))
    assert (x, y, yaw) == pytest.approx((1.0, 1.5, math.pi / 2))


def test_side_view_stays_at_the_same_distance_and_faces_the_object():
    start = (0.0, 0.0, 0.0)              # object at (1, 0)
    view = (1.0, math.radians(30), 0.0)
    x, y, yaw = view_pose(start, 1.0, view)
    assert math.hypot(1.0 - x, 0.0 - y) == pytest.approx(1.0)
    assert math.atan2(0.0 - y, 1.0 - x) == pytest.approx(yaw)
    assert y < 0                          # + side: to the object's right


def test_aim_turns_the_camera_off_the_object_without_moving():
    start = (0.0, 0.0, 0.0)
    plain = view_pose(start, 1.0, (1.0, 0.0, 0.0))
    aimed = view_pose(start, 1.0, (1.0, 0.0, math.radians(10)))
    assert aimed[:2] == pytest.approx(plain[:2])
    assert aimed[2] == pytest.approx(math.radians(10))


def test_travel_is_distance_from_start():
    assert travel((0.0, 0.0, 0.0), (0.3, 0.4, 1.0)) == pytest.approx(0.5)


def test_drive_command_is_in_the_base_frame_and_capped():
    # Base faces +y; target 1 m further along +y: drive straight forward.
    vx, vy, wz = drive_command((0.0, 0.0, math.pi / 2),
                               (0.0, 1.0, math.pi / 2), 0.12, 0.4)
    assert (vx, vy, wz) == pytest.approx((0.12, 0.0, 0.0))
    # Target to the left of the base: strafe left (+y).
    vx, vy, _ = drive_command((0.0, 0.0, 0.0), (0.0, 0.5, 0.0), 0.12, 0.4)
    assert vx == pytest.approx(0.0, abs=1e-9) and vy == pytest.approx(0.12)
    # Large heading error: turn at the cap, the right way.
    _, _, wz = drive_command((0.0, 0.0, 0.0), (0.0, 0.0, -2.0), 0.12, 0.4)
    assert wz == pytest.approx(-0.4)


def test_drive_command_keeps_a_floor_for_small_errors():
    vx, _, wz = drive_command((0.0, 0.0, 0.0), (0.01, 0.0, 0.01), 0.12, 0.4)
    assert vx == pytest.approx(0.03)
    assert wz == pytest.approx(0.08)


def test_reached_uses_both_tolerances():
    target = (1.0, 0.0, 0.0)
    assert reached((0.98, 0.0, 0.01), target, 0.03, 0.035)
    assert not reached((0.9, 0.0, 0.0), target, 0.03, 0.035)
    assert not reached((1.0, 0.0, 0.2), target, 0.03, 0.035)


def test_centre_depth_median_of_the_middle_ignoring_holes():
    depth = np.zeros((100, 100), dtype=np.uint16)
    depth[40:60, 40:60] = 1500
    depth[50, 50] = 0
    assert centre_depth(depth) == pytest.approx(1.5)
    assert centre_depth(np.zeros((100, 100), dtype=np.uint16)) is None
