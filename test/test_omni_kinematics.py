"""Tests for the omni kinematics and pose integration helpers."""

import math

from mlkdrg_control.omni_kinematics import (
    body_to_wheel,
    integrate_pose,
    normalize_angle,
    raw_speed_to_angular,
    tick_delta,
    ticks_to_raw_speed,
    velocity_covariance,
    wheel_matrix,
    wheel_to_body,
)

import numpy as np

import pytest


ANGLES = [math.radians(a) for a in (150.0, -90.0, 30.0)]
BASE_RADIUS = 0.125


@pytest.fixture
def matrix():
    """Return the drive matrix for the default wheel layout."""
    return wheel_matrix(ANGLES, BASE_RADIUS)


def test_wheel_matrix_matches_drive_equations(matrix):
    """Each row must be (cos a, sin a, base_radius) as the drive uses."""
    for row, angle in zip(matrix, ANGLES):
        assert row[0] == pytest.approx(math.cos(angle))
        assert row[1] == pytest.approx(math.sin(angle))
        assert row[2] == pytest.approx(BASE_RADIUS)


def test_wheel_matrix_rejects_degenerate_layouts():
    """Three identical wheel angles cannot span the body velocities."""
    with pytest.raises(ValueError):
        wheel_matrix([0.0, 0.0, 0.0], BASE_RADIUS)
    with pytest.raises(ValueError):
        wheel_matrix(ANGLES, 0.0)
    with pytest.raises(ValueError):
        wheel_matrix(ANGLES[:2], BASE_RADIUS)


def test_forward_and_inverse_kinematics_round_trip(matrix):
    """Odometry must invert the drive exactly for any body velocity."""
    inverse = np.linalg.inv(matrix)
    for velocity in [
        (0.2, 0.0, 0.0),
        (0.0, 0.15, 0.0),
        (0.0, 0.0, 1.1),
        (0.12, -0.08, 0.6),
        (-0.05, 0.03, -0.9),
    ]:
        wheels = body_to_wheel(matrix, velocity)
        recovered = wheel_to_body(inverse, wheels)
        assert recovered == pytest.approx(np.array(velocity), abs=1e-12)


def test_pure_rotation_drives_all_wheels_equally(matrix):
    """Spinning in place is the same tangential speed on every wheel."""
    wheels = body_to_wheel(matrix, (0.0, 0.0, 1.0))
    assert wheels == pytest.approx(np.full(3, BASE_RADIUS))


def test_forward_motion_leaves_the_back_wheel_still(matrix):
    """The wheel mounted at -90 degrees cannot help drive along +X."""
    wheels = body_to_wheel(matrix, (0.3, 0.0, 0.0))
    assert wheels[1] == pytest.approx(0.0, abs=1e-12)
    assert wheels[0] == pytest.approx(-wheels[2])


def test_body_to_wheel_rejects_bad_input(matrix):
    """Non-finite or wrongly shaped velocities must be refused."""
    with pytest.raises(ValueError):
        body_to_wheel(matrix, (0.1, 0.1))
    with pytest.raises(ValueError):
        body_to_wheel(matrix, (float('nan'), 0.0, 0.0))


def test_raw_speed_conversions_round_trip():
    """Register units and rad/s must convert back and forth."""
    for angular in (-30.0, -1.0, 0.0, 2.5, 48.0):
        raw = ticks_to_raw_speed(angular)
        assert raw_speed_to_angular(raw) == pytest.approx(angular)
    # One revolution per second is one full encoder range per second.
    assert ticks_to_raw_speed(2.0 * math.pi) == pytest.approx(4096.0)


def test_tick_delta_handles_the_encoder_wrap():
    """Motion across the 4095/0 boundary must stay small and signed."""
    assert tick_delta(100, 150) == 50
    assert tick_delta(150, 100) == -50
    assert tick_delta(4090, 10) == 16
    assert tick_delta(10, 4090) == -16
    assert tick_delta(0, 0) == 0
    # Exactly half a revolution is the ambiguous case; it resolves
    # negative, which is the documented convention.
    assert tick_delta(0, 2048) == -2048


def test_normalize_angle_wraps_into_pi_range():
    """Angles must land in [-pi, pi)."""
    assert normalize_angle(0.0) == pytest.approx(0.0)
    assert normalize_angle(3.0 * math.pi) == pytest.approx(-math.pi)
    assert normalize_angle(-3.0 * math.pi) == pytest.approx(-math.pi)
    assert normalize_angle(math.pi / 2) == pytest.approx(math.pi / 2)


def test_integrate_pose_straight_line():
    """With no rotation the step is a plain translation."""
    pose = integrate_pose((0.0, 0.0, 0.0), (0.5, 0.0, 0.0), 2.0)
    assert pose == pytest.approx((1.0, 0.0, 0.0))


def test_integrate_pose_rotation_in_place_does_not_translate():
    """Spinning with zero linear velocity must not move the origin."""
    pose = integrate_pose((1.0, 2.0, 0.0), (0.0, 0.0, 1.0), 0.5)
    assert pose[0] == pytest.approx(1.0)
    assert pose[1] == pytest.approx(2.0)
    assert pose[2] == pytest.approx(0.5)


def test_integrate_pose_traces_an_exact_circle():
    """
    Constant v and w must close a circle of radius v/w exactly.

    This is what separates the SE(2) exponential from a Euler step: after
    a full revolution the robot must be back where it started, not
    displaced by an integration error.
    """
    speed, rate = 0.2, 0.8
    steps = 400
    period = 2.0 * math.pi / rate
    dt = period / steps

    pose = (0.0, 0.0, 0.0)
    for _ in range(steps):
        pose = integrate_pose(pose, (speed, 0.0, rate), dt)

    assert pose[0] == pytest.approx(0.0, abs=1e-9)
    assert pose[1] == pytest.approx(0.0, abs=1e-9)
    assert pose[2] == pytest.approx(0.0, abs=1e-9)


def test_integrate_pose_arc_matches_closed_form():
    """A single large arc step must match the analytic solution."""
    speed, rate, dt = 0.3, 0.9, 1.4
    pose = integrate_pose((0.0, 0.0, 0.0), (speed, 0.0, rate), dt)
    radius = speed / rate
    expected = (
        radius * math.sin(rate * dt),
        radius * (1.0 - math.cos(rate * dt)),
        rate * dt,
    )
    assert pose == pytest.approx(expected)


def test_integrate_pose_tiny_rotation_stays_finite():
    """The small-angle branch must not divide by zero."""
    pose = integrate_pose((0.0, 0.0, 0.0), (0.1, 0.0, 1e-15), 0.02)
    assert all(math.isfinite(value) for value in pose)
    assert pose[0] == pytest.approx(0.002)


def test_integrate_pose_respects_starting_heading():
    """Body-frame motion must be rotated into the odom frame."""
    pose = integrate_pose((0.0, 0.0, math.pi / 2), (1.0, 0.0, 0.0), 1.0)
    assert pose[0] == pytest.approx(0.0, abs=1e-12)
    assert pose[1] == pytest.approx(1.0)


def test_integrate_pose_rejects_bad_dt():
    """Negative or non-finite time steps must raise."""
    with pytest.raises(ValueError):
        integrate_pose((0.0, 0.0, 0.0), (0.1, 0.0, 0.0), -0.1)
    with pytest.raises(ValueError):
        integrate_pose((0.0, 0.0, 0.0), (0.1, 0.0, 0.0), float('nan'))


def test_velocity_covariance_grows_with_speed():
    """A faster robot must report a less certain velocity."""
    slow = velocity_covariance((0.0, 0.0, 0.0), 0.08, 0.15)
    fast = velocity_covariance((0.5, 0.0, 0.0), 0.08, 0.15)
    assert all(value > 0.0 for value in slow)
    assert fast[0] > slow[0]
    assert fast[2] == pytest.approx(slow[2])


def test_velocity_covariance_rejects_bad_stddev():
    """Zero or negative standard deviations are not usable."""
    with pytest.raises(ValueError):
        velocity_covariance((0.0, 0.0, 0.0), 0.0, 0.1)


def test_encoder_ticks_recover_the_commanded_velocity(matrix):
    """
    The odometry decode must invert the drive's encode exactly.

    This walks the full round trip the robot makes: body velocity ->
    wheel tangential speed -> speed register -> encoder ticks per
    control cycle -> tangential speed -> body velocity. A sign or a
    factor of 2*pi dropped anywhere in that chain shows up here.
    """
    inverse = np.linalg.inv(matrix)
    wheel_radius = 0.05
    dt = 1.0 / 50.0
    signs = [1, -1, 1]

    for velocity in [(0.18, 0.0, 0.0), (0.0, -0.09, 0.4), (0.05, 0.05, -0.7)]:
        tangential = body_to_wheel(matrix, velocity)
        # Drive side: tangential speed -> wheel rad/s -> register, signed.
        registers = [
            sign * ticks_to_raw_speed(speed / wheel_radius)
            for speed, sign in zip(tangential, signs)
        ]
        # The servo turns the register into encoder ticks over one cycle.
        ticks = [register * dt for register in registers]
        # Odometry side: ticks -> tangential speed, undoing the sign.
        measured = [
            sign * count * (2.0 * math.pi / 4096) * wheel_radius / dt
            for count, sign in zip(ticks, signs)
        ]
        recovered = wheel_to_body(inverse, measured)
        assert recovered == pytest.approx(np.array(velocity), abs=1e-12)
