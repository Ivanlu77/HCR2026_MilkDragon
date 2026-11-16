"""Tests for the optical-mouse odometry conversion."""

import math

from mlkdrg_control.mouse_odom import counts_to_body_velocity
import pytest

CPI = 594.3
METRES_PER_COUNT = 0.0254 / CPI


def convert(dx, dy, dt=1.0, yaw=0.0, mount=(0.0, 0.0), w=0.0):
    return counts_to_body_velocity(dx, dy, dt, CPI, yaw, mount, w)


def test_forward_is_negative_dy():
    vx, vy = convert(0, -CPI)  # one inch toward the mouse's front
    assert vx == pytest.approx(0.0254)
    assert vy == pytest.approx(0.0)


def test_left_is_negative_dx():
    vx, vy = convert(-100, 0)
    assert vx == pytest.approx(0.0)
    assert vy == pytest.approx(100 * METRES_PER_COUNT)


def test_divides_by_dt():
    vx, _ = convert(0, -50, dt=0.02)
    assert vx == pytest.approx(50 * METRES_PER_COUNT / 0.02)


def test_mount_yaw_rotates_into_robot_frame():
    vx, vy = convert(0, -1000, yaw=90.0)  # mouse front points robot-left
    assert vx == pytest.approx(0.0, abs=1e-12)
    assert vy == pytest.approx(1000 * METRES_PER_COUNT)


def test_pure_rotation_about_offset_sensor_gives_zero_centre_velocity():
    # Sensor 0.1 m ahead of centre; base spins at 1 rad/s, so the sensor
    # moves left at 0.1 m/s. The base centre itself is not translating.
    w, px = 1.0, 0.1
    left_counts = 0.1 / METRES_PER_COUNT
    vx, vy = convert(-left_counts, 0, mount=(px, 0.0), w=w)
    assert vx == pytest.approx(0.0, abs=1e-12)
    assert vy == pytest.approx(0.0, abs=1e-12)


def test_lateral_offset_lever_arm():
    # Sensor 0.1 m to the left; spinning CCW moves it backward (-x).
    w, py = 1.0, 0.1
    back_counts = 0.1 / METRES_PER_COUNT
    vx, vy = convert(0, back_counts, mount=(0.0, py), w=w)
    assert math.hypot(vx, vy) == pytest.approx(0.0, abs=1e-12)


def test_rejects_nonpositive_dt():
    with pytest.raises(ValueError):
        convert(1, 1, dt=0.0)


def test_yaw_rate_from_two_mice():
    from mlkdrg_control.mouse_odom import counts_to_yaw_rate
    kf, kl = 2611.6, -336.5
    # One radian in one second: mouse 2 moves (kf, kl) more than mouse 1
    # in the mouse frame, i.e. raw dx = -kl, dy = -kf more.
    d1 = (120, -40)
    d2 = (120 - kl, -40 - kf)
    assert counts_to_yaw_rate(d1, d2, 1.0, kf, kl) == pytest.approx(1.0)
    assert counts_to_yaw_rate(d2, d1, 0.5, kf, kl) == pytest.approx(-2.0)


def test_yaw_rate_ignores_translation():
    from mlkdrg_control.mouse_odom import counts_to_yaw_rate
    assert counts_to_yaw_rate((300, -900), (300, -900), 0.02,
                              2611.6, -336.5) == 0.0
