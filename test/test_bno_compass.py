"""Tests for the BNO08x compass helpers."""

import math

from mlkdrg_control.bno_compass import AXES, heading_of, parse_line
import pytest


def line(quat, gyro=(0.0, 0.0, 0.0), accuracy=3):
    values = list(quat) + [0.0, 0.0, 0.0] + [0.0, 0.0, 9.8] + list(gyro)
    return 'D,' + ','.join(f'{v:.4f}' for v in values) + f',{accuracy}\r\n'


def about_z(angle):
    """Quaternion (w, x, y, z) for a turn of ``angle`` about +z."""
    return (math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2))


def test_log_and_broken_lines_are_skipped():
    assert parse_line('# BNO08x ready at 0x4A') is None
    assert parse_line('D,1,0,0') is None
    assert parse_line('D,' + ','.join(['x'] * 14)) is None
    # Before the first rotation vector the quaternion is all zero.
    assert parse_line(line((0, 0, 0, 0))) is None


def test_reading_is_normalised():
    reading = parse_line(line((2.0, 0.0, 0.0, 0.0), accuracy=2))
    assert reading['quat'] == pytest.approx([1.0, 0.0, 0.0, 0.0])
    assert reading['accuracy'] == 2


def test_flat_board_heading_follows_its_x_axis():
    # Identity: board +X points east, which is ENU yaw 0.
    yaw, horizontal, _ = heading_of(parse_line(line(about_z(0.0))), AXES['x'])
    assert yaw == pytest.approx(0.0, abs=1e-3)
    assert horizontal == pytest.approx(1.0, abs=1e-3)
    # Turned 90 deg left, +X points north.
    yaw, _, _ = heading_of(
        parse_line(line(about_z(math.pi / 2))), AXES['x'])
    assert yaw == pytest.approx(math.pi / 2, abs=1e-3)
    # The +Y axis is 90 deg further left.
    yaw, _, _ = heading_of(parse_line(line(about_z(0.3))), AXES['y'])
    assert yaw == pytest.approx(0.3 + math.pi / 2, abs=1e-3)


def test_vertical_axis_has_no_heading():
    _, horizontal, _ = heading_of(parse_line(line(about_z(0.0))), AXES['z'])
    assert horizontal == pytest.approx(0.0, abs=1e-3)


def test_yaw_rate_is_about_the_world_vertical():
    # Board on its side (rolled 90 deg about +X): its +Y axis points up,
    # so a turn of the robot shows on the board's y gyro.
    half = math.pi / 4
    rolled = (math.cos(half), math.sin(half), 0.0, 0.0)
    _, horizontal, rate = heading_of(
        parse_line(line(rolled, gyro=(0.0, 0.5, 0.0))), AXES['x'])
    assert horizontal == pytest.approx(1.0, abs=1e-3)
    assert rate == pytest.approx(0.5, abs=1e-3)
