"""Tests for the ESP32 BNO08x helpers."""

import functools
import math

from mlkdrg_control.esp32_imu import (
    AXES,
    find_port,
    heading_of,
    orientation_covariance,
    parse_line,
)
import pytest


def framed(body):
    checksum = functools.reduce(lambda acc, c: acc ^ ord(c), body, 0)
    return f'${body}*{checksum:02X}\r\n'


def line(quat, gyro=(0.0, 0.0, 0.0), accuracy=3, head_acc=0.1):
    values = ([123456] + list(quat) + [head_acc] + list(gyro)
              + [0.0, 0.0, 9.8])
    body = 'IMU,' + ','.join(f'{v:.6f}' for v in values)
    return framed(body + f',{accuracy},3,2,3')


def about_z(angle):
    """Quaternion (w, x, y, z) for a turn of ``angle`` about +z."""
    return (math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2))


REAL = ('IMU,11757015,0.004211,0.949707,-0.307434,0.059814,1.5959,'
        '0.00000,0.00000,0.00100,1.1562,-0.2539,-9.6992,0,1,2,3')


def test_parses_real_firmware_line():
    reading = parse_line(framed(REAL))
    assert reading['quat'][1] == pytest.approx(0.949707, abs=1e-4)
    assert reading['gyro'][2] == pytest.approx(0.001)
    assert reading['accel'][2] == pytest.approx(-9.6992)
    assert reading['head_acc'] == pytest.approx(1.5959)
    assert (reading['accuracy'], reading['gyro_accuracy'],
            reading['accel_accuracy'], reading['mag_accuracy']) == (0, 1, 2, 3)


def test_rejects_bad_checksum():
    assert parse_line(framed(REAL).replace('0.949707', '0.949708')) is None


@pytest.mark.parametrize('text', [
    '', '# esp32_imu start', '$IMU,1,2*ZZ', framed('IMU,1,2,3'),
    framed('ABC' + REAL[3:]), framed(REAL.replace('0.059814', 'x')),
    framed(REAL.replace('0.059814', 'nan')),
])
def test_rejects_garbage(text):
    assert parse_line(text) is None


def test_zero_quaternion_is_skipped():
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


def test_yaw_covariance_follows_heading_accuracy():
    assert orientation_covariance(0.1)[8] == pytest.approx(0.01)
    assert orientation_covariance(0.0)[8] == pytest.approx(1e-4)
    assert orientation_covariance(10.0)[8] == pytest.approx(3.14 ** 2)


def test_find_port(monkeypatch):
    assert find_port('/dev/ttyACM3') == '/dev/ttyACM3'
    monkeypatch.setattr('glob.glob', lambda pattern: ['/b', '/a'])
    assert find_port('auto') == '/a'
    monkeypatch.setattr('glob.glob', lambda pattern: [])
    assert find_port('auto') is None
