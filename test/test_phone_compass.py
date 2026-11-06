"""Tests for the phone compass helpers."""

import math

from mlkdrg_control.phone_compass import (
    ClockSync,
    magnetometer_trusted,
    wrap,
    yaw_quaternion,
)
import pytest


def test_clock_sync_uses_smallest_delay():
    sync = ClockSync(window_s=10.0)
    # Phone clock runs 1000 s behind; delays 0.20, 0.01, 0.15 s.
    sync.update(received=1000.20 + 0.0, sent=0.0)
    sync.update(received=1001.01, sent=1.0)
    sync.update(received=1002.15, sent=2.0)
    assert sync.offset == pytest.approx(1000.01)
    assert sync.to_pc(2.0, now=1002.15) == pytest.approx(1002.01)


def test_clock_sync_never_stamps_future():
    sync = ClockSync()
    sync.update(received=100.0, sent=0.0)
    assert sync.to_pc(5.0, now=101.0) == 101.0


def test_clock_sync_forgets_old_samples():
    sync = ClockSync(window_s=10.0)
    sync.update(received=100.0, sent=0.0)     # offset 100.0
    sync.update(received=120.5, sent=20.0)    # offset 100.5, first expired
    assert sync.offset == pytest.approx(100.5)


@pytest.mark.parametrize('mag, acc, ok', [
    ([30.0, 0.0, -30.0], 3, True),    # ~42 uT, high accuracy
    ([30.0, 0.0, -30.0], 1, False),   # low accuracy
    ([90.0, 0.0, 0.0], 3, False),     # disturbed, too strong
    ([10.0, 0.0, 0.0], 3, False),     # too weak
    ([None, None, None], 3, False),
])
def test_magnetometer_trust(mag, acc, ok):
    trusted, _ = magnetometer_trusted(
        {'mag': mag, 'mag_acc': acc}, (25.0, 65.0), 2
    )
    assert trusted is ok


def test_yaw_quaternion_round_trip():
    for yaw in (-3.0, -1.0, 0.0, 0.5, 2.9):
        q = yaw_quaternion(yaw)
        back = 2 * math.atan2(q.z, q.w)
        assert wrap(back - yaw) == pytest.approx(0.0, abs=1e-12)
        assert q.z ** 2 + q.w ** 2 == pytest.approx(1.0)
