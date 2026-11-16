"""Tests for turning a terminal's key presses into held keys."""

import math
import time

from mlkdrg_control.keyboard_teleop import (
    FIRST_HOLD_S,
    HeldKeys,
    REPEAT_HOLD_S,
)


def test_keys_map_to_the_same_motion_as_the_console_page():
    """W/S drive, A/D slide, Q/E turn; capitals work too."""
    expected = {
        'w': (1, 0, 0), 's': (-1, 0, 0), 'a': (0, 1, 0), 'd': (0, -1, 0),
        'q': (0, 0, 1), 'e': (0, 0, -1), 'W': (1, 0, 0),
    }
    for key, direction in expected.items():
        keys = HeldKeys()
        assert keys.press(key, 10.0)
        assert keys.direction(10.1) == direction


def test_a_tap_lasts_until_the_first_repeat_would_come():
    """One press holds for FIRST_HOLD_S, then the base stops."""
    keys = HeldKeys()
    keys.press('w', 0.0)
    assert keys.direction(FIRST_HOLD_S - 0.01) == (1, 0, 0)
    assert keys.direction(FIRST_HOLD_S + 0.01) is None


def test_releasing_a_repeating_key_stops_quickly():
    """Once repeats arrive, the key ends REPEAT_HOLD_S after the last."""
    keys = HeldKeys()
    keys.press('q', 0.0)
    now = 0.5
    for _ in range(10):
        keys.press('q', now)
        now += 0.03
    last = now - 0.03
    assert keys.direction(last + REPEAT_HOLD_S - 0.01) == (0, 0, 1)
    assert keys.direction(last + REPEAT_HOLD_S + 0.01) is None


def test_any_other_key_stops_at_once():
    """An unknown key releases everything."""
    keys = HeldKeys()
    keys.press('w', 0.0)
    assert not keys.press(' ', 0.1)
    assert keys.direction(0.1) is None


def test_two_keys_combine_without_going_faster():
    """Forward and left together move diagonally at the same speed."""
    keys = HeldKeys()
    keys.press('w', 0.0)
    keys.press('a', 0.1)
    keys.press('e', 0.1)
    x, y, turn = keys.direction(0.2)
    assert math.isclose(math.hypot(x, y), 1.0) and x == y and turn == -1


def test_plus_and_minus_scale_both_speeds_and_keep_driving():
    """+/- change forward and turn speed together, within limits."""
    import pytest
    import rclpy
    from mlkdrg_control.keyboard_teleop import (
        KeyboardTeleop, MAX_SCALE, MIN_SCALE,
    )
    rclpy.init()
    try:
        node = KeyboardTeleop()
        speed, turn = node.speed, node.turn
        node.on_key('w')
        assert node.on_key('+') == pytest.approx((speed * 1.1, turn * 1.1))
        assert node.on_key('-') == pytest.approx((speed, turn))
        assert node.on_key('=') == pytest.approx((speed * 1.1, turn * 1.1))
        # A speed key is not "any other key": W still counts as held.
        assert node.keys.direction(time.monotonic()) == (1.0, 0.0, 0.0)
        for _ in range(50):
            node.on_key('+')
        assert node.speed == pytest.approx(speed * MAX_SCALE)
        for _ in range(100):
            node.on_key('_')
        assert node.turn == pytest.approx(turn * MIN_SCALE)
        node.destroy_node()
    finally:
        rclpy.shutdown()
