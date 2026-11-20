"""The heading correction after Nav2 turns the short way round."""

import math

from mlkdrg_control.move_to_server import heading_error
import pytest


@pytest.mark.parametrize('goal, yaw, turn', [
    (90.0, math.radians(80.0), 10.0),      # short of the goal: left
    (90.0, math.radians(100.0), -10.0),    # past it: right
    (179.0, math.radians(-179.0), -2.0),   # across +-180: the short way
    (-179.0, math.radians(179.0), 2.0),
    (0.0, 0.0, 0.0),
])
def test_heading_error_is_the_short_turn(goal, yaw, turn):
    assert heading_error(goal, yaw) == pytest.approx(turn, abs=1e-9)
