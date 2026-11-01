"""Validate policy messages and single-use arm command behavior."""

from mlkdrg_control.so101_bridge import (
    JOINT_NAMES, SO101Bridge, action_positions, safe_targets,
)

import pytest

from sensor_msgs.msg import JointState


def test_action_reorders_named_targets_and_rejects_bad_messages():
    """Named targets are reordered and invalid vectors are rejected."""
    message = JointState()
    message.header.frame_id = 'policy_action'
    message.name = list(reversed(JOINT_NAMES))
    message.position = list(range(6))
    assert action_positions(message) == [5, 4, 3, 2, 1, 0]

    message.name[0] = message.name[1]
    with pytest.raises(ValueError, match='distinct'):
        action_positions(message)

    message.name = list(JOINT_NAMES)
    message.position[0] = float('nan')
    with pytest.raises(ValueError, match='non-finite'):
        action_positions(message)


def test_safe_targets_caps_step_and_rejects_out_of_range():
    """A command moves only a configured step within its limits."""
    assert safe_targets([10] * 6, [0] * 6,
                        [-20] * 6, [20] * 6, 2) == [2] * 6
    with pytest.raises(ValueError, match='outside'):
        safe_targets([21] * 6, [0] * 6,
                     [-20] * 6, [20] * 6, 2)


def test_execute_uses_each_action_once_and_holds_after_timeout():
    """The executor writes once per action and holds after expiry."""
    class FakeRobot:
        def __init__(self):
            self.commands = []

        def send_action(self, action):
            self.commands.append(action)

    class FakeLogger:
        def warn(self, _message):
            pass

    class FakeBridge:
        def get_logger(self):
            return FakeLogger()

    bridge = FakeBridge()
    bridge.robot = FakeRobot()
    bridge.enabled = True
    bridge.lower = [-20] * 6
    bridge.upper = [20] * 6
    bridge.max_step = 2
    bridge.timeout = 0.25
    bridge.estopped = False
    bridge.holding = False
    bridge.latest_action = [10] * 6
    bridge.action_used = False
    import time
    bridge.action_received = time.monotonic()

    SO101Bridge._execute(bridge, [0] * 6)
    SO101Bridge._execute(bridge, [0] * 6)
    assert len(bridge.robot.commands) == 1
    assert list(bridge.robot.commands[0].values()) == [2] * 6

    bridge.action_received = time.monotonic() - 1
    SO101Bridge._execute(bridge, [1] * 6)
    SO101Bridge._execute(bridge, [1] * 6)
    assert len(bridge.robot.commands) == 2
    assert list(bridge.robot.commands[1].values()) == [1] * 6
