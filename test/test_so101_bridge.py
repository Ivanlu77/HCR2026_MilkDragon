"""Validate Pi0.5 trajectory messages and timed playback."""

import threading
import time

from mlkdrg_control.so101_bridge import (
    JOINT_NAMES, SO101Bridge, parse_trajectory, safe_targets,
)

import pytest

from std_msgs.msg import Bool

from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


def trajectory(count=15, hz=30):
    """Build one Windows-style trajectory."""
    message = JointTrajectory()
    message.header.frame_id = 'policy_action'
    message.joint_names = list(JOINT_NAMES)
    for index in range(count):
        point = JointTrajectoryPoint()
        point.positions = [float(index)] * 6
        offset = round(index * 1_000_000_000 / hz)
        point.time_from_start.sec = offset // 1_000_000_000
        point.time_from_start.nanosec = offset % 1_000_000_000
        message.points.append(point)
    return message


def test_parse_trajectory_accepts_windows_contract():
    """The chunk has ordered joints and 30 Hz relative offsets."""
    parsed = parse_trajectory(trajectory(), 15, 30, [-100] * 6, [100] * 6)
    assert len(parsed) == 15
    assert parsed[0] == (0.0, [0.0] * 6)
    assert parsed[1][0] == pytest.approx(1 / 30, abs=1e-9)


@pytest.mark.parametrize('change', [
    lambda msg: setattr(msg.header, 'frame_id', 'wrong'),
    lambda msg: setattr(msg.header.stamp, 'sec', 1),
    lambda msg: msg.joint_names.reverse(),
    lambda msg: msg.points.pop(),
    lambda msg: setattr(msg.points[3], 'positions', [float('nan')] * 6),
    lambda msg: setattr(msg.points[3].time_from_start, 'nanosec', 1),
    lambda msg: setattr(msg.points[3], 'positions', [200.0] * 6),
])
def test_parse_trajectory_rejects_bad_chunks(change):
    """Malformed, mistimed, or unsafe chunks never reach the motor queue."""
    message = trajectory()
    change(message)
    with pytest.raises(ValueError):
        parse_trajectory(message, 15, 30, [-100] * 6, [100] * 6)


def test_safe_targets_caps_position_step_and_velocity():
    """A due point cannot command a large step or speed jump."""
    result = safe_targets(
        [10] * 6, [0] * 6, [-20] * 6, [20] * 6,
        max_step=2, last_command=[0] * 6, max_speed=30,
        elapsed=1 / 30,
    )
    assert result == [1] * 6
    downward = safe_targets(
        [-10] * 6, [0] * 6, [-20] * 6, [20] * 6,
        max_step=2, last_command=[0] * 6, max_speed=30,
        elapsed=1 / 30,
    )
    assert downward == [-1] * 6
    with pytest.raises(ValueError, match='cannot both be met'):
        safe_targets(
            [0] * 6, [0] * 6, [-20] * 6, [20] * 6,
            max_step=2, last_command=[10] * 6, max_speed=30,
            elapsed=1 / 30,
        )


def test_received_chunk_replaces_tail_and_estop_latches():
    """New chunks replace old work, while e-stop blocks later chunks."""
    class Logger:
        def info(self, _message):
            pass

        def error(self, _message):
            pass

    class Bridge:
        on_trajectory = SO101Bridge.on_trajectory
        on_estop = SO101Bridge.on_estop

        def get_logger(self):
            return Logger()

    bridge = Bridge()
    bridge.state_lock = threading.Lock()
    bridge.count = 15
    bridge.control_hz = 30
    bridge.lower = [-100] * 6
    bridge.upper = [100] * 6
    bridge.enabled = False
    bridge.estopped = False
    bridge.chunk = [(0.0, [99.0] * 6)]
    bridge.next_index = 1
    bridge.holding = True

    bridge.on_trajectory(trajectory())
    assert len(bridge.chunk) == 15
    assert bridge.next_index == 0
    assert not bridge.holding

    bridge.on_estop(Bool(data=True))
    assert bridge.estopped and bridge.chunk is None
    bridge.on_trajectory(trajectory())
    assert bridge.chunk is None


def test_new_trajectory_replaces_unplayed_tail_and_timeout_holds():
    """The player skips old points, replaces chunks and holds once."""
    class Robot:
        def __init__(self):
            self.commands = []

        def send_action(self, action):
            self.commands.append(action)

    class Logger:
        def warn(self, _message):
            pass

    class Bridge:
        _hold = SO101Bridge._hold

        def get_logger(self):
            return Logger()

    bridge = Bridge()
    bridge.state_lock = threading.Lock()
    bridge.hardware_lock = threading.Lock()
    bridge.robot = Robot()
    bridge.enabled = True
    bridge.estopped = False
    bridge.holding = False
    bridge.current = [0.0] * 6
    bridge.current_at = time.monotonic()
    bridge.max_observation_age = 1
    bridge.lower = [-100] * 6
    bridge.upper = [100] * 6
    bridge.max_step = 10
    bridge.max_speed = 300
    bridge.control_hz = 30
    bridge.timeout = 0.6
    bridge.last_command = None
    bridge.last_command_at = None
    bridge.chunk = parse_trajectory(
        trajectory(), 15, 30, bridge.lower, bridge.upper)
    bridge.received_at = time.monotonic() - 0.07
    bridge.next_index = 0

    SO101Bridge.execute_due(bridge)
    assert len(bridge.robot.commands) == 1
    assert bridge.next_index == 3  # missed points are not replayed

    bridge.chunk = [(0.0, [4.0] * 6)]
    bridge.received_at = time.monotonic()
    bridge.next_index = 0
    SO101Bridge.execute_due(bridge)
    assert len(bridge.robot.commands) == 2
    assert bridge.next_index == 1

    bridge.received_at = time.monotonic() - 1
    SO101Bridge.execute_due(bridge)
    SO101Bridge.execute_due(bridge)
    assert len(bridge.robot.commands) == 3  # one measured-pose hold
