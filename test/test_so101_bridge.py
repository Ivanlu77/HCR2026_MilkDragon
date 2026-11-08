"""Validate Pi0.5 trajectory messages and timed playback."""

import json
import threading
import time
from types import SimpleNamespace

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
import mlkdrg_control.so101_bridge as so101_bridge
from mlkdrg_control.so101_bridge import (
    JOINT_NAMES, parse_trajectory, safe_targets, select_camera_sources,
    SO101Bridge,
)

import numpy as np

import pytest

from std_msgs.msg import Bool

from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


@pytest.fixture
def calibrated_follower(tmp_path):
    """Load a follower calibration without connecting to servos."""
    ranges = [(1000, 3000), (500, 3500), (0, 4095),
              (100, 2100), (750, 3250), (700, 2300)]
    calibration = {
        name.removesuffix('.pos'): {
            'id': index, 'drive_mode': 0, 'homing_offset': 0,
            'range_min': low, 'range_max': high,
        }
        for index, (name, (low, high)) in enumerate(
            zip(JOINT_NAMES, ranges), start=1)
    }
    (tmp_path / 'test.json').write_text(json.dumps(calibration))
    return SO101Follower(SO101FollowerConfig(
        port='/dev/null', id='test', calibration_dir=tmp_path))


def test_automatic_joint_limits_follow_loaded_calibration(calibrated_follower):
    """Omitted limits use calibrated degrees and normalized gripper units."""
    lower, upper = so101_bridge.resolve_joint_limits(
        calibrated_follower, [], [])

    assert lower == pytest.approx([
        -87.9120879, -131.8681319, -180.0, -87.9120879,
        -109.8901099, 0.0])
    assert upper == pytest.approx([
        87.9120879, 131.8681319, 180.0, 87.9120879,
        109.8901099, 100.0])


def test_launch_sentinel_selects_calibration_limits(calibrated_follower):
    """ROS requires nonempty array defaults; their sentinel still loads calibration."""
    lower, upper = so101_bridge.resolve_joint_limits(
        calibrated_follower, [0.0], [0.0])

    assert lower[0] == pytest.approx(-87.9120879)
    assert upper[-1] == 100.0


def test_explicit_joint_limits_override_calibration(calibrated_follower):
    """Narrower operator limits remain usable when both arrays are supplied."""
    lower = [-50.0] * 5 + [10.0]
    upper = [50.0] * 5 + [90.0]

    assert so101_bridge.resolve_joint_limits(
        calibrated_follower, lower, upper) == (lower, upper)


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


def test_camera_sources_prefer_oak_and_wrist_link(tmp_path):
    """A connected OAK-D and the stable wrist link beat video fallbacks."""
    wrist = tmp_path / 'wrist'
    wrist.touch()
    head_fallback = tmp_path / 'video0'
    head_fallback.touch()
    wrist_fallback = tmp_path / 'video2'
    wrist_fallback.touch()

    head, selected_wrist = select_camera_sources(
        True, str(wrist), str(head_fallback), str(wrist_fallback))

    assert head is None
    assert selected_wrist == wrist


def test_camera_sources_fall_back_when_preferred_devices_are_absent(tmp_path):
    """Missing OAK-D and wrist link use the two requested V4L devices."""
    head_fallback = tmp_path / 'video0'
    head_fallback.touch()
    wrist_fallback = tmp_path / 'video2'
    wrist_fallback.touch()

    head, wrist = select_camera_sources(
        False, str(tmp_path / 'missing'), str(head_fallback),
        str(wrist_fallback))

    assert head == head_fallback
    assert wrist == wrist_fallback


def test_camera_sources_reject_duplicate_or_missing_fallback(tmp_path):
    """Two feeds cannot open the same device or a nonexistent fallback."""
    video = tmp_path / 'video0'
    video.touch()
    alias = tmp_path / 'wrist'
    alias.symlink_to(video)
    with pytest.raises(ValueError, match='same camera'):
        select_camera_sources(False, str(alias), str(video),
                              str(tmp_path / 'video2'))
    with pytest.raises(FileNotFoundError):
        select_camera_sources(False, str(tmp_path / 'missing'),
                              str(tmp_path / 'missing_head'), str(video))


def test_no_arm_mode_displays_valid_chunks_without_queuing_motion():
    """A received chunk is visible even when there is no follower bus."""
    messages = []

    class Bridge:
        on_trajectory = SO101Bridge.on_trajectory

        def get_logger(self):
            return SimpleNamespace(info=messages.append)

    bridge = Bridge()
    bridge.use_arm = False
    bridge.count = 15
    bridge.control_hz = 30
    bridge.lower = [-100] * 6
    bridge.upper = [100] * 6
    bridge.estopped = False
    bridge.robot = None

    bridge.on_trajectory(trajectory())

    assert len(messages) == 1
    assert '15 points' in messages[0]
    assert 'points=' in messages[0]
    assert '[7.0, 7.0, 7.0, 7.0, 7.0, 7.0]' in messages[0]
    assert not hasattr(bridge, 'chunk')


def test_no_arm_mode_displays_unexpected_chunks_without_motor_validation():
    """Observer mode still shows a chunk with the wrong point count."""
    messages = []

    class Bridge:
        on_trajectory = SO101Bridge.on_trajectory

        def get_logger(self):
            return SimpleNamespace(info=messages.append)

    bridge = Bridge()
    bridge.use_arm = False
    bridge.robot = None
    message = trajectory(count=1)

    bridge.on_trajectory(message)

    assert len(messages) == 1
    assert 'received 1 points' in messages[0]
    assert '[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]' in messages[0]


def test_no_arm_observation_publishes_images_and_marked_mock_state():
    """Camera-only mode supplies an unmistakably simulated input to Windows."""
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    head_messages = []
    wrist_messages = []
    state_messages = []

    class Bridge:
        publish_observation = SO101Bridge.publish_observation
        _image = SO101Bridge._image

        def get_clock(self):
            return SimpleNamespace(now=lambda: SimpleNamespace(
                to_msg=lambda: SimpleNamespace(sec=1, nanosec=2)))

    bridge = Bridge()
    bridge.use_arm = False
    bridge.worker_error = None
    bridge.head_camera = SimpleNamespace(read_latest=lambda: image)
    bridge.wrist_camera = SimpleNamespace(read_latest=lambda: image)
    bridge.head_pub = SimpleNamespace(publish=head_messages.append)
    bridge.wrist_pub = SimpleNamespace(publish=wrist_messages.append)
    bridge.state_pub = SimpleNamespace(publish=state_messages.append)
    cursor_messages = []
    bridge.cursor_pub = SimpleNamespace(publish=cursor_messages.append)
    bridge._cursor = SO101Bridge._cursor.__get__(bridge)
    bridge.state_lock = threading.Lock()
    bridge.chunk = None
    bridge.chunk_stamp = 0
    bridge.mock_joint_positions = [0.0] * 6
    bridge.quality = 90

    bridge.publish_observation()

    assert len(head_messages) == len(wrist_messages) == 1
    assert head_messages[0].format == wrist_messages[0].format == 'jpeg'
    assert len(state_messages) == 1
    assert state_messages[0].header.frame_id == 'simulated_no_arm'
    assert list(state_messages[0].position) == [0.0] * 6
    assert list(state_messages[0].name) == list(JOINT_NAMES)
    assert len(cursor_messages) == 1
    assert cursor_messages[0].time_ref.sec == 0
    assert cursor_messages[0].time_ref.nanosec == 0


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
    bridge.use_arm = True
    bridge.estopped = False
    bridge.chunk = [(0.0, [99.0] * 6)]
    bridge.chunk_stamp = 0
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
    bridge.received_at = bridge.anchor_at = time.monotonic() - 0.07
    bridge.next_index = 0

    SO101Bridge.execute_due(bridge)
    assert len(bridge.robot.commands) == 1
    assert bridge.next_index == 3  # missed points are not replayed

    bridge.chunk = [(0.0, [4.0] * 6)]
    bridge.received_at = bridge.anchor_at = time.monotonic()
    bridge.next_index = 0
    SO101Bridge.execute_due(bridge)
    assert len(bridge.robot.commands) == 2
    assert bridge.next_index == 1

    bridge.received_at = bridge.anchor_at = time.monotonic() - 1
    SO101Bridge.execute_due(bridge)
    SO101Bridge.execute_due(bridge)
    assert len(bridge.robot.commands) == 3  # one measured-pose hold


NOW_NS = 1_700_000_000 * 1_000_000_000


def rtc_trajectory(stamp_ns, delay=0, source=0, count=40, hz=30):
    """Build one RTC trajectory anchored at a Jetson observation stamp."""
    message = trajectory(count, hz)
    message.header.frame_id = f'policy_action_rtc:{delay}:{source}'
    message.header.stamp.sec, message.header.stamp.nanosec = divmod(
        stamp_ns, 1_000_000_000)
    return message


def rtc_bridge(now_ns=NOW_NS):
    """Build a bridge with only the state needed for RTC trajectories."""
    warnings = []

    class Bridge:
        on_trajectory = SO101Bridge.on_trajectory

        def get_logger(self):
            return SimpleNamespace(
                info=lambda _message: None, warn=warnings.append)

        def get_clock(self):
            return SimpleNamespace(
                now=lambda: SimpleNamespace(nanoseconds=bridge.now_ns))

    bridge = Bridge()
    bridge.now_ns = now_ns
    bridge.warnings = warnings
    bridge.state_lock = threading.Lock()
    bridge.count = 15
    bridge.control_hz = 30
    bridge.rtc_max_latency = 0.6
    bridge.lower = [-100] * 6
    bridge.upper = [100] * 6
    bridge.enabled = True
    bridge.use_arm = True
    bridge.estopped = False
    bridge.chunk = None
    bridge.chunk_stamp = 0
    bridge.received_at = bridge.anchor_at = None
    bridge.next_index = 0
    bridge.holding = True
    return bridge


def test_parse_trajectory_accepts_rtc_contract():
    """RTC chunks are stamped, may be long, and declare their prefix."""
    parsed = parse_trajectory(
        rtc_trajectory(NOW_NS, 5, NOW_NS - 1), 15, 30, [-100] * 6, [100] * 6)
    assert len(parsed) == 40
    assert so101_bridge.parse_rtc_frame('policy_action_rtc:5:7') == (5, 7)
    assert so101_bridge.parse_rtc_frame('policy_action') is None


@pytest.mark.parametrize('change', [
    lambda msg: setattr(msg.header, 'frame_id', 'policy_action_rtc:3:0'),
    lambda msg: setattr(msg.header, 'frame_id', 'policy_action_rtc:0:9'),
    lambda msg: setattr(msg.header, 'frame_id', 'policy_action_rtc:x:9'),
    lambda msg: setattr(msg.header, 'frame_id', 'policy_action_rtc:40:9'),
    lambda msg: setattr(msg.header.stamp, 'sec', 0) or setattr(
        msg.header.stamp, 'nanosec', 0),
    lambda msg: msg.points.extend(msg.points[:11]),
])
def test_parse_trajectory_rejects_bad_rtc_chunks(change):
    """Inconsistent prefix metadata, missing stamps, or huge chunks fail."""
    message = rtc_trajectory(NOW_NS, 3, NOW_NS - 1)
    change(message)
    with pytest.raises(ValueError):
        parse_trajectory(message, 15, 30, [-100] * 6, [100] * 6)


def test_rtc_chunk_is_anchored_to_its_observation_stamp():
    """Playback skips the points that elapsed between capture and arrival."""
    bridge = rtc_bridge()
    observation = NOW_NS - 300_000_000  # predicted from a 300 ms old frame
    before = time.monotonic()
    bridge.on_trajectory(rtc_trajectory(observation))
    assert bridge.chunk_stamp == observation
    assert len(bridge.chunk) == 40
    assert bridge.anchor_at == pytest.approx(before - 0.3, abs=0.05)
    assert bridge.received_at - bridge.anchor_at == pytest.approx(0.3)


def test_rtc_chunk_must_continue_the_chunk_being_played():
    """A conditioned chunk is only accepted on top of its prefix source."""
    bridge = rtc_bridge()
    first = NOW_NS - 700_000_000
    bridge.now_ns = first + 300_000_000
    bridge.on_trajectory(rtc_trajectory(first))
    assert bridge.chunk_stamp == first

    second = first + 400_000_000
    bridge.now_ns = second + 300_000_000  # 9 points late, 10 conditioned
    bridge.on_trajectory(rtc_trajectory(second, 10, first))
    assert bridge.chunk_stamp == second and not bridge.warnings

    third = second + 400_000_000
    bridge.now_ns = third + 300_000_000
    bridge.on_trajectory(rtc_trajectory(third, 10, first))  # stale source
    assert bridge.chunk_stamp == second
    assert 'prefix' in bridge.warnings[-1]

    bridge.on_trajectory(rtc_trajectory(third, 5, second))  # too late
    assert bridge.chunk_stamp == second
    assert 'conditioned' in bridge.warnings[-1]

    bridge.now_ns = third + 900_000_000
    bridge.on_trajectory(rtc_trajectory(third, 10, second))  # too old
    assert bridge.chunk_stamp == second
    assert 'age' in bridge.warnings[-1]


def test_cursor_reports_the_active_rtc_chunk():
    """The observation cursor names the chunk the arm is executing."""
    bridge = rtc_bridge()
    bridge._cursor = SO101Bridge._cursor.__get__(bridge)
    stamp = SimpleNamespace(sec=1, nanosec=2)
    observation = NOW_NS - 300_000_000
    bridge.on_trajectory(rtc_trajectory(observation))
    cursor = bridge._cursor(stamp)
    assert cursor.time_ref.sec * 1_000_000_000 + cursor.time_ref.nanosec == (
        observation)
    bridge.chunk = None
    assert bridge._cursor(stamp).time_ref.sec == 0


def test_rtc_playback_follows_observation_time_and_reception_timeout():
    """Execution indexes from the anchor, but timeout counts from arrival."""
    class Robot:
        def __init__(self):
            self.commands = []

        def send_action(self, action):
            self.commands.append(action)

    bridge = rtc_bridge()
    bridge._hold = SO101Bridge._hold.__get__(bridge)
    bridge.get_logger = lambda: SimpleNamespace(warn=lambda _m: None)
    bridge.hardware_lock = threading.Lock()
    bridge.robot = Robot()
    bridge.holding = False
    bridge.current = [0.0] * 6
    bridge.current_at = time.monotonic()
    bridge.max_observation_age = 1
    bridge.max_step = 100
    bridge.max_speed = 3000
    bridge.timeout = 0.6
    bridge.last_command = None
    bridge.last_command_at = None
    bridge.on_trajectory(rtc_trajectory(NOW_NS - 300_000_000))

    SO101Bridge.execute_due(bridge)
    assert bridge.next_index == 10  # 300 ms after capture at 30 Hz
    assert bridge.robot.commands[-1]['gripper.pos'] == 9.0  # point 9

    bridge.received_at -= 0.7  # the chunk still has points, but no news
    SO101Bridge.execute_due(bridge)
    assert bridge.chunk is None and bridge.holding
