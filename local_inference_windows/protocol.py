"""The shared wire contract; no ROS or model dependencies."""

import math

JOINT_NAMES = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
)

# Legacy chunks: header.stamp == 0, playback starts on reception at the robot.
LEGACY_FRAME_ID = "policy_action"
# RTC chunks: "policy_action_rtc:<delay>:<source_ns>". header.stamp is the
# Jetson observation time the chunk is aligned to; the first <delay> points are
# the hard-inpainted prefix copied from chunk <source_ns> (0 = fresh chunk).
RTC_FRAME_PREFIX = "policy_action_rtc"
MAX_TRAJECTORY_POINTS = 50
NS_PER_S = 1_000_000_000


def ordered_positions(names, positions):
    if len(names) != len(positions) or len(set(names)) != len(names):
        raise ValueError("invalid JointState names/positions")
    values = dict(zip(names, positions))
    missing = set(JOINT_NAMES) - values.keys()
    if missing:
        raise ValueError(f"missing joints: {sorted(missing)}")
    return validate_action([values[name] for name in JOINT_NAMES])


def validate_action(values):
    if len(values) != len(JOINT_NAMES):
        raise ValueError("expected six joint positions")
    result = [float(value) for value in values]
    if not all(math.isfinite(value) for value in result):
        raise ValueError("joint positions must be finite")
    return result


def validate_action_chunk(steps, count):
    if count <= 0:
        raise ValueError("chunk step count must be positive")
    if len(steps) < count:
        raise ValueError("action chunk is shorter than requested")
    return [validate_action(step) for step in steps[:count]]


def timed_action_chunk(steps, control_hz):
    if not math.isfinite(control_hz) or control_hz <= 0:
        raise ValueError("control rate must be positive and finite")
    return [(validate_action(step), round(index * NS_PER_S / control_hz))
            for index, step in enumerate(steps)]


def rtc_frame_id(delay, source_ns):
    """Encode the RTC prefix length and the chunk it was copied from."""
    if delay < 0 or source_ns < 0 or (delay == 0) != (source_ns == 0):
        raise ValueError("RTC delay and prefix source must both be set or zero")
    return f"{RTC_FRAME_PREFIX}:{int(delay)}:{int(source_ns)}"


def split_stamp(ns):
    """Return (sec, nanosec) for a non-negative nanosecond time."""
    if ns < 0:
        raise ValueError("stamp must be non-negative")
    return divmod(int(ns), NS_PER_S)


def prefix_offset(observation_ns, source_ns, control_hz):
    """Index in the source chunk that is due when the observation was taken."""
    return round((observation_ns - source_ns) * control_hz / NS_PER_S)


def estimate_delay(latency_s, control_hz, max_delay, available):
    """Steps the robot executes before a new chunk can take over.

    Mirrors LeRobot's trained-RTC estimate: ceil(latency / interval), bounded by
    the checkpoint's rtc_training_max_delay and the unexecuted continuation.
    Unknown latency conservatively uses the full trained delay.
    """
    if available <= 0:
        return 0
    delay = math.ceil(latency_s * control_hz) if latency_s and latency_s > 0 else max_delay
    return max(1, min(delay, max_delay, available))
