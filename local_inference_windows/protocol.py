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
    return [(validate_action(step), round(index * 1_000_000_000 / control_hz))
            for index, step in enumerate(steps)]
