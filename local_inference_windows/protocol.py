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
