"""Read both arms' joints, or let go of them, outside a rollout.

Run with the LeRobot Python, from the folder that holds ``commands/``::

    python -m commands.arm_tool read    --robot-id follower_arm1 \
        --left-port /dev/serial/by-id/...  --right-port /dev/serial/by-id/...
    python -m commands.arm_tool release --robot-id ... --left-port ... --right-port ...

``read`` opens each servo board, reads ``Present_Position`` (calibrated:
degrees, gripper 0-100) and closes it again WITHOUT changing the torque:
an arm that holds keeps holding, a limp one stays limp. ``release`` turns
the torque off, so the arms can be moved by hand (they fall if nothing
holds them).

The last line printed is JSON, one entry per arm:
``{"left": {"responding": true, "joints": {...}, "error": ""}, ...}``.
The calibration is the one the rollout uses: ``<robot-id>_left`` and
``<robot-id>_right`` (commands/calibrate_arm.py).
"""

import argparse
import json
import sys

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def build_arm(robot_id: str, side: str, port: str):
    """Build one follower arm as the dual rollout does (same calibration ID)."""
    from lerobot.robots.so_follower import SOFollowerRobotConfig

    from commands.mixed_so import _SixMotorSOFollower

    return _SixMotorSOFollower(SOFollowerRobotConfig(id=f"{robot_id}_{side}", port=port))


def read_arm(arm) -> dict:
    """Read one arm's joints; never change its torque."""
    if not arm.calibration:
        return {"responding": False, "joints": None,
                "error": f"no calibration for {arm.id} (commands/calibrate_arm.py)"}
    try:
        arm.bus.connect()
        positions = arm.bus.sync_read("Present_Position", num_retry=2)
        joints = {name: round(float(positions[name]), 2) for name in JOINTS}
        return {"responding": True, "joints": joints, "error": ""}
    except Exception as exc:  # noqa: BLE001 - reported, not raised
        return {"responding": False, "joints": None, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        if arm.bus.is_connected:
            arm.bus.disconnect(disable_torque=False)


def release_arm(arm) -> dict:
    """Turn one arm's torque off."""
    try:
        arm.bus.connect()
        arm.bus.disconnect(disable_torque=True)
        return {"responding": True, "joints": None, "error": ""}
    except Exception as exc:  # noqa: BLE001 - reported, not raised
        if arm.bus.is_connected:
            arm.bus.disconnect(disable_torque=False)
        return {"responding": False, "joints": None, "error": f"{type(exc).__name__}: {exc}"}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("read", "release"))
    parser.add_argument("--robot-id", required=True)
    parser.add_argument("--left-port", required=True)
    parser.add_argument("--right-port", required=True)
    args = parser.parse_args(argv)
    result = {}
    for side, port in (("left", args.left_port), ("right", args.right_port)):
        try:
            arm = build_arm(args.robot_id, side, port)
        except Exception as exc:  # noqa: BLE001
            result[side] = {"responding": False, "joints": None, "error": f"{type(exc).__name__}: {exc}"}
            continue
        result[side] = read_arm(arm) if args.action == "read" else release_arm(arm)
    print(json.dumps(result))
    return 0 if all(arm["responding"] for arm in result.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
