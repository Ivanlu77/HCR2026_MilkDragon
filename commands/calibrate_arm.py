"""Calibrate one arm of the mixed SO-100-left / SO-101-right rig at a time."""

import argparse
import json
import logging
import os

from lerobot.robots.so_follower import SOFollowerRobotConfig
from lerobot.teleoperators.so_leader import SOLeaderTeleopConfig

from commands.mixed_so import (
    _EightMotorSOFollower,
    _EightMotorSOLeader,
    _SixMotorSOFollower,
    _SixMotorSOLeader,
    _check_motor_ids,
    _close_arm_parts,
)

PORTS = {
    "so100-follower": "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5AE6085963-if00",
    "so100-leader": "/dev/serial/by-id/usb-1a86_USB_Single_Serial_58FA092587-if00",
    "so101-follower": "/dev/serial/by-id/usb-1a86_USB_Single_Serial_58CD176748-if00",
    "so101-leader": "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5A46084459-if00",
}
logger = logging.getLogger(__name__)


def build_arm(
    role: str,
    *,
    follower_id: str,
    leader_id: str,
    so100_motor_ids: tuple[int, ...],
):
    """Build only the requested arm, with the ID used by the dual scripts."""
    if role not in PORTS:
        raise ValueError(f"Unknown arm: {role}")
    port = PORTS[role]
    side = "left" if role.startswith("so100") else "right"
    arm_id = f"{follower_id if role.endswith('follower') else leader_id}_{side}"
    if role.endswith("follower"):
        config = SOFollowerRobotConfig(id=arm_id, port=port)
        return _EightMotorSOFollower(config, so100_motor_ids) if side == "left" else _SixMotorSOFollower(config)
    config = SOLeaderTeleopConfig(id=arm_id, port=port)
    return _EightMotorSOLeader(config, so100_motor_ids) if side == "left" else _SixMotorSOLeader(config)


def calibrate_device(device) -> None:
    """Run LeRobot calibration and stop torque even if setup is interrupted."""
    failed = False
    try:
        device.connect(calibrate=False)
        device.calibrate()
    except BaseException:
        failed = True
        raise
    finally:
        errors = _close_arm_parts(device)
        if errors and failed:
            for error in errors:
                logger.error("Arm cleanup failed after calibration error: %s", error)
        elif errors:
            raise ExceptionGroup("Arm cleanup failed", errors)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=PORTS, help="the one arm to calibrate")
    args = parser.parse_args()

    motor_ids = tuple(json.loads(os.environ.get("SO100_MOTOR_IDS", "[1,2,3,4,5,6,7,8]")))
    _check_motor_ids(motor_ids)
    arm = build_arm(
        args.arm,
        follower_id=os.environ.get("MIXED_FOLLOWER_ID", "mixed_follower_so100_left"),
        leader_id=os.environ.get("MIXED_LEADER_ID", "mixed_leader_so100_left"),
        so100_motor_ids=motor_ids,
    )
    print(f"Calibrating {args.arm} on {arm.bus.port}; calibration ID: {arm.id}", flush=True)
    calibrate_device(arm)
    print(f"Calibration saved to {arm.calibration_fpath}", flush=True)


if __name__ == "__main__":
    main()
