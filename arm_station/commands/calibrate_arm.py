"""
Calibrate one arm of the dual SO101 rig at a time.

Writes into this repository's extra_dependnecies/calibration, the files
arm_station reads (calibration_dir); commit them afterwards. Set
HF_LEROBOT_CALIBRATION to write somewhere else.
"""

import argparse
import logging
import os
from pathlib import Path

# Before LeRobot is imported: it reads the folder at import.
REPO_CALIBRATION = (Path(__file__).resolve().parents[2]
                    / 'extra_dependnecies' / 'calibration')
os.environ.setdefault('HF_LEROBOT_CALIBRATION', str(REPO_CALIBRATION))

from lerobot.robots.so_follower import SOFollowerRobotConfig  # noqa: E402
from lerobot.teleoperators.so_leader import SOLeaderTeleopConfig  # noqa: E402

from commands.mixed_so import (  # noqa: E402
    _SixMotorSOFollower,
    _SixMotorSOLeader,
    _close_arm_parts,
)

PORTS = {
    "follower-left": "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5AE6085963-if00",
    "follower-right": "/dev/serial/by-id/usb-1a86_USB_Single_Serial_58CD176748-if00",
    "leader-left": "/dev/serial/by-id/usb-1a86_USB_Single_Serial_58FA092587-if00",
    "leader-right": "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5A46084459-if00",
}
logger = logging.getLogger(__name__)


def build_arm(
    role: str,
    *,
    follower_id: str,
    leader_id: str,
):
    """Build only the requested arm, with the ID used by the dual scripts."""
    if role not in PORTS:
        raise ValueError(f"Unknown arm: {role}")
    port = PORTS[role]
    side = role.split("-")[1]
    arm_id = f"{follower_id if role.startswith('follower') else leader_id}_{side}"
    if role.startswith("follower"):
        config = SOFollowerRobotConfig(id=arm_id, port=port)
        return _SixMotorSOFollower(config)
    config = SOLeaderTeleopConfig(id=arm_id, port=port)
    return _SixMotorSOLeader(config)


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

    arm = build_arm(
        args.arm,
        follower_id=os.environ.get("FOLLOWER_ID", "follower_arm1"),
        leader_id=os.environ.get("LEADER_ID", "leader_arm"),
    )
    print(f"Calibrating {args.arm} on {arm.bus.port}; calibration ID: {arm.id}", flush=True)
    calibrate_device(arm)
    print(f"Calibration saved to {arm.calibration_fpath}", flush=True)


if __name__ == "__main__":
    main()
