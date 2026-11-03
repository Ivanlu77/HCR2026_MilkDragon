"""LeRobot device types for one stock SO-101 and one eight-motor SO-100.

The SO-100 is the left side and the SO-101 is the right side in dataset keys.
The connected SO-100 buses answer on IDs 1-8, with ID 8 used for the gripper.
"""

from dataclasses import dataclass
import logging

from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus
from lerobot.robots.bi_so_follower import BiSOFollower, BiSOFollowerConfig
from lerobot.robots.config import RobotConfig
from lerobot.robots.so_follower import SOFollower
from lerobot.teleoperators.bi_so_leader import BiSOLeader, BiSOLeaderConfig
from lerobot.teleoperators.config import TeleoperatorConfig
from lerobot.teleoperators.so_leader import SOLeader

SO100_MOTOR_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "joint_6",
    "joint_7",
    "gripper",
)
logger = logging.getLogger(__name__)


def _check_motor_ids(ids: tuple[int, ...]) -> None:
    if len(ids) != 8 or len(set(ids)) != 8:
        raise ValueError("SO-100 motor IDs must contain eight distinct values")
    if any(not isinstance(id_, int) or not 1 <= id_ <= 253 for id_ in ids):
        raise ValueError("SO-100 motor IDs must be integers from 1 to 253")


def _eight_motor_bus(port: str, calibration: dict, ids: tuple[int, ...], use_degrees: bool):
    joint_mode = MotorNormMode.DEGREES if use_degrees else MotorNormMode.RANGE_M100_100
    motors = {
        name: Motor(id_, "sts3215", MotorNormMode.RANGE_0_100 if name == "gripper" else joint_mode)
        for name, id_ in zip(SO100_MOTOR_NAMES, ids, strict=True)
    }
    return SerialMotorsBus(port=port, motors=motors, calibration=calibration)


def _check_calibration_ids(calibration: dict, ids: tuple[int, ...]) -> None:
    if not calibration:
        return
    expected = dict(zip(SO100_MOTOR_NAMES, ids, strict=True))
    actual = {name: item.id for name, item in calibration.items()}
    if actual != expected:
        raise ValueError(
            "SO-100 calibration motor IDs do not match configured IDs: "
            f"saved={actual}, configured={expected}. Use a new calibration ID or recalibrate."
        )


def _close_arm_parts(arm) -> list[Exception]:
    """Stop torque and close every resource, including a partially connected arm."""
    errors: list[Exception] = []
    try:
        if arm.bus.is_connected:
            arm.bus.disconnect(disable_torque=True)
    except Exception as exc:
        errors.append(exc)
    for camera in getattr(arm, "cameras", {}).values():
        try:
            if camera.is_connected:
                camera.disconnect()
        except Exception as exc:
            errors.append(exc)
    return errors


def _close_both_arms(right, left, *, suppress_errors: bool) -> None:
    errors = [*_close_arm_parts(right), *_close_arm_parts(left)]
    if errors and suppress_errors:
        for error in errors:
            logger.error("Mixed-arm cleanup failed: %s", error)
    elif errors:
        raise ExceptionGroup("Mixed-arm cleanup failed", errors)


def _calibrate_all_motors(arm) -> None:
    """Record every joint range, including the stock full-turn wrist_roll."""
    if arm._keep_calibration_file(arm.bus):
        return
    print("Calibrating every motor, including wrist_roll.")
    arm.calibration = arm.bus.record_calibration("position", full_turn_motors=())
    arm.bus.write_calibration(arm.calibration)
    arm._save_calibration()
    print("Calibration saved to", arm.calibration_fpath)


@RobotConfig.register_subclass("mixed_so_follower")
@dataclass(kw_only=True)
class MixedSOFollowerConfig(BiSOFollowerConfig):
    so100_motor_ids: tuple[int, ...]

    def __post_init__(self):
        super().__post_init__()
        _check_motor_ids(self.so100_motor_ids)


@TeleoperatorConfig.register_subclass("mixed_so_leader")
@dataclass(kw_only=True)
class MixedSOLeaderConfig(BiSOLeaderConfig):
    so100_motor_ids: tuple[int, ...]

    def __post_init__(self):
        _check_motor_ids(self.so100_motor_ids)


class _EightMotorSOFollower(SOFollower):
    def __init__(self, config, ids: tuple[int, ...]):
        super().__init__(config)
        _check_calibration_ids(self.calibration, ids)
        self.bus = _eight_motor_bus(config.port, self.calibration, ids, config.use_degrees)

    def calibrate(self) -> None:
        _calibrate_all_motors(self)


class _EightMotorSOLeader(SOLeader):
    def __init__(self, config, ids: tuple[int, ...]):
        super().__init__(config)
        _check_calibration_ids(self.calibration, ids)
        self.bus = _eight_motor_bus(config.port, self.calibration, ids, config.use_degrees)

    def calibrate(self) -> None:
        _calibrate_all_motors(self)


class _SixMotorSOFollower(SOFollower):
    def calibrate(self) -> None:
        _calibrate_all_motors(self)


class _SixMotorSOLeader(SOLeader):
    def calibrate(self) -> None:
        _calibrate_all_motors(self)


class MixedSOFollower(BiSOFollower):
    """Expose six SO-101 and eight SO-100 motor values in one robot."""

    config_class = MixedSOFollowerConfig
    name = "mixed_so_follower"

    def __init__(self, config: MixedSOFollowerConfig):
        super().__init__(config)
        self.left_arm = _EightMotorSOFollower(self.left_arm.config, config.so100_motor_ids)
        self.right_arm = _SixMotorSOFollower(self.right_arm.config)
        self.cameras = {
            key if key in self._top_level_cam_keys else f"left_{key}": camera
            for key, camera in self.left_arm.cameras.items()
        }
        self.cameras.update({f"right_{key}": camera for key, camera in self.right_arm.cameras.items()})

    def connect(self, calibrate: bool = True) -> None:
        try:
            super().connect(calibrate)
        except BaseException:
            _close_both_arms(self.right_arm, self.left_arm, suppress_errors=True)
            raise

    def disconnect(self) -> None:
        _close_both_arms(self.right_arm, self.left_arm, suppress_errors=False)


class MixedSOLeader(BiSOLeader):
    """Read one SO-101 leader and one eight-motor SO-100 leader."""

    config_class = MixedSOLeaderConfig
    name = "mixed_so_leader"

    def __init__(self, config: MixedSOLeaderConfig):
        super().__init__(config)
        self.left_arm = _EightMotorSOLeader(self.left_arm.config, config.so100_motor_ids)
        self.right_arm = _SixMotorSOLeader(self.right_arm.config)

    def connect(self, calibrate: bool = True) -> None:
        try:
            super().connect(calibrate)
        except BaseException:
            _close_both_arms(self.right_arm, self.left_arm, suppress_errors=True)
            raise

    def disconnect(self) -> None:
        _close_both_arms(self.right_arm, self.left_arm, suppress_errors=False)
