"""Project bimanual devices for two identical SO101 arms (five joints and a gripper).

Dataset keys use left_ and right_; stock motor IDs are 1-6 on each bus.
"""

from dataclasses import dataclass
import logging
import sys
import time

from lerobot.robots.bi_so_follower import BiSOFollower, BiSOFollowerConfig
from lerobot.robots.config import RobotConfig
from lerobot.robots.so_follower import SOFollower
from lerobot.teleoperators.bi_so_leader import BiSOLeader, BiSOLeaderConfig
from lerobot.teleoperators.config import TeleoperatorConfig
from lerobot.teleoperators.so_leader import SOLeader

SO101_MOTOR_NAMES = (
    "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper",
)
logger = logging.getLogger(__name__)

# A camera whose newest frame is older than LeRobot's limit (0.5 s for the
# wrist cameras, 1 s for the head) made get_observation() raise: the run
# failed, and so did the move back to the start pose, which reads an
# observation first, leaving the arms where they were. Now an old frame is
# used, with a warning, up to STALE_LIMIT_MS; a camera that is really gone
# is the arm station's to stop for (head_timeout_s, the arms going back).
STALE_LIMIT_MS = 10000


def tolerate_stale_frames(cameras):
    """Let each camera's read_latest() return an old frame up to the limit."""
    for name, camera in cameras.items():
        original = camera.read_latest
        warned = [0.0]

        def read_latest(*args, _original=original, _name=name, _warned=warned,
                        **kwargs):
            try:
                return _original(*args, **kwargs)
            except TimeoutError as error:
                frame = _original(max_age_ms=STALE_LIMIT_MS)
                now = time.monotonic()
                if now - _warned[0] > 2.0:
                    _warned[0] = now
                    logger.warning('%s: using an old frame (%s)', _name, error)
                return frame

        camera.read_latest = read_latest


def _check_calibration_ids(calibration: dict) -> None:
    if not calibration:
        return
    expected = dict(zip(SO101_MOTOR_NAMES, range(1, 7), strict=True))
    actual = {name: item.id for name, item in calibration.items()}
    if actual != expected:
        raise ValueError(
            "SO101 calibration motor names or IDs do not match the six-motor layout: "
            f"saved={actual}, expected={expected}. Use a new calibration ID or recalibrate."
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
            logger.error("Dual-arm cleanup failed: %s", error)
    elif errors:
        raise ExceptionGroup("Dual-arm cleanup failed", errors)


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
    """Two SO101 followers; retain the registered type for existing entrypoints."""


@TeleoperatorConfig.register_subclass("mixed_so_leader")
@dataclass(kw_only=True)
class MixedSOLeaderConfig(BiSOLeaderConfig):
    """Two six-motor SO101 leaders."""


class _SixMotorSOFollower(SOFollower):
    def __init__(self, config):
        super().__init__(config)
        _check_calibration_ids(self.calibration)

    def calibrate(self) -> None:
        _calibrate_all_motors(self)

    def _keep_calibration_file(self, bus) -> bool:
        # The motors hold another calibration than the file. LeRobot asks
        # on stdin whether to keep the file's; in the arm station's policy
        # worker stdin is its command pipe, so the load hung there until a
        # command line came (LOAD_TIMEOUT, then ARM_BUSY). With no one to
        # ask, do what ENTER does: the repository's file is the one.
        if self.calibration and not sys.stdin.isatty():
            logger.warning(
                "%s: the motors' calibration differs from the calibration "
                "file: writing the file's to the motors", self.id)
            bus.disable_torque()
            bus.write_calibration(self.calibration)
            return True
        return super()._keep_calibration_file(bus)


class _SixMotorSOLeader(SOLeader):
    def __init__(self, config):
        super().__init__(config)
        _check_calibration_ids(self.calibration)

    def calibrate(self) -> None:
        _calibrate_all_motors(self)


class MixedSOFollower(BiSOFollower):
    """Expose six motor values per SO101 arm in one robot."""

    config_class = MixedSOFollowerConfig
    name = "mixed_so_follower"

    def __init__(self, config: MixedSOFollowerConfig):
        super().__init__(config)
        self.left_arm = _SixMotorSOFollower(self.left_arm.config)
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
        tolerate_stale_frames(self.cameras)

    def disconnect(self) -> None:
        _close_both_arms(self.right_arm, self.left_arm, suppress_errors=False)


class MixedSOLeader(BiSOLeader):
    """Read two identical six-motor SO101 leaders."""

    config_class = MixedSOLeaderConfig
    name = "mixed_so_leader"

    def __init__(self, config: MixedSOLeaderConfig):
        super().__init__(config)
        self.left_arm = _SixMotorSOLeader(self.left_arm.config)
        self.right_arm = _SixMotorSOLeader(self.right_arm.config)

    def connect(self, calibrate: bool = True) -> None:
        try:
            super().connect(calibrate)
        except BaseException:
            _close_both_arms(self.right_arm, self.left_arm, suppress_errors=True)
            raise

    def disconnect(self) -> None:
        _close_both_arms(self.right_arm, self.left_arm, suppress_errors=False)
