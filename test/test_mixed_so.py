"""Contract tests for the mixed SO-101 / eight-motor SO-100 pair."""

import json
from pathlib import Path
import tempfile
import unittest

from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.motors.motors_bus import MotorCalibration
from lerobot.robots.so_follower import SOFollowerConfig
from lerobot.robots.so_follower import SOFollowerRobotConfig
from lerobot.teleoperators.so_leader import SOLeaderConfig
from lerobot.teleoperators.so_leader import SOLeaderTeleopConfig


class MixedSOTest(unittest.TestCase):
    def test_so100_calibration_sweeps_all_eight_motors(self):
        from commands.mixed_so import _EightMotorSOFollower, _EightMotorSOLeader, SO100_MOTOR_NAMES

        class CalibrationBus:
            def __init__(self):
                self.full_turn_motors = None
                self.written = None

            def record_calibration(self, mode, full_turn_motors):
                self.full_turn_motors = tuple(full_turn_motors)
                return {
                    name: MotorCalibration(
                        id=index, drive_mode=0, homing_offset=0, range_min=0, range_max=4095
                    )
                    for index, name in enumerate(SO100_MOTOR_NAMES, start=1)
                }

            def write_calibration(self, calibration):
                self.written = calibration

        with tempfile.TemporaryDirectory() as temp_dir:
            for arm_type, config_type in (
                (_EightMotorSOFollower, SOFollowerRobotConfig),
                (_EightMotorSOLeader, SOLeaderTeleopConfig),
            ):
                with self.subTest(arm=arm_type.__name__):
                    arm = arm_type(
                        config_type(id=arm_type.__name__, port="/dev/null", calibration_dir=Path(temp_dir)),
                        (1, 2, 3, 4, 5, 6, 7, 8),
                    )
                    arm.bus = CalibrationBus()
                    arm.calibrate()
                    self.assertEqual(arm.bus.full_turn_motors, ())
                    self.assertEqual(set(arm.bus.written), set(SO100_MOTOR_NAMES))
                    self.assertEqual(set(json.loads(arm.calibration_fpath.read_text())), set(SO100_MOTOR_NAMES))

    def test_mixed_pair_exposes_six_plus_eight_motor_actions(self):
        from commands.mixed_so import (
            MixedSOFollower,
            MixedSOFollowerConfig,
            MixedSOLeader,
            MixedSOLeaderConfig,
        )

        motor_ids = (1, 2, 3, 4, 5, 6, 7, 8)
        follower = MixedSOFollower(
            MixedSOFollowerConfig(
                id="test_mixed_follower",
                left_arm_config=SOFollowerConfig(port="/dev/null"),
                right_arm_config=SOFollowerConfig(port="/dev/null"),
                so100_motor_ids=motor_ids,
            )
        )
        leader = MixedSOLeader(
            MixedSOLeaderConfig(
                id="test_mixed_leader",
                left_arm_config=SOLeaderConfig(port="/dev/null"),
                right_arm_config=SOLeaderConfig(port="/dev/null"),
                so100_motor_ids=motor_ids,
            )
        )

        expected = {
            "left_shoulder_pan.pos",
            "left_shoulder_lift.pos",
            "left_elbow_flex.pos",
            "left_wrist_flex.pos",
            "left_wrist_roll.pos",
            "left_joint_6.pos",
            "left_joint_7.pos",
            "left_gripper.pos",
            "right_shoulder_pan.pos",
            "right_shoulder_lift.pos",
            "right_elbow_flex.pos",
            "right_wrist_flex.pos",
            "right_wrist_roll.pos",
            "right_gripper.pos",
        }
        self.assertEqual(set(follower.action_features), expected)
        self.assertEqual(set(leader.action_features), expected)
        self.assertEqual(follower.left_arm.bus.motors["gripper"].id, 8)
        self.assertEqual(leader.left_arm.bus.motors["gripper"].id, 8)


    def test_mixed_pair_rejects_duplicate_so100_motor_ids(self):
        from commands.mixed_so import MixedSOFollowerConfig

        with self.assertRaisesRegex(ValueError, "distinct"):
            MixedSOFollowerConfig(
                left_arm_config=SOFollowerConfig(port="/dev/null"),
                right_arm_config=SOFollowerConfig(port="/dev/null"),
                so100_motor_ids=(1, 2, 3, 4, 5, 6, 7, 7),
            )

    def test_three_cameras_keep_distinct_dataset_names(self):
        from commands.mixed_so import MixedSOFollower, MixedSOFollowerConfig

        camera = OpenCVCameraConfig(index_or_path=0, width=640, height=480, fps=30)
        follower = MixedSOFollower(
            MixedSOFollowerConfig(
                id="test_mixed_cameras",
                left_arm_config=SOFollowerConfig(port="/dev/null", cameras={"wrist": camera}),
                right_arm_config=SOFollowerConfig(port="/dev/null", cameras={"wrist": camera}),
                cameras={"head": camera},
                so100_motor_ids=(1, 2, 3, 4, 5, 6, 7, 8),
            )
        )

        expected = {"left_wrist", "right_wrist", "head"}
        self.assertEqual(set(follower.cameras), expected)
        self.assertEqual({key for key in follower.observation_features if key in expected}, expected)

    def test_rejects_stale_so100_calibration_ids_before_connecting(self):
        from commands.mixed_so import MixedSOFollower, MixedSOFollowerConfig

        names = (
            "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex",
            "wrist_roll", "joint_6", "joint_7", "gripper",
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            calibration = {
                name: {"id": i, "drive_mode": 0, "homing_offset": 0, "range_min": 0, "range_max": 4095}
                for i, name in enumerate(names, start=1)
            }
            calibration["gripper"]["id"] = 7
            Path(temp_dir, "test_mixed_left.json").write_text(json.dumps(calibration))

            with self.assertRaisesRegex(ValueError, "calibration.*ID"):
                MixedSOFollower(
                    MixedSOFollowerConfig(
                        id="test_mixed",
                        calibration_dir=Path(temp_dir),
                        left_arm_config=SOFollowerConfig(port="/dev/null"),
                        right_arm_config=SOFollowerConfig(port="/dev/null"),
                        so100_motor_ids=(1, 2, 3, 4, 5, 6, 7, 8),
                    )
                )

    def test_failed_second_arm_connect_closes_both_buses(self):
        from commands.mixed_so import MixedSOFollower, MixedSOFollowerConfig

        class FakeBus:
            def __init__(self):
                self.is_connected = False
                self.torque_disabled = False

            def disconnect(self, disable_torque=True):
                self.torque_disabled = disable_torque
                self.is_connected = False

        class FakeArm:
            def __init__(self, fail=False):
                self.bus = FakeBus()
                self.cameras = {}
                self.fail = fail

            @property
            def is_connected(self):
                return self.bus.is_connected

            def connect(self, calibrate=True):
                self.bus.is_connected = True
                if self.fail:
                    raise RuntimeError("second arm failed")

        robot = MixedSOFollower(
            MixedSOFollowerConfig(
                id="test_connect",
                left_arm_config=SOFollowerConfig(port="/dev/null"),
                right_arm_config=SOFollowerConfig(port="/dev/null"),
                so100_motor_ids=(1, 2, 3, 4, 5, 6, 7, 8),
            )
        )
        robot.left_arm = FakeArm()
        robot.right_arm = FakeArm(fail=True)

        with self.assertRaisesRegex(RuntimeError, "second arm failed"):
            robot.connect()

        self.assertFalse(robot.left_arm.bus.is_connected)
        self.assertFalse(robot.right_arm.bus.is_connected)
        self.assertTrue(robot.left_arm.bus.torque_disabled)
        self.assertTrue(robot.right_arm.bus.torque_disabled)
