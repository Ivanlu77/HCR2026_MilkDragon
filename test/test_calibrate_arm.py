"""One-arm calibration must select the dual rig's device and release its bus."""

import json
from pathlib import Path
import tempfile
import unittest

from lerobot.motors.motors_bus import MotorCalibration


class CalibrateArmTest(unittest.TestCase):
    def test_so101_calibration_sweeps_all_six_motors(self):
        from commands.calibrate_arm import build_arm

        names = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")

        class CalibrationBus:
            def __init__(self):
                self.full_turn_motors = None

            def record_calibration(self, mode, full_turn_motors):
                self.full_turn_motors = tuple(full_turn_motors)
                return {
                    name: MotorCalibration(
                        id=index, drive_mode=0, homing_offset=0, range_min=0, range_max=4095
                    )
                    for index, name in enumerate(names, start=1)
                }

            def write_calibration(self, calibration):
                pass

        with tempfile.TemporaryDirectory() as temp_dir:
            for role in ("so101-follower", "so101-leader"):
                with self.subTest(role=role):
                    arm = build_arm(
                        role,
                        follower_id="test_six_follower",
                        leader_id="test_six_leader",
                        so100_motor_ids=(1, 2, 3, 4, 5, 6, 7, 8),
                    )
                    arm.calibration = {}
                    arm.calibration_fpath = Path(temp_dir, f"{role}.json")
                    arm.bus = CalibrationBus()
                    arm.calibrate()
                    self.assertEqual(arm.bus.full_turn_motors, ())
                    self.assertEqual(set(json.loads(arm.calibration_fpath.read_text())), set(names))

    def test_four_roles_use_dual_rig_ports_ids_and_motor_counts(self):
        from commands.calibrate_arm import build_arm

        cases = (
            ("so100-follower", "5AE6085963", "mixed_follower_so100_left_left", 8),
            ("so100-leader", "58FA092587", "mixed_leader_so100_left_left", 8),
            ("so101-follower", "58CD176748", "mixed_follower_so100_left_right", 6),
            ("so101-leader", "5A46084459", "mixed_leader_so100_left_right", 6),
        )
        for role, serial, calibration_id, count in cases:
            with self.subTest(role=role):
                arm = build_arm(
                    role,
                    follower_id="mixed_follower_so100_left",
                    leader_id="mixed_leader_so100_left",
                    so100_motor_ids=(1, 2, 3, 4, 5, 6, 7, 8),
                )
                self.assertIn(serial, arm.bus.port)
                self.assertEqual(arm.id, calibration_id)
                self.assertEqual(len(arm.bus.motors), count)
                self.assertEqual(arm.bus.motors["gripper"].id, count)

    def test_calibration_failure_disables_torque_and_closes_bus(self):
        from commands.calibrate_arm import calibrate_device

        class Bus:
            is_connected = False
            torque_disabled = False

            def disconnect(self, disable_torque=True):
                self.torque_disabled = disable_torque
                self.is_connected = False

        class Arm:
            def __init__(self):
                self.bus = Bus()
                self.cameras = {}
                self.calibrate_flag = None

            def connect(self, calibrate=True):
                self.calibrate_flag = calibrate
                self.bus.is_connected = True

            def calibrate(self):
                raise RuntimeError("calibration interrupted")

        arm = Arm()
        with self.assertRaisesRegex(RuntimeError, "calibration interrupted"):
            calibrate_device(arm)
        self.assertFalse(arm.calibrate_flag)
        self.assertFalse(arm.bus.is_connected)
        self.assertTrue(arm.bus.torque_disabled)
