"""Check dual-arm command lines without connecting to hardware."""

import os
from pathlib import Path
import shlex
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[1]


def dry_run(script: str, *args: str) -> list[str]:
    env = {**os.environ, "DRY_RUN": "1"}
    result = subprocess.run(
        ["bash", str(ROOT / "commands" / script), *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise AssertionError(f"{script} dry run failed ({result.returncode}): {result.stderr}")
    return shlex.split(result.stdout)


class DualArmScriptsTest(unittest.TestCase):
    def test_record_command_uses_both_arms_and_three_cameras(self):
        args = dry_run("record_dual.sh", "jay/dual_test", "Stack blocks")

        self.assertEqual(args[:3], ["python", "-m", "commands.mixed_record"])
        self.assertIn("--robot.type=mixed_so_follower", args)
        self.assertIn("--teleop.type=mixed_so_leader", args)
        self.assertIn("--robot.so100_motor_ids=[1,2,3,4,5,6,7,8]", args)
        self.assertIn("--teleop.so100_motor_ids=[1,2,3,4,5,6,7,8]", args)
        self.assertIn("--robot.id=mixed_follower_so100_left", args)
        self.assertIn("--teleop.id=mixed_leader_so100_left", args)
        self.assertIn("--dataset.repo_id=jay/dual_test", args)
        self.assertIn("--dataset.single_task=Stack blocks", args)
        self.assertIn("--resume=false", args)
        self.assertIn("--robot.left_arm_config.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5AE6085963-if00", args)
        self.assertIn("--robot.right_arm_config.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_58CD176748-if00", args)
        self.assertIn("--teleop.left_arm_config.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_58FA092587-if00", args)
        self.assertIn("--teleop.right_arm_config.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5A46084459-if00", args)
        self.assertTrue(any(a.startswith("--robot.left_arm_config.cameras=") and "2.4.3:1.0" in a for a in args))
        self.assertTrue(any(a.startswith("--robot.right_arm_config.cameras=") and "2.2:1.0" in a for a in args))
        self.assertTrue(any(a.startswith("--robot.cameras=") and "head" in a for a in args))

    def test_teleop_command_uses_same_pair(self):
        args = dry_run("teleop_vision_dual.sh")

        self.assertEqual(args[:3], ["python", "-m", "commands.mixed_teleop"])
        self.assertIn("--robot.type=mixed_so_follower", args)
        self.assertIn("--teleop.type=mixed_so_leader", args)
        self.assertIn("--robot.so100_motor_ids=[1,2,3,4,5,6,7,8]", args)
        self.assertIn("--teleop.so100_motor_ids=[1,2,3,4,5,6,7,8]", args)
        self.assertIn("--robot.id=mixed_follower_so100_left", args)
        self.assertIn("--teleop.id=mixed_leader_so100_left", args)
        self.assertTrue(any(a.startswith("--robot.left_arm_config.cameras=") and "2.4.3:1.0" in a for a in args))
        self.assertTrue(any(a.startswith("--robot.right_arm_config.cameras=") and "2.2:1.0" in a for a in args))


if __name__ == "__main__":
    unittest.main()
