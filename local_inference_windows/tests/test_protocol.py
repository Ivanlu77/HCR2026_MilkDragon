import math
import unittest

from local_inference_windows.protocol import JOINT_NAMES, ordered_positions, validate_action


class ProtocolTests(unittest.TestCase):
    def test_orders_joint_state_by_name(self):
        names = list(reversed(JOINT_NAMES))
        positions = list(range(6))
        self.assertEqual(ordered_positions(names, positions), list(reversed(positions)))

    def test_missing_joint_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing joints"):
            ordered_positions(JOINT_NAMES[:-1], [0] * 5)

    def test_action_rejects_wrong_shape_and_nonfinite_values(self):
        with self.assertRaisesRegex(ValueError, "six"):
            validate_action([0] * 5)
        with self.assertRaisesRegex(ValueError, "finite"):
            validate_action([0, 0, 0, 0, 0, math.nan])


if __name__ == "__main__":
    unittest.main()
