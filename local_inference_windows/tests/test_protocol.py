import math
import unittest

from local_inference_windows.protocol import (
    JOINT_NAMES, ordered_positions, timed_action_chunk, validate_action, validate_action_chunk,
)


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

    def test_action_chunk_keeps_only_requested_six_joint_steps(self):
        steps = [[float(i)] * 6 for i in range(4)]
        self.assertEqual(validate_action_chunk(steps, 3), steps[:3])

    def test_action_chunk_rejects_insufficient_or_invalid_steps(self):
        with self.assertRaisesRegex(ValueError, "shorter"):
            validate_action_chunk([[0.0] * 6], 2)
        with self.assertRaisesRegex(ValueError, "finite"):
            validate_action_chunk([[math.nan] * 6], 1)

    def test_timed_action_chunk_schedules_30_hz_targets(self):
        chunk = [[float(i)] * 6 for i in range(3)]
        self.assertEqual(timed_action_chunk(chunk, 30), [
            (chunk[0], 0), (chunk[1], 33_333_333), (chunk[2], 66_666_667),
        ])

    def test_timed_action_chunk_rejects_invalid_rate(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            timed_action_chunk([[0.0] * 6], 0)


if __name__ == "__main__":
    unittest.main()
