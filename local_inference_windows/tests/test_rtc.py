import unittest

import torch

from local_inference_windows.protocol import (
    estimate_delay, prefix_offset, rtc_frame_id, split_stamp,
)

try:  # server.py needs rclpy; the planner itself does not
    from local_inference_windows.server import RtcPlanner
except ImportError:  # pragma: no cover - environments without ROS 2
    RtcPlanner = None

S = 1_000_000_000
T0 = 1_700_000_000 * S


class ProtocolRtcTests(unittest.TestCase):
    def test_frame_id_requires_consistent_delay_and_source(self):
        self.assertEqual(rtc_frame_id(0, 0), "policy_action_rtc:0:0")
        self.assertEqual(rtc_frame_id(9, 123), "policy_action_rtc:9:123")
        for delay, source in ((3, 0), (0, 5), (-1, 5)):
            with self.assertRaises(ValueError):
                rtc_frame_id(delay, source)

    def test_stamp_split_and_prefix_offset(self):
        self.assertEqual(split_stamp(T0 + 5), (1_700_000_000, 5))
        self.assertEqual(prefix_offset(T0 + S // 3, T0, 30), 10)
        self.assertEqual(prefix_offset(T0 + 12_000_000, T0, 30), 0)  # rounds to grid

    def test_delay_estimate_is_bounded(self):
        self.assertEqual(estimate_delay(0.30, 30, 15, 30), 9)
        self.assertEqual(estimate_delay(0.31, 30, 15, 30), 10)
        self.assertEqual(estimate_delay(None, 30, 15, 30), 15)  # unknown: full trained delay
        self.assertEqual(estimate_delay(2.0, 30, 15, 30), 15)
        self.assertEqual(estimate_delay(0.30, 30, 15, 4), 4)
        self.assertEqual(estimate_delay(0.30, 30, 15, 0), 0)


@unittest.skipIf(RtcPlanner is None, "rclpy is not importable")
class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.planner = RtcPlanner(30, 15, transport_margin_s=0.06, confirm_timeout_s=0.25)

    def test_first_chunk_is_fresh_and_aligned_to_observation(self):
        self.assertEqual(self.planner.plan(T0, 0), (T0, 0, 0, None))

    def test_continuation_uses_unexecuted_actions_of_active_chunk(self):
        chunk = torch.arange(40, dtype=torch.float32)[:, None].repeat(1, 12)
        self.planner.record(T0, chunk, turnaround_s=0.30, now=100.0)
        observation = T0 + 400_000_000 + 5_000_000  # 12.15 steps later
        anchor, delay, source, prefix = self.planner.plan(observation, T0)
        self.assertEqual(source, T0)
        self.assertEqual(anchor, T0 + 400_000_000)  # snapped to the old grid
        self.assertEqual(delay, 11)  # ceil((0.30 + 0.06) * 30)
        self.assertEqual(prefix[0, 0].item(), 12.0)
        self.assertEqual(len(prefix), 28)

    def test_short_leftover_is_padded_with_its_last_action(self):
        chunk = torch.arange(40, dtype=torch.float32)[:, None].repeat(1, 12)
        self.planner.record(T0, chunk, turnaround_s=0.30, now=100.0)
        _, delay, _, prefix = self.planner.plan(T0 + 38 * S // 30, T0)
        self.assertEqual(delay, 2)
        self.assertEqual(prefix[:, 0].tolist(), [38.0, 39.0])

    def test_unknown_or_expired_source_starts_fresh(self):
        chunk = torch.zeros(40, 12)
        self.planner.record(T0, chunk, turnaround_s=0.3, now=100.0)
        self.assertEqual(self.planner.plan(T0 + S, T0 + 7)[1:3], (0, 0))
        self.assertEqual(self.planner.plan(T0 + 2 * S, T0)[1:3], (0, 0))  # beyond its 40 points

    def test_waits_for_robot_to_confirm_last_chunk(self):
        self.planner.record(T0, torch.zeros(40, 12), turnaround_s=0.3, now=100.0)
        self.assertTrue(self.planner.waiting_for_confirmation(0, 100.1))
        self.assertFalse(self.planner.waiting_for_confirmation(T0, 100.1))
        self.assertFalse(self.planner.waiting_for_confirmation(0, 100.3))  # treated as rejected

    def test_history_is_bounded(self):
        for index in range(20):
            self.planner.record(T0 + index, torch.zeros(40, 12), turnaround_s=0.3, now=100.0)
        self.assertEqual(len(self.planner.history), 8)
        self.assertIn(T0 + 19, self.planner.history)


if __name__ == "__main__":
    unittest.main()
