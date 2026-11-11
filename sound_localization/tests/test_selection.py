import unittest

from selection import CircularFilter, angular_delta, choose_channel, target_matches


class SelectionTests(unittest.TestCase):
    def test_wraparound_is_short_path(self):
        self.assertAlmostEqual(angular_delta(2, 358), 4)

    def test_filter_crosses_zero_without_jump(self):
        filt = CircularFilter(alpha=0.5, max_speed_deg_s=360)
        filt.update(358, now=1.0)
        value = filt.update(2, now=1.1)
        self.assertTrue(value < 1 or value > 359)

    def test_speed_limit(self):
        filt = CircularFilter(alpha=1, max_speed_deg_s=30)
        filt.update(10, now=1.0)
        value = filt.update(190, now=1.1)
        self.assertLessEqual(abs(angular_delta(value, 10)), 3.1)

    def test_auto_selection_avoids_clipped_channel(self):
        self.assertEqual(choose_channel([0.8, 0.7], [0.4, 0.0]), 1)

    def test_target_gate_uses_circular_distance(self):
        self.assertTrue(target_matches(359, 1, 5))
        self.assertFalse(target_matches(0, 30, 15))


if __name__ == "__main__":
    unittest.main()
