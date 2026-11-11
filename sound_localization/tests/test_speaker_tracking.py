import math
import unittest

from speaker_tracking import SpeakerTracker


class SpeakerTrackerTests(unittest.TestCase):
    @staticmethod
    def telemetry(angle_deg, speech=1, timestamp=100.0):
        return {
            "DOA_VALUE": [90, speech],  # gate only; angle is intentionally not used
            "AEC_AZIMUTH_VALUES": [0.0, math.pi / 2, 0.0, math.radians(angle_deg)],
            "timestamp": timestamp,
        }

    def test_selected_beam_is_circularly_smoothed_across_zero(self):
        tracker = SpeakerTracker()
        tracker.process([], 16000, self.telemetry(359), now=100.0)
        result = tracker.process([], 16000, self.telemetry(1, timestamp=100.02), now=100.02)
        angle = result["target_azimuth"]
        self.assertTrue(angle < 2.0 or angle > 358.0, angle)
        self.assertLess(min(angle, 360 - angle), 1.0)

    def test_robot_front_offset_applies_to_selected_beam(self):
        tracker = SpeakerTracker()
        tracker.calibrate_front(123.0)
        result = tracker.process([], 16000, self.telemetry(123), now=100.0)
        self.assertAlmostEqual(result["target_azimuth"], 0.0)
        self.assertAlmostEqual(result["target_azimuth_device"], 123.0)

    def test_speech_stop_holds_angle_then_expires_after_300ms(self):
        tracker = SpeakerTracker()
        tracker.process([], 16000, self.telemetry(45), now=100.0)
        stopped = tracker.process([], 16000, self.telemetry(190, speech=0, timestamp=100.1), now=100.1)
        self.assertEqual(stopped["direction_status"], "held")
        self.assertAlmostEqual(stopped["target_azimuth"], 45.0)
        within = tracker.snapshot(now=100.39)
        self.assertAlmostEqual(within["target_azimuth"], 45.0)
        expired = tracker.snapshot(now=100.41)
        self.assertIsNone(expired["target_azimuth"])
        self.assertEqual(expired["direction_status"], "unavailable")

    def test_speech_resume_updates_immediately_from_new_beam_angle(self):
        tracker = SpeakerTracker()
        tracker.process([], 16000, self.telemetry(45), now=100.0)
        tracker.process([], 16000, self.telemetry(200, speech=0, timestamp=100.1), now=100.1)
        resumed = tracker.process([], 16000, self.telemetry(70, timestamp=100.2), now=100.2)
        self.assertEqual(resumed["direction_status"], "available")
        self.assertNotEqual(resumed["target_azimuth"], 45.0)
        self.assertTrue(0 <= resumed["target_azimuth"] < 360)

    def test_invalid_or_stale_telemetry_is_unavailable(self):
        tracker = SpeakerTracker()
        bad = self.telemetry(45)
        bad["AEC_AZIMUTH_VALUES"][3] = float("nan")
        result = tracker.process([], 16000, bad, now=100.0)
        self.assertIsNone(result["target_azimuth"])
        stale = self.telemetry(45, timestamp=90.0)
        result = tracker.process([], 16000, stale, now=100.0)
        self.assertIsNone(result["target_azimuth"])


if __name__ == "__main__":
    unittest.main()
