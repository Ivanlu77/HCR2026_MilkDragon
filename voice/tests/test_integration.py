"""Run from voice/: python -m unittest discover -s tests"""
import math
import threading
import time
import unittest

import numpy as np

from wake_response import WakeResponse, build_wake_event
from xvf_client import Direction, DirectionHistory, Rechunker


def tracking(azimuth, stamp, valid=True, age_ms=0):
    return {"valid": valid, "azimuth_rad": azimuth, "measurement_stamp": stamp, "age_ms": age_ms,
            "frame_id": "mic_array_link"}


class RechunkerTests(unittest.TestCase):
    def test_1024_sample_blocks_become_1280_without_losing_samples(self):
        rechunker = Rechunker(1280)
        samples = np.arange(1024 * 5, dtype=np.int16)
        chunks = []
        for i in range(5):
            chunks += rechunker.push(samples[i * 1024:(i + 1) * 1024].tobytes())
        self.assertEqual([len(c) for c in chunks], [1280] * 4)
        self.assertTrue(np.array_equal(np.concatenate(chunks), samples))
        self.assertEqual(chunks[0].dtype, np.int16)


class DirectionHistoryTests(unittest.TestCase):
    def test_wake_direction_survives_after_the_server_goes_invalid(self):
        history = DirectionHistory()
        for i in range(3):
            history.add(tracking(1.0, stamp=i), now=100.0 + i * 0.15)
        history.add(tracking(None, stamp=None, valid=False), now=100.8)
        direction = history.estimate(now=100.9)
        self.assertAlmostEqual(direction.yaw_rad, 1.0)
        self.assertAlmostEqual(direction.confidence, 1.0)

    def test_angles_either_side_of_zero_average_to_zero_not_pi(self):
        history = DirectionHistory()
        history.add(tracking(math.radians(350), stamp=1), now=100.0)
        history.add(tracking(math.radians(10), stamp=2), now=100.1)
        self.assertAlmostEqual(history.estimate(now=100.2).yaw_rad, 0.0, places=6)

    def test_behind_on_the_right_is_a_short_negative_turn(self):
        history = DirectionHistory()
        history.add(tracking(math.radians(270), stamp=1), now=100.0)
        self.assertAlmostEqual(history.estimate(now=100.1).yaw_rad, -math.pi / 2)

    def test_repeated_measurement_counts_once(self):
        history = DirectionHistory()
        for now in (100.0, 100.1, 100.2):
            history.add(tracking(1.0, stamp=7), now=now)
        self.assertEqual(history.estimate(now=100.3).samples, 1)

    def test_few_readings_lower_the_confidence(self):
        history = DirectionHistory()
        history.add(tracking(1.0, stamp=1), now=100.0)
        self.assertLess(history.estimate(now=100.1).confidence, 0.5)

    def test_disagreeing_readings_lower_the_confidence(self):
        history = DirectionHistory()
        for i, azimuth in enumerate((0.0, 2.1, 4.2)):
            history.add(tracking(azimuth, stamp=i), now=100.0)
        self.assertLess(history.estimate(now=100.1).confidence, 0.1)

    def test_readings_older_than_the_window_are_ignored(self):
        history = DirectionHistory(window=1.5)
        history.add(tracking(1.0, stamp=1), now=100.0)
        self.assertIsNone(history.estimate(now=102.0))

    def test_age_dates_the_reading_back(self):
        history = DirectionHistory(window=1.5)
        history.add(tracking(1.0, stamp=1, age_ms=1000), now=100.0)
        self.assertIsNone(history.estimate(now=100.6))

    def test_readings_while_robot_talks_or_turns_are_dropped(self):
        history = DirectionHistory()
        history.add(tracking(1.0, stamp=1), now=100.0)
        history.set_listening(False)
        history.add(tracking(2.0, stamp=2), now=100.1)
        self.assertAlmostEqual(history.estimate(now=100.2).yaw_rad, 1.0)
        history.set_listening(True)  # nothing from before the response carries over
        self.assertIsNone(history.estimate(now=100.3))

    def test_sign_flips_a_mirrored_mounting(self):
        history = DirectionHistory(sign=-1)
        history.add(tracking(1.0, stamp=1), now=100.0)
        self.assertAlmostEqual(history.estimate(now=100.1).yaw_rad, -1.0)


class WakeEventTests(unittest.TestCase):
    def test_with_direction(self):
        event = build_wake_event("MilkDragon", Direction(1.57, 0.8, 5), "mic_array_link")
        self.assertEqual(event["type"], "interaction.wake")
        self.assertTrue(event["has_doa"])
        self.assertEqual(event["doa_yaw_rad"], 1.57)
        self.assertEqual(event["doa_confidence"], 0.8)
        self.assertEqual(event["doa_frame_id"], "mic_array_link")
        self.assertIsNone(event["task_id"])

    def test_without_direction(self):
        event = build_wake_event("MilkDragon", None, "mic_array_link")
        self.assertFalse(event["has_doa"])
        self.assertIsNone(event["doa_yaw_rad"])
        self.assertEqual(event["doa_confidence"], 0.0)


class GatedTurn:
    """A turn that lasts until the test releases it."""

    def __init__(self, error=None):
        self.started = threading.Event()
        self.release = threading.Event()
        self.error = error
        self.yaw = None

    def turn(self, yaw_rad):
        self.yaw = yaw_rad
        self.started.set()
        self.release.wait(5)
        if self.error:
            raise self.error


class WakeResponseTests(unittest.TestCase):
    def wait_finished(self, response):
        self.assertTrue(response.turn_finished.wait(5))

    def test_turn_starts_without_waiting_for_the_acknowledgement(self):
        turner = GatedTurn()
        response = WakeResponse(ack_end=time.monotonic() + 60, turner=turner, yaw_rad=1.0)
        self.assertTrue(turner.started.wait(5))
        self.assertEqual(turner.yaw, 1.0)
        self.assertFalse(response.done(time.monotonic()))
        turner.release.set()

    def test_command_waits_for_a_turn_that_outlasts_the_acknowledgement(self):
        turner = GatedTurn()
        response = WakeResponse(ack_end=100.0, turner=turner, yaw_rad=1.0)
        self.assertTrue(turner.started.wait(5))
        self.assertFalse(response.done(200.0))
        turner.release.set()
        self.wait_finished(response)
        self.assertTrue(response.done(200.0))

    def test_command_waits_for_an_acknowledgement_that_outlasts_the_turn(self):
        turner = GatedTurn()
        turner.release.set()
        response = WakeResponse(ack_end=100.0, turner=turner, yaw_rad=1.0)
        self.wait_finished(response)
        self.assertFalse(response.done(99.0))
        self.assertTrue(response.done(100.0))

    def test_no_direction_means_no_turn(self):
        turner = GatedTurn()
        response = WakeResponse(ack_end=100.0, turner=turner, yaw_rad=None)
        self.assertFalse(turner.started.is_set())
        self.assertTrue(response.done(100.0))

    def test_failed_turn_still_lets_the_command_through(self):
        turner = GatedTurn(error=RuntimeError("base unavailable"))
        turner.release.set()
        response = WakeResponse(ack_end=100.0, turner=turner, yaw_rad=1.0)
        self.wait_finished(response)
        self.assertTrue(response.done(100.0))


if __name__ == "__main__":
    unittest.main()
