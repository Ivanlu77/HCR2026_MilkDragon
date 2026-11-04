import base64
import io
import tempfile
import time
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from audio_service import AudioService
from speaker_tracking import SpeakerTracker


class AudioServiceTests(unittest.TestCase):
    def setUp(self):
        self.service = AudioService()
        self.pcm = b"\x01\x00" * 1024
        self.service.publish(self.pcm, 100, False)

    def test_slow_subscriber_drops_old_blocks_without_blocking_other_clients(self):
        slow = self.service.subscribe()
        fast = self.service.subscribe()
        for index in range(40):
            self.service.publish(self.pcm, 101 + index * 0.064, True)
            block = fast.get_nowait()
            self.assertEqual(base64.b64decode(block["pcm_base64"]), self.pcm)
        self.assertEqual(slow.qsize(), 16)
        self.assertEqual(slow.get_nowait()["sequence"], 25)
        self.service.unsubscribe(slow)
        self.service.unsubscribe(fast)
        self.assertFalse(self.service.subscribers)

    def test_preroll_stop_and_wav_are_sample_exact(self):
        job = self.service.start_capture({"pre_roll_s": 0.032, "task_id": "task1"})
        self.service.publish(self.pcm, 100.064, True)
        result = self.service.snapshot(job["capture_id"], stop=True)
        self.assertEqual(result["frames"], 512 + 1024)
        self.assertEqual(result["task_id"], "task1")
        with wave.open(io.BytesIO(self.service.wav(job["capture_id"]))) as wav:
            self.assertEqual((wav.getframerate(), wav.getnchannels(), wav.getsampwidth()), (16000, 1, 2))
            self.assertEqual(wav.readframes(2000), self.pcm[-1024:] + self.pcm)
        self.assertEqual(self.service.snapshot(job["capture_id"], stop=True), result)

    def test_duration_limit_trims_final_block(self):
        job = self.service.start_capture({"pre_roll_s": 0, "max_duration_s": 1})
        for index in range(16):
            self.service.publish(self.pcm, 101 + index * 0.064, True)
        result = self.service.snapshot(job["capture_id"])
        self.assertEqual(result["frames"], 16000)
        self.assertEqual(result["stop_reason"], "MAX_DURATION")

    def test_no_speech_timeout_and_interruption_cannot_download_successful_wav(self):
        with patch("audio_service.time.monotonic", return_value=10):
            self.service.publish(self.pcm, 100, False)
            job = self.service.start_capture({"no_speech_timeout_s": 1})
        with patch("audio_service.time.monotonic", return_value=10.5):
            self.service.publish(self.pcm, 100.5, False)
        with patch("audio_service.time.monotonic", return_value=11):
            self.service.publish(self.pcm, 101, False)
            self.assertEqual(self.service.snapshot(job["capture_id"])["error"], "NO_SPEECH")
        with self.assertRaises(RuntimeError):
            self.service.wav(job["capture_id"])
        self.service.publish(self.pcm, 103, True)
        job = self.service.start_capture({})
        self.service.fail("CAPTURE_INTERRUPTED")
        self.assertEqual(self.service.snapshot(job["capture_id"])["state"], "failed")
        self.assertFalse(self.service.history)

    def test_stalled_audio_and_invalid_limits(self):
        job = self.service.start_capture({})
        with patch("audio_service.time.monotonic", return_value=time.monotonic() + 2):
            self.assertEqual(self.service.snapshot(job["capture_id"])["error"], "AUDIO_UNAVAILABLE")
        for value in (float("nan"), 0, 61):
            with self.assertRaises(ValueError):
                self.service.start_capture({"max_duration_s": value})

    def test_audio_resuming_after_stall_fails_previous_capture(self):
        with patch("audio_service.time.monotonic", return_value=10):
            self.service.publish(self.pcm, 100, True)
            job = self.service.start_capture({})
        with patch("audio_service.time.monotonic", return_value=12):
            self.service.publish(self.pcm, 102, True)
            self.assertEqual(self.service.snapshot(job["capture_id"])["state"], "failed")
            self.assertEqual(len(self.service.history), 1)


class DirectionContractTests(unittest.TestCase):
    def test_stopped_processing_expires_and_wall_clock_does_not_control_timeout(self):
        tracker = SpeakerTracker()
        with patch("speaker_tracking.time.monotonic", return_value=10):
            tracker.process([], 16000, {"timestamp": time.time(), "received_monotonic": 10,
                "DOA_VALUE": [0, 1], "AEC_AZIMUTH_VALUES": [0, 0, 0, 1]})
        with patch("speaker_tracking.time.monotonic", return_value=10.1):
            result = tracker.snapshot()
            self.assertTrue(result["valid"])
            self.assertAlmostEqual(result["azimuth_rad"], 1)
        with patch("speaker_tracking.time.monotonic", return_value=11):
            result = tracker.snapshot()
            self.assertFalse(result["valid"])
            self.assertFalse(result["speech_detected"])
            self.assertIsNone(result["azimuth_rad"])

    def test_invalid_angle_after_valid_angle_is_not_reused(self):
        tracker = SpeakerTracker()
        telemetry = {"timestamp": 100, "DOA_VALUE": [0, 1], "AEC_AZIMUTH_VALUES": [0, 0, 0, 1]}
        tracker.process([], 16000, telemetry, now=100)
        telemetry["AEC_AZIMUTH_VALUES"][3] = float("nan")
        self.assertFalse(tracker.process([], 16000, telemetry, now=100.1)["valid"])

    def test_orientation_persists(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "orientation.json")
            tracker = SpeakerTracker(config_path=path)
            tracker.calibrate_front(123)
            with patch.dict("os.environ", {}, clear=True):
                restored = SpeakerTracker(robot_forward_offset_deg=None, config_path=path)
            self.assertEqual(restored.offset, 237)


if __name__ == "__main__":
    unittest.main()
