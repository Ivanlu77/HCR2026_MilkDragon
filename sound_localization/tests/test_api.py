"""Exercise real HTTP framing with synthetic audio; no ALSA/USB required."""
import base64
import io
import json
import threading
import time
import unittest
import wave
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest.mock import patch

from audio_service import AudioService
import server


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.service = AudioService()
        self.patch = patch.object(server.audio, "service", self.service)
        self.patch.start()
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        self.http.daemon_threads = True
        self.thread = threading.Thread(target=self.http.serve_forever, daemon=True)
        self.thread.start()
        self.base = "http://127.0.0.1:" + str(self.http.server_port)

    def tearDown(self):
        self.service.fail("SERVICE_STOPPED")
        self.http.shutdown()
        self.http.server_close()
        self.thread.join()
        self.patch.stop()

    def request(self, path, body=None):
        return urlopen(Request(self.base + path,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"}), timeout=3)

    def publish(self):
        self.service.publish(b"\x01\x00" * 1024, time.time(), True)

    def test_capture_lifecycle_and_error_statuses(self):
        with self.assertRaises(HTTPError) as error:
            self.request("/api/health")
        self.addCleanup(error.exception.close)
        self.assertEqual(error.exception.code, 503)
        self.publish()
        with self.request("/api/health") as response:
            self.assertTrue(json.load(response)["audio_ready"])
        with self.request("/api/captures", {}) as response:
            self.assertEqual(response.status, 201)
            identifier = json.load(response)["capture_id"]
        with self.assertRaises(HTTPError) as error:
            self.request("/api/captures", {})
        self.addCleanup(error.exception.close)
        self.assertEqual(error.exception.code, 409)
        with self.assertRaises(HTTPError) as error:
            self.request(f"/api/captures/{identifier}/audio")
        self.addCleanup(error.exception.close)
        self.assertEqual(error.exception.code, 409)
        self.publish()
        with self.request(f"/api/captures/{identifier}/stop", {}) as response:
            self.assertEqual(json.load(response)["state"], "complete")
        with self.request(f"/api/captures/{identifier}/audio") as response:
            self.assertEqual(response.headers["Content-Type"], "audio/wav")
            with wave.open(io.BytesIO(response.read())) as wav:
                self.assertEqual(wav.getnframes(), 2048)
        with self.assertRaises(HTTPError) as error:
            self.request("/api/captures/missing")
        self.addCleanup(error.exception.close)
        self.assertEqual(error.exception.code, 404)
        with self.assertRaises(HTTPError) as error:
            self.request("/api/captures", [])
        self.addCleanup(error.exception.close)
        self.assertEqual(error.exception.code, 400)

    def test_stream_delivers_pcm_and_closes_after_failure(self):
        self.publish()
        with self.request("/api/audio/stream") as response:
            self.publish()
            block = json.loads(response.readline())
            self.assertEqual(base64.b64decode(block["pcm_base64"]), b"\x01\x00" * 1024)
            self.service.fail("CAPTURE_INTERRUPTED")
            self.assertEqual(response.readline(), b"")
        self.assertFalse(self.service.subscribers)

    def test_stale_calibration_rejected(self):
        with patch.object(server.control, "latest", {"DOA_VALUE": [0, 1],
                "AEC_AZIMUTH_VALUES": [0, 0, 0, 1], "received_monotonic": time.monotonic() - 2}):
            with self.assertRaises(HTTPError) as error:
                self.request("/api/orientation", {"action": "calibrate_front"})
        self.addCleanup(error.exception.close)
        self.assertEqual(error.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
