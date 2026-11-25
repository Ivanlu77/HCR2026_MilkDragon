"""Audio and sound direction from sound_localization/server.py, which owns the microphone.

The server sends 1024-sample blocks and reports the direction only while speech is active (it goes invalid
300 ms after speech ends). So the audio is re-cut to the wake model's block size, and recent directions are
kept here so the direction of the wake word can still be read when the wake word fires.
"""
import base64
import json
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import numpy as np

WAKE_WINDOW = 1.5     # seconds before the wake trigger that belong to the wake word
AFTER_WAKE = 0.3      # seconds after it that still do (the trigger fires before the word quite ends)
MIN_SAMPLES = 3       # fewer direction readings than this lowers the confidence
POLL_INTERVAL = 0.1   # the server refreshes its direction about every 0.15 s
RETRY_DELAY = 1.0
RESUME_GRACE = 5.0    # s after a pause in which a lost stream is expected (the server starts its capture again)


class Rechunker:
    """Re-cut PCM16 bytes into int16 arrays of a fixed length."""

    def __init__(self, size):
        self.size_bytes = size * 2
        self.buffer = bytearray()

    def push(self, pcm):
        self.buffer.extend(pcm)
        while len(self.buffer) >= self.size_bytes:
            yield np.frombuffer(bytes(self.buffer[:self.size_bytes]), dtype="<i2").astype(np.int16)
            del self.buffer[:self.size_bytes]

    def reset(self):
        self.buffer.clear()


@dataclass
class Direction:
    yaw_rad: float      # in (-pi, pi]; 0 is robot front
    confidence: float   # 0..1: how much the readings agree. A heuristic, not a probability.
    samples: int


class DirectionHistory:
    """Recent valid directions. Ignores readings while not listening (robot talking or turning)."""

    def __init__(self, window=WAKE_WINDOW, sign=1):
        self.window = window
        self.sign = sign   # -1 if the mounted array's angle runs the opposite way to anticlockwise
        self.frame_id = "microphone_robot_forward"
        self.samples = deque(maxlen=64)
        self.last_stamp = None
        self.listening = True
        self.lock = threading.Lock()

    def add(self, tracking, now):
        """Store one /api/tracking response received at monotonic time now."""
        with self.lock:
            self.frame_id = tracking.get("frame_id") or self.frame_id
            azimuth, stamp = tracking.get("azimuth_rad"), tracking.get("measurement_stamp")
            if not self.listening or not tracking.get("valid") or azimuth is None or stamp == self.last_stamp:
                return
            self.last_stamp = stamp
            self.samples.append((now - (tracking.get("age_ms") or 0) / 1000, self.sign * azimuth))

    def set_listening(self, listening):
        with self.lock:
            if listening and not self.listening:
                self.samples.clear()
            self.listening = listening

    def estimate(self, now, window=None):
        """Circular mean of the readings in the last window seconds (default: the wake window), or None."""
        window = self.window if window is None else window
        with self.lock:
            # Up to window before now; a little after it too (the end of the word), not later sounds.
            angles = [angle for t, angle in self.samples if -AFTER_WAKE <= now - t <= window]
        if not angles:
            return None
        s = sum(math.sin(a) for a in angles) / len(angles)
        c = sum(math.cos(a) for a in angles) / len(angles)
        return Direction(math.atan2(s, c), math.hypot(s, c) * min(1.0, len(angles) / MIN_SAMPLES), len(angles))


def check_health(url):
    """Return the server's /api/health status, or raise RuntimeError if there is no audio."""
    try:
        with urlopen(f"{url}/api/health", timeout=3) as response:
            return json.load(response)["status"]
    except HTTPError as e:
        raise RuntimeError(f"no audio from the mic server at {url}: {e.read().decode(errors='replace')}") from e
    except (URLError, OSError) as e:
        raise RuntimeError(f"can't reach the mic server at {url} (is sound_localization/server.py running?)") from e


class XvfClient:
    """Puts int16 audio blocks into a queue and direction readings into a DirectionHistory."""

    def __init__(self, url, blocks, block_size, directions):
        self.url = url.rstrip("/")
        self.blocks = blocks
        self.rechunker = Rechunker(block_size)
        self.directions = directions
        self.dropped = 0  # audio blocks the server sent that never arrived (a sequence gap)
        self.paused = False  # set_paused: no reading, no polling
        self.resumed_at = 0.0
        self.stopping = threading.Event()
        self.threads = [threading.Thread(target=self._read_audio, daemon=True),
                        threading.Thread(target=self._poll_direction, daemon=True)]

    def __enter__(self):
        for thread in self.threads:
            thread.start()
        return self

    def __exit__(self, *exc):
        self.stopping.set()

    def set_paused(self, paused):
        """Stop (True) or restart (False) reading audio and directions. The server is paused alongside."""
        if self.paused and not paused:
            self.resumed_at = time.monotonic()
        self.paused = bool(paused)

    def _read_audio(self):
        while not self.stopping.is_set():
            if self.paused:
                self.stopping.wait(0.1)
                continue
            previous = None
            self.rechunker.reset()
            try:
                with urlopen(f"{self.url}/api/audio/stream", timeout=10) as response:
                    for line in response:
                        if self.stopping.is_set():
                            return
                        if self.paused:
                            break
                        block = json.loads(line)
                        if previous is not None and block["sequence"] != previous + 1:
                            self.dropped += max(block["sequence"] - previous - 1, 1)
                            self.rechunker.reset()  # don't join audio across dropped blocks
                        previous = block["sequence"]
                        for chunk in self.rechunker.push(base64.b64decode(block["pcm_base64"])):
                            self.blocks.put(chunk)
            except (URLError, OSError, ValueError) as e:
                # A pause ends the stream, and the server takes a moment to capture again after it.
                if not self.paused and time.monotonic() - self.resumed_at > RESUME_GRACE:
                    print(f"\nAudio stream lost ({e}), reconnecting...")
            self.stopping.wait(RETRY_DELAY)

    def _poll_direction(self):
        failing = False
        while not self.stopping.is_set():
            if self.paused:
                self.stopping.wait(0.1)
                continue
            try:
                with urlopen(f"{self.url}/api/tracking", timeout=1) as response:
                    self.directions.add(json.load(response), time.monotonic())
                failing = False
            except (URLError, OSError, ValueError) as e:
                if not failing:
                    print(f"\nDirection unavailable ({e})")
                failing = True
            self.stopping.wait(POLL_INTERVAL)
