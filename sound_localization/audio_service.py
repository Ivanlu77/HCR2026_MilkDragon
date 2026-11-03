"""Bounded fan-out and in-memory interaction captures; no device ownership."""
from collections import deque
import base64
import io
import math
import queue
import threading
import time
import uuid
import wave


FORMAT = {"sample_rate": 16000, "channels": 1, "encoding": "PCM_S16_LE"}


class AudioService:
    MAX_CAPTURES = 16

    def __init__(self):
        self.lock = threading.RLock()
        self.subscribers = set()
        self.history = deque(maxlen=8)  # 512 ms at 1024 samples per block
        self.captures = {}
        self.sequence = 0
        self.last_block_mono = None

    def ready(self):
        with self.lock:
            return self.last_block_mono is not None and time.monotonic() - self.last_block_mono < 1.0

    def subscribe(self):
        with self.lock:
            if len(self.subscribers) >= 16:
                raise RuntimeError("STREAM_CLIENT_LIMIT")
            subscriber = queue.Queue(maxsize=16)
            self.subscribers.add(subscriber)
            return subscriber

    def unsubscribe(self, subscriber):
        with self.lock:
            self.subscribers.discard(subscriber)

    def publish(self, pcm, stamp, speech):
        """Never wait for consumers. stamp estimates the first input sample's UTC time."""
        now = time.monotonic()
        with self.lock:
            if self.last_block_mono is not None and now - self.last_block_mono >= 1.0:
                self.fail("CAPTURE_INTERRUPTED")
            self.last_block_mono = now
            block = {**FORMAT, "sequence": self.sequence, "capture_stamp": stamp,
                     "frames": len(pcm) // 2, "speech_detected": speech,
                     "pcm_base64": base64.b64encode(pcm).decode("ascii")}
            self.sequence += 1
            self.history.append((stamp, pcm))
            for subscriber in self.subscribers:
                try:
                    subscriber.put_nowait(block)
                except queue.Full:
                    try:
                        subscriber.get_nowait()
                    except queue.Empty:
                        pass  # The consumer may have drained it concurrently.
                    subscriber.put_nowait(block)
            for job in self.captures.values():
                if job["state"] != "recording":
                    continue
                remaining = int(job["max_duration_s"] * 16000) - len(job["pcm"]) // 2
                chunk = pcm[:remaining * 2]
                job["pcm"].extend(chunk)
                job["end_stamp"] = stamp + len(chunk) / 32000
                if speech:
                    job["heard_speech"] = True
                if len(job["pcm"]) // 2 >= int(job["max_duration_s"] * 16000):
                    self._finish(job, "complete", "MAX_DURATION", None)
                elif not job["heard_speech"] and now - job["started_mono"] >= job["no_speech_timeout_s"]:
                    self._finish(job, "failed", "NO_SPEECH", "NO_SPEECH")

    def start_capture(self, data):
        maximum = float(data.get("max_duration_s", 30))
        timeout = float(data.get("no_speech_timeout_s", 10))
        preroll = float(data.get("pre_roll_s", 0.256))
        if not all(math.isfinite(v) for v in (maximum, timeout, preroll)) or not (1 <= maximum <= 60 and 0 < timeout <= 60 and 0 <= preroll <= 0.5):
            raise ValueError("Require max_duration_s=1..60, no_speech_timeout_s>0..60, pre_roll_s=0..0.5")
        for field in ("task_id", "command_id"):
            if data.get(field) is not None and (not isinstance(data[field], str) or len(data[field]) > 128):
                raise ValueError(field + " must be a string of at most 128 characters or null")
        with self.lock:
            if not self.ready():
                raise RuntimeError("AUDIO_UNAVAILABLE")
            if any(j["state"] == "recording" for j in self.captures.values()):
                raise RuntimeError("CAPTURE_BUSY")
            if len(self.captures) >= self.MAX_CAPTURES:
                del self.captures[next(iter(self.captures))]
            pcm = b"".join(chunk for _, chunk in self.history)
            count = min(len(pcm) // 2, int(preroll * 16000))
            pcm = pcm[-count * 2:] if count else b""
            end = self.history[-1][0] + len(self.history[-1][1]) / 32000
            identifier = uuid.uuid4().hex
            self.captures[identifier] = {**FORMAT, "capture_id": identifier,
                "task_id": data.get("task_id"), "command_id": data.get("command_id"),
                "state": "recording", "error": None, "stop_reason": None,
                "start_stamp": end - count / 16000, "end_stamp": end,
                "max_duration_s": maximum, "no_speech_timeout_s": timeout,
                "pre_roll_s": count / 16000, "pcm": bytearray(pcm),
                "started_mono": time.monotonic(), "heard_speech": False}
            return self.snapshot(identifier)

    @staticmethod
    def _finish(job, state, reason, error):
        job.update(state=state, stop_reason=reason, error=error)

    def fail(self, error):
        with self.lock:
            self.last_block_mono = None
            self.history.clear()
            for job in self.captures.values():
                if job["state"] == "recording":
                    self._finish(job, "failed", "CAPTURE_INTERRUPTED", error)

    def snapshot(self, identifier, stop=False):
        with self.lock:
            job = self.captures[identifier]
            if job["state"] == "recording" and not self.ready():
                self._finish(job, "failed", "CAPTURE_INTERRUPTED", "AUDIO_UNAVAILABLE")
            if stop and job["state"] == "recording":
                self._finish(job, "complete", "CLIENT_STOP", None)
            result = {k: v for k, v in job.items() if k not in ("pcm", "started_mono", "heard_speech")}
            result["frames"] = len(job["pcm"]) // 2
            result["duration_s"] = result["frames"] / 16000
            return result

    def wav(self, identifier):
        with self.lock:
            if self.snapshot(identifier)["state"] != "complete":
                raise RuntimeError("CAPTURE_NOT_COMPLETE")
            pcm = bytes(self.captures[identifier]["pcm"])
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(16000)
            output.writeframes(pcm)
        return buffer.getvalue()
