"""Speech-gated robot-relative azimuth from the XVF3800 selected beam angle."""
from __future__ import annotations

import json
import os
import tempfile
import math
import threading
import time

from selection import CircularFilter


class SpeakerTracker:
    """Smooth the selected beam only during detected speech; no audio is changed."""

    SPEECH_END_HOLD_SECONDS = 0.3
    TELEMETRY_TIMEOUT_SECONDS = 0.8

    def __init__(self, sample_rate=16000, robot_forward_offset_deg=0.0, config_path=None):
        self.sample_rate = sample_rate
        self.config_path = config_path
        saved = {}
        if config_path and os.path.exists(config_path):
            with open(config_path, encoding="utf-8") as stream:
                saved = json.load(stream)
        if robot_forward_offset_deg is None:
            robot_forward_offset_deg = os.environ.get("XVF3800_ROBOT_FORWARD_OFFSET_DEG", saved.get("offset_deg", 0))
        self.offset = float(robot_forward_offset_deg) % 360.0
        if not math.isfinite(self.offset):
            raise ValueError("orientation offset must be finite")
        self.frame_id = os.environ.get("XVF3800_DIRECTION_FRAME", "microphone_robot_forward")
        self.telemetry_mono = None
        self.measurement_mono = None
        self.measurement_stamp = None
        self.lock = threading.RLock()
        self.filter = CircularFilter(alpha=0.35, max_speed_deg_s=720.0)
        self.last_valid_at = None
        self.speech_false_since = None
        self.speech_active = False
        self.telemetry_available = False
        self.device_doa = None
        self.speech_energy = None
        self.direction_status = "unavailable"
        self.state = "idle"
        self.reason = "Waiting for XVF3800 speech direction"
        self.updated = time.time()

    def interaction(self, event):
        """Keep existing robot lifecycle endpoint; end clears the displayed angle."""
        event = str(event).lower()
        with self.lock:
            if event in ("start", "interaction_start"):
                self._reset("acquiring", "Interaction started; waiting for speech direction")
            elif event in ("tts_start", "robot_speaking"):
                self.reason = "Waiting for live speech direction"
            elif event in ("tts_end", "robot_finished"):
                self.reason = "Waiting for live speech direction"
            elif event in ("end", "release", "interaction_end"):
                self._reset("released", "Interaction released")
            else:
                raise ValueError("event must be start, tts_start, tts_end, or end")
            self.updated = time.time()
            return self.snapshot()

    def _reset(self, state, reason):
        self.filter.value = None
        self.filter.updated = None
        self.last_valid_at = None
        self.speech_false_since = None
        self.speech_active = False
        self.telemetry_available = False
        self.device_doa = None
        self.direction_status = "unavailable"
        self.telemetry_mono = None
        self.measurement_mono = None
        self.measurement_stamp = None
        self.state, self.reason = state, reason

    def set_forward_offset(self, degrees):
        """Set host-only board-to-robot yaw offset; no device settings are written."""
        degrees = float(degrees)
        if not math.isfinite(degrees):
            raise ValueError("orientation offset must be finite")
        with self.lock:
            if self.config_path:
                directory = os.path.dirname(os.path.abspath(self.config_path))
                os.makedirs(directory, exist_ok=True)
                fd, temporary = tempfile.mkstemp(dir=directory, suffix=".tmp")
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as stream:
                        json.dump({"offset_deg": degrees % 360.0}, stream)
                    os.replace(temporary, self.config_path)
                finally:
                    if os.path.exists(temporary):
                        os.unlink(temporary)
            self.offset = degrees % 360.0
            self.updated = time.time()
            return self.snapshot()

    def calibrate_front(self, device_doa_deg):
        """Map the current selected-beam angle to robot azimuth 0."""
        try:
            angle = float(device_doa_deg)
        except (TypeError, ValueError):
            raise ValueError("A valid current device DOA is required")
        if not math.isfinite(angle):
            raise ValueError("A valid current device DOA is required")
        return self.set_forward_offset(-angle)

    def process(self, samples, sample_rate, control, now=None):
        """Consume one read-only telemetry snapshot and update live direction.

        The sample arguments remain for compatibility with AudioCapture; the
        direction source is AEC_AZIMUTH_VALUES[3] (auto-selected beam), gated
        by DOA_VALUE's speech flag. No beam telemetry updates the output during
        non-speech, and the captured audio is not modified.
        """
        del samples
        wall_now = time.time() if now is None else now
        now = time.monotonic() if now is None else now
        with self.lock:
            self.sample_rate = sample_rate
            telemetry_time = control.get("timestamp")
            telemetry_fresh = True
            if telemetry_time is None:
                telemetry_fresh = False
            else:
                try:
                    age = wall_now - float(telemetry_time)
                    telemetry_fresh = 0.0 <= age <= self.TELEMETRY_TIMEOUT_SECONDS
                except (TypeError, ValueError):
                    telemetry_fresh = False
            received = control.get("received_monotonic")
            if received is not None:
                age = now - received
                telemetry_fresh = math.isfinite(age) and 0 <= age <= self.TELEMETRY_TIMEOUT_SECONDS
            self.telemetry_mono = now - age if telemetry_fresh else None
            doa = control.get("DOA_VALUE") or []
            speech = telemetry_fresh and len(doa) >= 2 and bool(doa[1])
            azimuths = control.get("AEC_AZIMUTH_VALUES") or []
            energies = control.get("AEC_SPENERGY_VALUES") or []
            try:
                self.speech_energy = float(energies[3]) if telemetry_fresh and len(energies) >= 4 else None
            except (TypeError, ValueError):
                self.speech_energy = None
            valid_angle = False
            angle = None
            if speech and len(azimuths) >= 4:
                try:
                    radians = float(azimuths[3])
                    valid_angle = math.isfinite(radians)
                    if valid_angle:
                        angle = math.degrees(radians) % 360.0
                except (TypeError, ValueError):
                    valid_angle = False

            self.telemetry_available = telemetry_fresh
            self.speech_active = bool(speech)
            if speech:
                self.speech_false_since = None
            else:
                if self.speech_false_since is None:
                    self.speech_false_since = now

            if speech and valid_angle:
                # After the display has expired, begin the resumed speech at
                # its current beam angle instead of easing in from stale data.
                if self.last_valid_at is None or now - self.last_valid_at > self.SPEECH_END_HOLD_SECONDS:
                    self.filter.value = None
                    self.filter.updated = None
                self.device_doa = angle
                self.filter.update(angle, now)
                self.measurement_mono = self.telemetry_mono
                self.measurement_stamp = telemetry_time
                self.last_valid_at = now
                self.telemetry_available = True
                self.direction_status = "available"
                self.state = "tracking"
                self.reason = "XVF3800 selected beam angle during speech"
            elif speech:
                self.last_valid_at = None
                self.filter.value = None
                self.direction_status = "unavailable"
                self.state = "unavailable"
                self.reason = "Selected beam angle unavailable during speech"
            elif not telemetry_fresh:
                self.direction_status = "unavailable"
                self.reason = "XVF3800 telemetry unavailable"
            elif self.last_valid_at is None:
                self.direction_status = "unavailable"
                if self.state not in ("acquiring", "released"):
                    self.state = "idle"
                self.reason = "Waiting for speech direction"
            elif self.speech_false_since is not None and now - self.speech_false_since > self.SPEECH_END_HOLD_SECONDS:
                self.direction_status = "unavailable"
                self.state = "unavailable"
                self.reason = "Speech ended; hold expired"
            else:
                self.direction_status = "held"
                self.reason = "Brief speech pause; holding last angle"
            self.updated = wall_now
            return self.snapshot(now)

    def snapshot(self, now=None):
        now = time.monotonic() if now is None else now
        with self.lock:
            fresh = (self.telemetry_mono is not None and
                     0 <= now - self.telemetry_mono <= self.TELEMETRY_TIMEOUT_SECONDS)
            in_pause_hold = (fresh and self.telemetry_available and not self.speech_active and
                             self.speech_false_since is not None and
                             0.0 <= now - self.speech_false_since <= self.SPEECH_END_HOLD_SECONDS and
                             self.filter.value is not None)
            live = fresh and self.telemetry_available and self.speech_active and self.filter.value is not None
            available = live or in_pause_hold
            angle = ((self.filter.value + self.offset) % 360.0) if available else None
            if not available and (self.last_valid_at is not None or self.state == "tracking"):
                state = "unavailable"
                status = "unavailable"
                reason = "Speech ended; hold expired" if fresh else "XVF3800 telemetry unavailable"
            else:
                state = self.state
                status = "available" if live else "held" if in_pause_hold else "unavailable"
                reason = self.reason
            return {
                "valid": available,
                "azimuth_rad": math.radians(angle) if angle is not None else None,
                "frame_id": self.frame_id,
                "positive_direction": "increasing XVF3800 azimuth; verify mounting before motion use",
                "speech_detected": bool(fresh and self.speech_active),
                # Vendor speech energy of the auto-selected beam; ambient noise
                # can raise the speech flag with near-zero energy.
                "speech_energy": self.speech_energy if fresh else None,
                "measurement_stamp": self.measurement_stamp,
                "age_ms": max(0, (now - self.measurement_mono) * 1000) if self.measurement_mono is not None else None,
                "state": state,
                "target_azimuth": angle,
                "target_azimuth_robot": angle,
                "target_azimuth_device": self.device_doa if available else None,
                "direction_status": status,
                "tracking_status": reason,
                "updated": self.updated,
                "robot_forward_offset_deg": self.offset,
                "identity_model": None,
            }
