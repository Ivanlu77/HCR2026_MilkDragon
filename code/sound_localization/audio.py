"""ALSA capture, recording, and speaker playback for the XVF3800."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import math
import os
import queue
import re
import struct
import subprocess
import threading
import time
import tempfile
import wave
import uuid

from audio_service import AudioService
from denoise import StreamingSpectralDenoiser
from playback import resolve_speaker_target, start_file_player, start_live_player
from selection import confidence_from_energy, target_matches
from speaker_tracking import SpeakerTracker


@dataclass
class AudioDevice:
    card: int
    device: int
    name: str
    sample_rate: int
    channels: int
    sample_format: str

    @property
    def alsa_name(self):
        return f"hw:{self.card},{self.device}"


def detect_device() -> AudioDevice:
    result = subprocess.run(["arecord", "-l"], text=True, capture_output=True, check=False)
    if result.returncode not in (0, 1):
        raise RuntimeError(result.stderr.strip() or "arecord device scan failed")
    lines = result.stdout.splitlines()
    for index, line in enumerate(lines):
        if "reSpeaker XVF3800 4-Mic Array" not in line:
            continue
        match = re.search(r"card\s+(\d+):.*?,\s*device\s+(\d+):", line)
        if not match:
            continue
        card, device = map(int, match.groups())
        stream_path = f"/proc/asound/card{card}/stream0"
        try:
            stream = open(stream_path, encoding="utf-8").read()
        except OSError:
            stream = ""
        capture_section = stream.split("Capture:", 1)[-1]
        channel_match = re.search(r"Channels:\s*(\d+)", capture_section)
        rate_match = re.search(r"Rates:\s*([^\n]+)", capture_section)
        format_match = re.search(r"Format:\s*([^\n]+)", capture_section)
        if not channel_match or not rate_match or not format_match:
            raise RuntimeError("Found the XVF3800, but could not read its ALSA capture format")
        rates = [int(value) for value in re.findall(r"\d+", rate_match.group(1))]
        if len(rates) != 1:
            raise RuntimeError(f"XVF3800 capture rate is ambiguous: {rate_match.group(1).strip()}")
        return AudioDevice(card, device, "reSpeaker XVF3800 4-Mic Array",
                           rates[0], int(channel_match.group(1)), format_match.group(1).strip())
    raise RuntimeError("No reSpeaker XVF3800 ALSA capture device found")


class AudioCapture:
    def __init__(self, control_state, settings, on_change=None):
        self.control_state = control_state
        self.settings = settings
        self.on_change = on_change
        self.service = AudioService()
        self.lock = threading.RLock()
        self.device = None
        self.error = ""
        self.running = False
        # True: capture off (no arecord, no processing) until set back to
        # False. The voice node sets it while the robot drives.
        self.paused = False
        self.play_mode = None
        self.playback_error = ""
        self.proc = None
        self.player = None
        self.player_mode = None
        self.file_player = None
        self.file_name = ""
        self.file_playing = False
        self.playback_target, self.playback_target_name = resolve_speaker_target()
        self.buffers = [deque(maxlen=4096), deque(maxlen=4096)]
        self.spectrograms = [deque(maxlen=48), deque(maxlen=48)]
        self.denoiser = StreamingSpectralDenoiser()
        self.speaker_tracker = SpeakerTracker(
            robot_forward_offset_deg=None, config_path=os.environ.get("XVF3800_ORIENTATION_FILE", os.path.join(os.path.dirname(__file__), "orientation.json")))
        self.input_delay = deque([0] * self.denoiser.hop)
        self.record_pair_status = {"state": "idle"}
        self.ab_temp_path = None
        self.channel_rms = [0.0, 0.0]
        self.channel_peak = [0.0, 0.0]
        self.channel_clipped = [0.0, 0.0]
        self.selected_channel = 0
        self.last_update = 0.0
        self.thread = None
        self.recordings_dir = os.path.join(os.path.dirname(__file__), "recordings")
        self.record_lock = threading.RLock()
        self.record_job = None
        self.record_status = {"state": "idle", "progress": 0.0, "filename": "", "channel": None}
        self._load_latest_recording()

    def _load_latest_recording(self):
        try:
            original_files = [name for name in os.listdir(self.recordings_dir)
                              if "_channel0_original.wav" in name]
            if original_files:
                original = max(original_files, key=lambda name: os.path.getmtime(os.path.join(self.recordings_dir, name)))
                denoised = original.replace("_original.wav", "_denoised.wav")
                if os.path.isfile(os.path.join(self.recordings_dir, denoised)):
                    with wave.open(os.path.join(self.recordings_dir, original), "rb") as saved:
                        self.record_pair_status = {"state": "complete", "progress": 1.0,
                                                   "original": original, "denoised": denoised,
                                                   "sample_rate": saved.getframerate(), "frames": saved.getnframes()}
            paths = [os.path.join(self.recordings_dir, name)
                     for name in os.listdir(self.recordings_dir)
                     if name.lower().endswith(".wav") and "_fixed_pair_" not in name
                     and "_channel0_" not in name]
            if not paths:
                return
            path = max(paths, key=os.path.getmtime)
            with wave.open(path, "rb") as saved:
                frames = saved.getnframes()
                rate = saved.getframerate()
            match = re.search(r"_ch([12])_", os.path.basename(path))
            channel = int(match.group(1)) if match else None
            self.record_status = {"state": "complete", "progress": 1.0,
                                  "filename": os.path.basename(path), "channel": channel,
                                  "sample_rate": rate, "frames": frames}
        except (OSError, wave.Error):
            self.record_status = {"state": "idle", "progress": 0.0, "filename": "", "channel": None}

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._run, name="alsa-capture", daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        self.service.fail("SERVICE_STOPPED")
        self._stop_capture()
        self._stop_player()
        self.stop_file_playback()
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2)
        with self.record_lock:
            job = self.record_job
            if job and job["state"] == "recording":
                try:
                    for writer in job.get("writers", {}).values():
                        writer.close()
                    if job.get("writer"):
                        job["writer"].close()
                    for path in job.get("temps", {}).values():
                        os.unlink(path)
                    if job.get("temp_path"):
                        os.unlink(job["temp_path"])
                except Exception:
                    pass
                job["state"] = "error"
                if job.get("denoised_pair"):
                    self.record_pair_status = {"state": "error", "error": "Application stopped before the 10-second recording finished"}
                else:
                    self.record_status = {"state": "error", "progress": 0.0,
                                          "filename": job["filename"], "channel": job["channel"] + 1,
                                          "error": "Application stopped before the 10-second recording finished"}

    @staticmethod
    def _read_exact(stream, count):
        data = bytearray()
        while len(data) < count:
            part = stream.read(count - len(data))
            if not part:
                return bytes(data)
            data.extend(part)
        return bytes(data)

    def _start_capture(self):
        device = detect_device()
        if device.channels != 2 or device.sample_format != "S16_LE" or device.sample_rate != 16000:
            raise RuntimeError(f"Expected stereo 16000 Hz S16_LE capture; found {device.channels} channel(s), {device.sample_rate} Hz, {device.sample_format}")
        self.device = device
        self.denoiser = StreamingSpectralDenoiser()
        self.input_delay = deque([0] * self.denoiser.hop)
        self.buffers = [deque(maxlen=4096), deque(maxlen=4096)]
        self.spectrograms = [deque(maxlen=48), deque(maxlen=48)]
        self.proc = subprocess.Popen([
            "arecord", "-q", "-D", device.alsa_name, "-t", "raw",
            "-f", device.sample_format, "-r", str(device.sample_rate),
            "-c", str(device.channels),
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
        with self.lock:
            self.error = ""

    def _stop_capture(self):
        proc, self.proc = self.proc, None
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=1)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def _start_player(self, mode):
        if self.player is not None:
            return_code = self.player.poll()
            if self.player_mode == mode and return_code is None:
                return
            if return_code is not None and return_code != 0:
                try:
                    self.playback_error = self.player.stderr.read().decode("utf-8", errors="replace").strip()
                except Exception:
                    self.playback_error = f"Live audio player exited with status {return_code}"
            self._stop_player()
        device = self.device
        if device is None:
            return
        try:
            self.player = start_live_player(device.sample_rate, self.playback_target)
            self.player_mode = mode
            self.playback_error = ""
        except Exception as exc:
            self.playback_error = str(exc)

    def _stop_player(self):
        player, self.player = self.player, None
        self.player_mode = None
        if player is not None:
            try:
                player.stdin.close()
                player.wait(timeout=2)
            except Exception:
                try:
                    player.terminate()
                except Exception:
                    pass

    def set_live_playback(self, mode):
        if mode not in (None, "enhanced", "original"):
            raise ValueError("Unknown live playback mode")
        self.stop_file_playback()
        self.play_mode = mode
        self.playback_error = ""

    def start_recording(self):
        if self.device is None:
            raise RuntimeError("XVF3800 audio capture is not ready")
        with self.record_lock:
            if self.record_job and self.record_job["state"] == "recording":
                raise RuntimeError("A recording is already in progress")
            channel = self.selected_channel
            os.makedirs(self.recordings_dir, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{int((time.time() % 1) * 1000):03d}"
            token = uuid.uuid4().hex[:6]
            filename = f"xvf3800_{stamp}_ch{channel + 1}_{token}.wav"
            final_path = os.path.join(self.recordings_dir, filename)
            temp_path = final_path + ".part"
            writer = wave.open(temp_path, "wb")
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(self.device.sample_rate)
            self.record_job = {
                "state": "recording", "writer": writer, "final_path": final_path,
                "temp_path": temp_path, "filename": filename, "channel": channel,
                "frames": 0, "total_frames": self.device.sample_rate * 10,
            }
            self.record_status = {"state": "recording", "progress": 0.0,
                                  "filename": filename, "channel": channel + 1}
        return dict(self.record_status)

    def start_denoise_recording(self):
        if self.device is None:
            raise RuntimeError("XVF3800 audio capture is not ready")
        with self.record_lock:
            if self.record_job and self.record_job["state"] == "recording":
                raise RuntimeError("A recording is already in progress")
            os.makedirs(self.recordings_dir, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{int((time.time() % 1) * 1000):03d}"
            stem = f"xvf3800_{stamp}_channel0_"
            names = {"original": stem + "original.wav", "denoised": stem + "denoised.wav"}
            writers = {}
            for key in ("original", "denoised"):
                writer = wave.open(os.path.join(self.recordings_dir, names[key]) + ".part", "wb")
                writer.setnchannels(1)
                writer.setsampwidth(2)
                writer.setframerate(self.device.sample_rate)
                writers[key] = writer
            self.record_job = {"state": "recording", "denoised_pair": True, "writers": writers, "names": names,
                               "paths": {k: os.path.join(self.recordings_dir, v) for k, v in names.items()},
                               "temps": {k: os.path.join(self.recordings_dir, v) + ".part" for k, v in names.items()},
                               "frames": 0, "total_frames": self.device.sample_rate * 10}
            self.record_pair_status = {"state": "recording", "progress": 0.0, **names}
            return dict(self.record_pair_status)

    def _write_recording_block(self, channel_samples):
        with self.record_lock:
            job = self.record_job
            if not job or job["state"] != "recording":
                return
            if job.get("denoised_pair"):
                original, enhanced = channel_samples
                count = min(len(original), job["total_frames"] - job["frames"])
                try:
                    job["writers"]["original"].writeframesraw(struct.pack("<" + "h" * count, *original[:count]))
                    job["writers"]["denoised"].writeframesraw(struct.pack("<" + "h" * count, *enhanced[:count]))
                    job["frames"] += count
                    progress = job["frames"] / job["total_frames"]
                    self.record_pair_status = {"state": "recording", "progress": progress, **job["names"]}
                    if job["frames"] >= job["total_frames"]:
                        for writer in job["writers"].values():
                            writer.close()
                        for key in job["paths"]:
                            os.replace(job["temps"][key], job["paths"][key])
                        job["state"] = "complete"
                        self.record_pair_status = {"state": "complete", "progress": 1.0, "sample_rate": self.device.sample_rate,
                                                   "frames": job["frames"], **job["names"]}
                except Exception as exc:
                    for writer in job["writers"].values():
                        try: writer.close()
                        except Exception: pass
                    for path in job["temps"].values():
                        try: os.unlink(path)
                        except OSError: pass
                    job["state"] = "error"
                    self.record_pair_status = {"state": "error", "error": str(exc), **job["names"]}
                return
            channel_samples = channel_samples[job["channel"]]
            count = min(len(channel_samples), job["total_frames"] - job["frames"])
            payload = struct.pack("<" + "h" * count, *channel_samples[:count])
            try:
                job["writer"].writeframesraw(payload)
                job["frames"] += count
                progress = job["frames"] / job["total_frames"]
                self.record_status = {"state": "recording", "progress": progress,
                                      "filename": job["filename"], "channel": job["channel"] + 1}
                if job["frames"] >= job["total_frames"]:
                    job["writer"].close()
                    os.replace(job["temp_path"], job["final_path"])
                    job["state"] = "complete"
                    self.record_status = {"state": "complete", "progress": 1.0,
                                          "filename": job["filename"], "channel": job["channel"] + 1,
                                          "sample_rate": self.device.sample_rate,
                                          "frames": job["frames"]}
            except Exception as exc:
                try:
                    job["writer"].close()
                except Exception:
                    pass
                job["state"] = "error"
                self.record_status = {"state": "error", "progress": progress if 'progress' in locals() else 0,
                                      "filename": job["filename"], "channel": job["channel"] + 1,
                                      "error": str(exc)}

    def _fail_recording(self, reason):
        with self.record_lock:
            job = self.record_job
            if not job or job["state"] != "recording":
                return
            try:
                for writer in job.get("writers", {}).values():
                    writer.close()
                if job.get("writer"):
                    job["writer"].close()
                for path in job.get("temps", {}).values():
                    os.unlink(path)
                if job.get("temp_path"):
                    os.unlink(job["temp_path"])
            except Exception:
                pass
            job["state"] = "error"
            if job.get("denoised_pair"):
                self.record_pair_status = {"state": "error", "error": reason}
            else:
                self.record_status = {"state": "error", "progress": job["frames"] / job["total_frames"],
                                      "filename": job["filename"], "channel": job["channel"] + 1,
                                      "error": reason}

    def recording_snapshot(self):
        with self.record_lock:
            return {**self.record_status, "denoised_pair": dict(self.record_pair_status)}

    def play_saved_recording(self, filename=None):
        self.set_live_playback(None)
        with self.record_lock:
            if filename is None:
                filename = self.record_status.get("filename")
            if not filename:
                raise RuntimeError("Record a WAV file first")
            filename = os.path.basename(filename)
            if not filename.lower().endswith(".wav"):
                raise ValueError("Only recorded WAV files can be played")
            path = os.path.join(self.recordings_dir, filename)
            if not os.path.isfile(path):
                raise FileNotFoundError(filename)
        self.stop_file_playback()
        self.file_player = start_file_player(path, self.playback_target)
        self.file_name = filename
        self.file_playing = True
        self.playback_error = ""

    def play_denoise_comparison(self, side):
        if side not in ("original", "denoised"):
            raise ValueError("Choose original or denoised audio")
        with self.record_lock:
            pair = dict(self.record_pair_status)
        if pair.get("state") != "complete":
            raise RuntimeError("Record a complete Channel 0 comparison first")
        tracks = {}
        for key in ("original", "denoised"):
            path = os.path.join(self.recordings_dir, os.path.basename(pair[key]))
            with wave.open(path, "rb") as source:
                if source.getnchannels() != 1 or source.getsampwidth() != 2:
                    raise RuntimeError(f"{key} recording is not mono 16-bit PCM")
                frames = source.getnframes()
                rate = source.getframerate()
                payload = source.readframes(frames)
            tracks[key] = (path, rate, struct.unpack("<" + "h" * frames, payload))
        if tracks["original"][1] != tracks["denoised"][1] or len(tracks["original"][2]) != len(tracks["denoised"][2]):
            raise RuntimeError("The comparison WAV files do not share a synchronized timeline")
        rms, peak = {}, {}
        for key, (_, _, samples) in tracks.items():
            rms[key] = math.sqrt(sum(sample * sample for sample in samples) / max(1, len(samples))) / 32768.0
            peak[key] = max((abs(sample) for sample in samples), default=0) / 32768.0
        if max(rms.values()) < 1e-6:
            raise RuntimeError("Both comparison recordings are silent")
        # Apply the same target RMS to either A/B file, with at most 12 dB
        # boost and enough headroom to avoid clipping.
        safe_levels = [min(rms[key] * 4.0,
                           (0.95 * rms[key] / peak[key]) if peak[key] else rms[key])
                       for key in tracks]
        matched_rms = min(safe_levels)
        gains = {key: matched_rms / max(rms[key], 1e-9) for key in tracks}
        samples = tracks[side][2]
        scaled = [max(-32768, min(32767, int(round(sample * gains[side])))) for sample in samples]
        self.set_live_playback(None)
        self.stop_file_playback()
        fd, temp_path = tempfile.mkstemp(prefix="xvf3800_ab_", suffix=".wav")
        os.close(fd)
        with wave.open(temp_path, "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(tracks[side][1])
            output.writeframes(struct.pack("<" + "h" * len(scaled), *scaled))
        try:
            self.file_player = start_file_player(temp_path, self.playback_target)
        except Exception:
            os.unlink(temp_path)
            raise
        self.ab_temp_path = temp_path
        self.file_name = f"{side} · volume matched"
        self.file_playing = True
        self.playback_error = ""
        return {"rms_dbfs": 20 * math.log10(max(rms[side], 1e-9)),
                "gain_db": 20 * math.log10(max(gains[side], 1e-9)),
                "matched_rms_dbfs": 20 * math.log10(max(matched_rms, 1e-9))}

    def stop_file_playback(self):
        process, self.file_player = self.file_player, None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
        self.file_playing = False
        temp_path, self.ab_temp_path = self.ab_temp_path, None
        if temp_path:
            try:
                os.unlink(temp_path)
            except FileNotFoundError:
                pass

    def _speaker_state(self):
        with self.control_state.lock:
            state = dict(self.control_state.latest or {})
            smooth = self.control_state.smoothed_doa
        with self.settings.lock:
            settings = dict(self.settings.values)
        doa = math.degrees(state["AEC_AZIMUTH_VALUES"][3]) % 360 if state.get("AEC_AZIMUTH_VALUES") else None
        energy = state.get("AEC_SPENERGY_VALUES", [0, 0, 0, 0])[3]
        target = settings["target_deg"] if settings["target_mode"] == "manual" else None
        matches = target_matches(target, smooth, settings["tolerance_deg"])
        return state, settings, doa, energy, matches

    def _handle_block(self, raw):
        block_end = time.time()
        values = struct.unpack("<" + "h" * (len(raw) // 2), raw)
        source = values[0::2]  # Capture channel 0 is the sole signal input.
        state, settings, doa, energy, matches = self._speaker_state()
        tracking = self.speaker_tracker.process(source, self.device.sample_rate if self.device else 16000, state)
        enhanced, raw_columns, enhanced_columns = self.denoiser.process(
            source, bool(state.get("DOA_VALUE", [0, 0])[1]))
        self.service.publish(struct.pack("<" + "h" * len(enhanced), *enhanced),
                             block_end - (len(source) + self.denoiser.hop) / 16000,
                             bool(tracking["speech_detected"]))
        # The causal STFT has a fixed half-frame latency; delay the original
        # recording by the same amount so the two WAV files stay sample-aligned.
        aligned_source = []
        for sample in source:
            self.input_delay.append(sample)
            aligned_source.append(self.input_delay.popleft())
        channels = (source, enhanced)
        for index, chunk in enumerate(channels):
            q = self.buffers[index]
            q.extend(chunk)
            if q:
                self.channel_rms[index] = math.sqrt(sum(v * v for v in q) / len(q)) / 32768.0
                self.channel_peak[index] = max(abs(v) for v in q) / 32768.0
                self.channel_clipped[index] = sum(abs(v) >= 32760 for v in q) / len(q)
        self.selected_channel = 0
        self._write_recording_block((aligned_source, enhanced))
        for raw_spec, enhanced_spec in zip(raw_columns, enhanced_columns):
            self.spectrograms[0].append(raw_spec)
            self.spectrograms[1].append(enhanced_spec)
        if self.play_mode:
            self._start_player(self.play_mode)
            if self.player is not None and self.player.poll() is None:
                sample_values = source if self.play_mode == "original" else enhanced
                try:
                    self.player.stdin.write(struct.pack("<" + "h" * len(sample_values), *sample_values))
                except (BrokenPipeError, OSError) as exc:
                    self.playback_error = str(exc)
                    self._stop_player()
        elif self.player is not None:
            self._stop_player()
        snapshot = {
            "device": vars(self.device) if self.device else None,
            "capture_error": self.error,
            "channels": [{
                "name": "Channel 0 · original" if i == 0 else "Denoised mono output",
                "rms": self.channel_rms[i],
                "dbfs": 20 * math.log10(max(self.channel_rms[i], 1e-6)),
                "peak": self.channel_peak[i],
                "clipped": self.channel_clipped[i],
                "waveform": [v / 32768.0 for v in list(self.buffers[i])[-2048::4]],
                "spectrum": [v / 32768.0 for v in list(self.buffers[i])[-512:]],
                "spectrogram": list(self.spectrograms[i]),
            } for i in range(2)],
            "primary_channel": 0,
            "denoiser": {"name": "Causal spectral suppression", "frame_ms": 32,
                         "hop_ms": 16, "latency_ms": 16, "output_channels": 1},
            "selected_channel": self.selected_channel,
            "playing": bool(self.play_mode),
            "play_mode": self.play_mode,
            "playback_error": self.playback_error,
            "playback_target": self.playback_target_name,
            "file_playing": self.file_playing,
            "file_name": self.file_name,
            "recording": self.recording_snapshot(),
            "control": state,
            "raw_doa": state.get("DOA_VALUE", [None, 0])[0],
            "speech_detected": bool(state.get("DOA_VALUE", [0, 0])[1]),
            "beam_doa": doa,
            "smoothed_doa": self.control_state.smoothed_doa,
            "auto_beam_energy": energy,
            "confidence": confidence_from_energy(energy),
            "speaker_tracking": tracking,
            "target_mode": settings["target_mode"],
            "target_deg": settings["target_deg"],
            "target_matches": matches,
            "tolerance_deg": settings["tolerance_deg"],
            "channel_mode": "channel0",
            "updated": time.time(),
        }
        self.last_update = time.time()
        with self.lock:
            self.latest = snapshot
        if self.on_change:
            self.on_change()

    def _run(self):
        while self.running:
            if self.paused:
                if self.proc is not None:
                    self._stop_capture()
                    self.device = None
                time.sleep(0.1)
                continue
            try:
                if self.proc is None:
                    self._start_capture()
                frames_per_block = 1024
                block_bytes = frames_per_block * 2 * 2
                raw = self._read_exact(self.proc.stdout, block_bytes)
                if len(raw) != block_bytes:
                    raise RuntimeError("ALSA capture stream ended")
                self._handle_block(raw)
            except Exception as exc:
                with self.lock:
                    self.error = str(exc)
                self.service.fail("CAPTURE_INTERRUPTED")
                self._fail_recording(f"Audio capture stopped: {exc}")
                self._stop_capture()
                self._stop_player()
                self.device = None
                if self.running:
                    time.sleep(1.0)

    def snapshot(self):
        with self.lock:
            state = dict(getattr(self, "latest", {}))
            state["device"] = vars(self.device) if self.device else None
            state["capture_error"] = self.error
            state["playing"] = bool(self.play_mode)
            state["play_mode"] = self.play_mode
            state["playback_error"] = self.playback_error
            state["selected_channel"] = self.selected_channel
            state["playback_target"] = self.playback_target_name
            if self.file_player is not None and self.file_player.poll() is not None:
                return_code = self.file_player.returncode
                error = self.file_player.stderr.read().decode("utf-8", errors="replace").strip()
                if return_code:
                    self.playback_error = error or f"WAV player exited with status {return_code}"
                self.file_player = None
                self.file_playing = False
                temp_path, self.ab_temp_path = self.ab_temp_path, None
                if temp_path:
                    try:
                        os.unlink(temp_path)
                    except FileNotFoundError:
                        pass
            state["file_playing"] = self.file_playing
            state["file_name"] = self.file_name
            state["recording"] = self.recording_snapshot()
            state["speaker_tracking"] = self.speaker_tracker.snapshot()
            return state


class SharedSettings:
    def __init__(self):
        self.lock = threading.RLock()
        self.values = {
            "target_mode": "follow",
            "target_deg": 0.0,
            "tolerance_deg": 45.0,
            "channel_mode": "auto",
        }


class ControlMonitor:
    def __init__(self, vendor_path):
        self.lock = threading.RLock()
        self.latest = None
        self.error = "Starting read-only control connection…"
        self.smoothed_doa = None
        self.vendor_path = vendor_path
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, name="xvf-control", daemon=True)
        self.requests = queue.Queue()

    def request(self, action, **payload):
        task = {"action": action, **payload, "event": threading.Event()}
        self.requests.put(task)
        if not task["event"].wait(120):
            raise TimeoutError("XVF3800 control request timed out")
        if "error" in task:
            raise RuntimeError(task["error"])
        return task.get("result")

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread.is_alive():
            self.thread.join(timeout=1.5)

    def _run(self):
        from selection import CircularFilter
        smoother = CircularFilter()
        process = None
        while not self.stop_event.is_set():
            task = None
            try:
                if process is None or process.poll() is not None:
                    python = os.path.realpath(os.sys.executable)
                    script = os.path.join(os.path.dirname(__file__), "control.py")
                    command = ["sudo", "-n", "env", "PYTHONDONTWRITEBYTECODE=1",
                               f"PYTHONPATH={self.vendor_path}",
                               python, script, "--worker"]
                    process = subprocess.Popen(command, stdin=subprocess.PIPE,
                                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                               text=True, bufsize=1)
                try:
                    task = self.requests.get_nowait()
                except queue.Empty:
                    task = None
                request = {key: value for key, value in (task or {}).items() if key != "event"}
                process.stdin.write(json.dumps(request or {"action": "snapshot"}) + "\n")
                process.stdin.flush()
                line = process.stdout.readline()
                response = json.loads(line)
                if not response.get("ok"):
                    if task:
                        task["error"] = response.get("error", "USB control request failed")
                        task["event"].set()
                        continue
                    raise RuntimeError(response.get("error", "USB control read failed"))
                if task:
                    task["result"] = response.get("data")
                    task["event"].set()
                    if task["action"] != "snapshot":
                        self.stop_event.wait(0.01)
                        continue
                state = response["data"]
                state["received_monotonic"] = time.monotonic()
                filtered = smoother.update(math.degrees(state["AEC_AZIMUTH_VALUES"][3]))
                with self.lock:
                    self.latest = state
                    self.smoothed_doa = filtered
                    self.error = ""
                # Refresh live DOA/beam telemetry often enough for responsive
                # direction display while keeping the control channel read-only.
                self.stop_event.wait(0.15)
            except Exception as exc:
                if task:
                    task["error"] = str(exc)
                    task["event"].set()
                with self.lock:
                    self.error = str(exc)
                if process is not None:
                    try:
                        process.terminate()
                    except Exception:
                        pass
                    process = None
                self.stop_event.wait(2.0)
        if process is not None:
            try:
                process.terminate()
                process.wait(timeout=1)
            except Exception:
                try:
                    process.kill()
                except Exception:
                    pass
