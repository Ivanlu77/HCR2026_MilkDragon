"""Local browser GUI and read-only XVF3800 capture/control service."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import threading
import time
import glob
import queue
from urllib.parse import urlparse

from audio import AudioCapture, ControlMonitor, SharedSettings


ROOT = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(ROOT, "static")
settings = SharedSettings()
control = ControlMonitor(os.path.join(ROOT, "vendor"))
audio = AudioCapture(control, settings)
BACKUPS = os.path.join(ROOT, "backups")


def latest_backup():
    files = sorted(glob.glob(os.path.join(BACKUPS, "xvf3800_*.json")), key=os.path.getmtime, reverse=True)
    if not files:
        return None
    return os.path.basename(files[0])


def json_safe(value):
    if isinstance(value, float) and (value != value or value in (float("inf"), float("-inf"))):
        return None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, status, body, content_type="application/json; charset=utf-8"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/health":
            ready = audio.service.ready()
            with control.lock:
                current = dict(control.latest or {})
                control_error = control.error
            received = current.get("received_monotonic")
            telemetry_ready = received is not None and 0 <= time.monotonic() - received <= 0.8
            self._send(200 if ready else 503, json.dumps({
                "status": "ok" if ready and telemetry_ready else "degraded" if ready else "unavailable",
                "audio_ready": ready, "telemetry_ready": telemetry_ready,
                "capture_error": audio.error, "control_error": control_error}))
            return
        if path == "/api/audio/stream":
            self._stream_audio()
            return
        if path.startswith("/api/captures/"):
            parts = path.strip("/").split("/")
            try:
                if len(parts) == 3:
                    self._send(200, json.dumps(audio.service.snapshot(parts[2])))
                elif len(parts) == 4 and parts[3] == "audio":
                    self._send(200, audio.service.wav(parts[2]), "audio/wav")
                else:
                    self._send(404, json.dumps({"error": "NOT_FOUND"}))
            except KeyError:
                self._send(404, json.dumps({"error": "CAPTURE_NOT_FOUND"}))
            except RuntimeError as exc:
                self._send(409, json.dumps({"error": str(exc)}))
            return
        if path == "/":
            self._send(200, open(os.path.join(STATIC, "index.html"), encoding="utf-8").read(), "text/html; charset=utf-8")
            return
        if path == "/api/state":
            state = audio.snapshot()
            with control.lock:
                control_error = control.error
                state["smoothed_doa"] = control.smoothed_doa
                current = dict(control.latest or {})
            state["control"] = current
            state["speaker_tracking"] = audio.speaker_tracker.snapshot()
            state["control_error"] = control_error
            if current.get("VERSION"):
                state["firmware"] = ".".join(map(str, current["VERSION"]))
            if current.get("AEC_AZIMUTH_VALUES"):
                state["beam_doa"] = (current["AEC_AZIMUTH_VALUES"][3] * 180 / 3.141592653589793) % 360
            if current.get("AEC_SPENERGY_VALUES"):
                state["auto_beam_energy"] = current["AEC_SPENERGY_VALUES"][3]
            if current.get("DOA_VALUE"):
                state["raw_doa"] = current["DOA_VALUE"][0]
                state["speech_detected"] = bool(current["DOA_VALUE"][1])
            offset = audio.speaker_tracker.snapshot()["robot_forward_offset_deg"]
            state["azimuth_reference"] = "robot forward=0 degrees; positive follows increasing XVF3800 azimuth"
            state["raw_doa_robot"] = ((float(state["raw_doa"]) + offset) % 360
                                       if state.get("raw_doa") is not None else None)
            state["beam_doa_robot"] = ((float(state["beam_doa"]) + offset) % 360
                                       if state.get("beam_doa") is not None else None)
            routes = [current.get("AUDIO_MGR_OP_L"), current.get("AUDIO_MGR_OP_R")]
            state["routes"] = routes
            state["asr_enabled"] = bool(current.get("AEC_ASROUTONOFF", [0])[0])
            self._send(200, json.dumps(json_safe(state), allow_nan=False))
            return
        if path == "/api/recording":
            self._send(200, json.dumps(audio.recording_snapshot()))
            return
        if path == "/api/tracking":
            self._send(200, json.dumps(json_safe(audio.speaker_tracker.snapshot()), allow_nan=False))
            return
        if path == "/api/backup":
            filename = latest_backup()
            result = None
            if filename:
                with open(os.path.join(BACKUPS, filename), encoding="utf-8") as stream:
                    backup = json.load(stream)
                result = {"settings_count": len(backup.get("settings", {})),
                          "read_error_count": len(backup.get("read_errors", {}))}
            self._send(200, json.dumps({"filename": filename, "backup": result}))
            return
        self._send(404, json.dumps({"error": "not found"}))

    def _stream_audio(self):
        if not audio.service.ready():
            self._send(503, json.dumps({"error": "AUDIO_UNAVAILABLE"}))
            return
        try:
            subscriber = audio.service.subscribe()
        except RuntimeError as exc:
            self._send(503, json.dumps({"error": str(exc)}))
            return
        try:
            self.connection.settimeout(5)
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            while audio.service.ready():
                try:
                    block = subscriber.get(timeout=0.5)
                except queue.Empty:
                    continue
                self.wfile.write((json.dumps(block) + "\n").encode("utf-8"))
                self.wfile.flush()
        except (OSError, TimeoutError):
            pass
        finally:
            audio.service.unsubscribe(subscriber)

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 <= length <= 4096:
                self._send(413, json.dumps({"error": "REQUEST_TOO_LARGE"}))
                return
            data = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            if path == "/api/captures":
                self._send(201, json.dumps(audio.service.start_capture(data)))
                return
            if path.startswith("/api/captures/"):
                parts = path.strip("/").split("/")
                if len(parts) == 4 and parts[3] == "stop":
                    self._send(200, json.dumps(audio.service.snapshot(parts[2], stop=True)))
                else:
                    self._send(404, json.dumps({"error": "NOT_FOUND"}))
                return
            if path == "/api/interaction":
                tracking = audio.speaker_tracker.interaction(data.get("event", ""))
                self._send(200, json.dumps({"ok": True, "speaker_tracking": json_safe(tracking)}))
                return
            if path == "/api/orientation":
                action = data.get("action")
                if action == "calibrate_front":
                    with control.lock:
                        current = dict(control.latest or {})
                    doa = current.get("DOA_VALUE") or []
                    azimuths = current.get("AEC_AZIMUTH_VALUES") or []
                    received = current.get("received_monotonic")
                    fresh = received is not None and 0 <= time.monotonic() - received <= 0.8
                    if not fresh or len(doa) < 2 or not doa[1] or len(azimuths) < 4:
                        raise ValueError("Calibration needs a currently detected speaker. Put one person directly in front and try again.")
                    selected_beam_deg = azimuths[3] * 180 / 3.141592653589793
                    result = audio.speaker_tracker.calibrate_front(selected_beam_deg)
                elif action == "set_offset":
                    result = audio.speaker_tracker.set_forward_offset(data.get("offset_deg"))
                else:
                    raise ValueError("action must be calibrate_front or set_offset")
                self._send(200, json.dumps({"ok": True, "speaker_tracking": json_safe(result)}))
                return
            if path == "/api/settings":
                with settings.lock:
                    if "target_mode" in data:
                        settings.values["target_mode"] = "manual" if data["target_mode"] == "manual" else "follow"
                    if "target_deg" in data:
                        settings.values["target_deg"] = float(data["target_deg"]) % 360
                    if "tolerance_deg" in data:
                        settings.values["tolerance_deg"] = max(5.0, min(180.0, float(data["tolerance_deg"])))
                    if "channel_mode" in data:
                        mode = data["channel_mode"]
                        settings.values["channel_mode"] = mode if mode in ("auto", "left", "right") else "auto"
                self._send(200, json.dumps({"ok": True}))
                return
            if path == "/api/record":
                result = audio.start_denoise_recording()
                self._send(200, json.dumps({"ok": True, "recording": result}))
                return
            if path == "/api/playback":
                action = data.get("action")
                if action == "recording":
                    audio.play_saved_recording(data.get("filename"))
                elif action in ("comparison_original", "comparison_denoised"):
                    side = "original" if action.endswith("original") else "denoised"
                    audio.play_denoise_comparison(side)
                elif action in ("enhanced", "original"):
                    audio.set_live_playback(action)
                elif action == "stop":
                    audio.set_live_playback(None)
                    audio.stop_file_playback()
                else:
                    raise ValueError("Unknown playback action")
                self._send(200, json.dumps({"ok": True}))
                return
            if path == "/api/device/backup":
                snapshot = control.request("snapshot")
                data_result = control.request("backup")
                os.makedirs(BACKUPS, exist_ok=True)
                stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{int((time.time() % 1) * 1000):03d}"
                filename = f"xvf3800_{stamp}.json"
                document = {
                    "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "firmware": snapshot.get("VERSION"),
                    "settings": data_result["values"],
                    "read_errors": data_result["errors"],
                    "coverage": "All readable settings in the official XVF3800 API, including USB bit depth and available USB routes.",
                    "restore_excluded": ["USB_BIT_DEPTH is backed up but skipped during restore because setting it reboots UA firmware and resets parameters",
                                         "TEST_CORE_BURN and other reboot/reset actions",
                                         "write-only commands and special AEC filter transfer sequence"],
                }
                path_saved = os.path.join(BACKUPS, filename)
                with open(path_saved, "x", encoding="utf-8") as stream:
                    json.dump(document, stream, indent=2)
                self._send(200, json.dumps({"ok": True, "filename": filename,
                                            "saved": len(document["settings"]),
                                            "errors": len(document["read_errors"])}))
                return
            self._send(404, json.dumps({"error": "not found"}))
        except KeyError:
            self._send(404, json.dumps({"error": "CAPTURE_NOT_FOUND"}))
        except RuntimeError as exc:
            self._send(503 if str(exc) == "AUDIO_UNAVAILABLE" else 409, json.dumps({"error": str(exc)}))
        except Exception as exc:
            self._send(400, json.dumps({"error": str(exc)}))


def main():
    host = os.environ.get("XVF_MVP_HOST", "127.0.0.1")
    port = int(os.environ.get("XVF_MVP_PORT", "8765"))
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    control.start()
    audio.start()
    print(f"XVF3800 MVP: http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        audio.stop()
        control.stop()


if __name__ == "__main__":
    main()
