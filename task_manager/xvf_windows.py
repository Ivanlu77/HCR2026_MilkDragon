"""Run sound_localization's server on Windows.

The server itself is Linux-only in two places: it records with `arecord` and reads the XVF3800 over USB through a
`sudo` helper. This module replaces just those two: audio comes from sounddevice, and the USB control is read
in-process. Denoiser, speaker tracker and HTTP API are sound_localization's own code, unchanged, so voice/ talks to it
exactly as it would on Linux.

    python task_manager/xvf_windows.py            # serves http://127.0.0.1:8765 until Ctrl+C
"""
import argparse
import os
import queue
import sys
import threading
import time
from collections import deque
from http.server import ThreadingHTTPServer
from pathlib import Path

SOUND_LOCALIZATION = Path(__file__).resolve().parent.parent / "sound_localization"
sys.path[:0] = [str(SOUND_LOCALIZATION), str(SOUND_LOCALIZATION / "vendor")]

import libusb_package  # noqa: E402  (provides libusb-1.0.dll for the vendored PyUSB)

_dll_dir = os.path.dirname(str(libusb_package.get_library_path()))
os.environ["PATH"] = _dll_dir + os.pathsep + os.environ["PATH"]
os.add_dll_directory(_dll_dir)

import sounddevice as sd  # noqa: E402
import control as xvf_control  # noqa: E402
import server  # noqa: E402
from denoise import StreamingSpectralDenoiser  # noqa: E402

BLOCK = 1024             # samples per block, as server.py's capture loop uses
CONTROL_INTERVAL = 0.15  # s between USB telemetry reads, as server.py's ControlMonitor uses


class WindowsMicService:
    def __init__(self, host="127.0.0.1", port=8765):
        self.audio = server.audio
        self.audio.denoiser = StreamingSpectralDenoiser()
        self.audio.input_delay = deque([0] * self.audio.denoiser.hop)
        self.audio.buffers = [deque(maxlen=4096), deque(maxlen=4096)]
        self.audio.spectrograms = [deque(maxlen=48), deque(maxlen=48)]
        self.blocks = queue.Queue()
        self.stopping = threading.Event()
        self.http = ThreadingHTTPServer((host, port), server.Handler)
        self.http.daemon_threads = True
        self.url = f"http://{host}:{port}"
        self.device = next((i for i, d in enumerate(sd.query_devices())
                            if "respeaker" in d["name"].lower() and d["max_input_channels"] >= 2), None)
        if self.device is None:
            raise RuntimeError("reSpeaker XVF3800 input not found (is it plugged in, and not attached to WSL?)")
        self.device_name = sd.query_devices(self.device)["name"]

    def start(self):
        self.stream = sd.InputStream(samplerate=16000, channels=2, dtype="int16", device=self.device,
                                     blocksize=BLOCK, callback=lambda data, *_: self.blocks.put(bytes(data)))
        self.stream.start()
        for target in (self._process_audio, self._poll_control, self.http.serve_forever):
            threading.Thread(target=target, daemon=True).start()
        return self

    def stop(self):
        self.stopping.set()
        self.stream.stop()
        self.http.shutdown()

    def _process_audio(self):
        while not self.stopping.is_set():
            try:
                raw = self.blocks.get(timeout=1)
            except queue.Empty:
                continue
            self.audio._handle_block(raw)

    def _poll_control(self):
        device, reported = None, None
        while not self.stopping.is_set():
            try:
                if device is None:
                    device = xvf_control.XVFControl()
                state = device.snapshot()
                state["received_monotonic"] = time.monotonic()
                with server.control.lock:
                    server.control.latest = state
                    server.control.error = ""
                reported = None
            except Exception as e:  # unplugged or busy: keep the audio going and retry
                if repr(e) != reported:
                    print(f"XVF3800 direction unavailable: {e}", flush=True)
                    reported = repr(e)
                with server.control.lock:
                    server.control.error = str(e)
                device = None
                self.stopping.wait(1.0)
            self.stopping.wait(CONTROL_INTERVAL)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    service = WindowsMicService(port=args.port).start()
    print(f"XVF3800 service on {service.url} (Ctrl+C to stop)")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        service.stop()


if __name__ == "__main__":
    main()
