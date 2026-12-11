"""
Run sound_localization's microphone server inside this process on Linux.

``sound_localization/server.py`` reads the XVF3800's direction through a
helper started with ``sudo``. This module starts the same server (same
audio capture, denoiser, speaker tracker and HTTP API) but reads the
direction over USB in this process instead, the way
``task_manager/xvf_windows.py`` does on Windows. No sudo is needed at run
time once ``config/99-mlkdrg-respeaker.rules`` is installed.

Two things are changed on the way from the device to the server:

* The direction is read about 30 times a second rather than 3, by
  reading only the values the direction needs and the rest now and then.
  A wake word lasts about a second, and three readings are too few.
* The device's speech flag is cleared while it measures no sound energy
  (:func:`gate_speech`). In a quiet room the flag is often set anyway,
  and the angle then jumps at random; the server would take that for a
  speaker's direction.

No ROS imports: the voice node and the calibration tool both use it.
"""

from http.server import ThreadingHTTPServer
from pathlib import Path
import sys
import threading
import time

CONTROL_INTERVAL = 0.03  # s between direction reads
FULL_INTERVAL = 5.0      # s between reads of everything the server shows
DIRECTION_VALUES = ('DOA_VALUE', 'AEC_AZIMUTH_VALUES', 'AEC_SPENERGY_VALUES')


def default_repo_dir():
    """Return the source checkout that holds voice/ and sound_localization/."""
    here = Path(__file__).resolve()
    beside = here.parents[1]
    if (beside / 'sound_localization').is_dir():
        return beside
    # Installed as a copy: look in the workspace's src/ instead.
    for parent in here.parents:
        for found in sorted((parent / 'src').glob('*/code/sound_localization')):
            return found.parent
    return beside


def gate_speech(state, min_energy):
    """
    Return ``state`` with the speech flag cleared if there is no sound.

    ``state`` is a device snapshot. Its speech flag (``DOA_VALUE[1]``) is
    kept only while the selected beam's energy
    (``AEC_SPENERGY_VALUES[3]``) is above ``min_energy``.
    """
    doa = state.get('DOA_VALUE') or []
    energy = state.get('AEC_SPENERGY_VALUES') or []
    if len(doa) < 2 or not doa[1]:
        return state
    if len(energy) >= 4 and energy[3] > min_energy:
        return state
    return {**state, 'DOA_VALUE': [doa[0], 0, *doa[2:]]}


class MicService:
    """sound_localization's server with in-process USB direction reads."""

    def __init__(self, sound_dir, host='127.0.0.1', port=8765,
                 offset_deg=None, min_energy=0.0):
        sound_dir = Path(sound_dir)
        if not (sound_dir / 'server.py').exists():
            raise RuntimeError(
                f'sound_localization not found at {sound_dir}; set the '
                'sound_dir parameter to its folder'
            )
        sys.path[:0] = [str(sound_dir), str(sound_dir / 'vendor')]
        import control as xvf_control
        import server
        self.server = server
        self.xvf_control = xvf_control
        self.stopping = threading.Event()
        self.http = ThreadingHTTPServer((host, port), server.Handler)
        self.http.daemon_threads = True
        self.url = f'http://{host}:{port}'
        self.direction_error = None
        self.min_energy = min_energy
        self.paused = False
        if offset_deg is not None:
            # The calibrated front, whatever orientation.json says.
            tracker = server.audio.speaker_tracker
            with tracker.lock:
                tracker.offset = float(offset_deg) % 360.0

    def start(self):
        """Start audio capture, direction polling and the HTTP API."""
        self.server.audio.start()
        for target in (self._poll_control, self.http.serve_forever):
            threading.Thread(target=target, daemon=True).start()
        return self

    def set_paused(self, paused):
        """
        Stop (True) or restart (False) the microphone and direction reads.

        Paused, the capture (arecord, its denoiser) and the USB direction
        reads stop: nothing of the microphone uses the CPU.
        """
        self.paused = bool(paused)
        self.server.audio.paused = self.paused

    def stop(self):
        """Stop everything started by :meth:`start`."""
        self.stopping.set()
        self.server.audio.stop()
        self.http.shutdown()

    def _poll_control(self):
        device = None
        state = None
        full_at = 0.0
        control = self.server.control
        while not self.stopping.is_set():
            if self.paused:
                self.stopping.wait(0.1)
                continue
            try:
                if device is None:
                    device = self.xvf_control.XVFControl()
                    state = None
                now = time.monotonic()
                if state is None or now - full_at > FULL_INTERVAL:
                    state = device.snapshot()
                    full_at = now
                else:
                    state = dict(state)
                    for name in DIRECTION_VALUES:
                        state[name] = device.read(name)
                    state['timestamp'] = time.time()
                state['received_monotonic'] = time.monotonic()
                with control.lock:
                    control.latest = gate_speech(state, self.min_energy)
                    control.error = ''
                self.direction_error = None
            except Exception as problem:  # noqa: B902
                # Unplugged, busy or no permission: keep the audio going
                # and try again.
                if repr(problem) != self.direction_error:
                    hint = ''
                    if 'ccess' in str(problem) or 'ermission' in str(problem):
                        hint = (' (install config/99-mlkdrg-respeaker.rules'
                                ' and replug the microphone)')
                    print(f'XVF3800 direction unavailable: {problem}{hint}',
                          flush=True)
                    self.direction_error = repr(problem)
                with control.lock:
                    control.error = str(problem)
                device = None
                self.stopping.wait(1.0)
            self.stopping.wait(CONTROL_INTERVAL)
