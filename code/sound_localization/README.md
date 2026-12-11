# reSpeaker XVF3800 Audio Monitor and Enhancement MVP

A local web application for monitoring the reSpeaker XVF3800 USB audio stream, applying lightweight host-side noise reduction, and inspecting the device's live direction telemetry. It also supports synchronized original/enhanced WAV recording and A/B playback.

The application uses the existing device firmware and USB audio routing. Its web UI does not expose device-setting or routing writes. Device control telemetry is read through the official XVF3800 USB control protocol. The source includes the PyUSB dependency and its BSD-3-Clause license under `vendor/`.

## On the robot

`voice_node` does not run `server.py`. It starts the same server (capture,
denoiser, tracker and this HTTP API on `127.0.0.1:8765`) inside its own
process through `mlkdrg_control/xvf_service.py`, with three differences:

- The direction is read over USB in-process, so no `sudo` helper is needed
  once `config/99-mlkdrg-respeaker.rules` is installed.
- It is read about 30 times a second, and the speech flag is cleared while
  the microphone measures almost no sound energy.
- The robot-front offset comes from the clap calibration
  (`ros2 run mlkdrg_control direction_calibrate`, saved in
  `~/.ros/mlkdrg_direction_calibration.json`) and overrides `orientation.json`.

See [voice/README.md](../voice/README.md). The rest of this page describes
the server run by itself (`python3 server.py`), which is how to see the web
page and test the microphone without ROS. Do not run it at the same time as
`voice_node`: only one process can own the microphone.

## Features

- Detects the XVF3800 ALSA capture device by its USB audio name.
- Captures the stereo USB endpoint, while using only host capture channel 0 as the application's primary mono input.
- Displays live input/enhanced waveforms, levels, spectra, and spectrograms.
- Runs a causal, lightweight spectral denoiser and provides a single mono enhanced stream.
- Records synchronized 10-second Channel 0 original and denoised WAV files, then plays either for level-matched A/B comparison.
- Displays a robot-relative direction estimate from the XVF3800 auto-selected beam angle while the device speech flag is active. It applies a host-only robot-front offset, circular smoothing, and a 300 ms no-speech hold before showing `NA`.
- Exposes state through the local HTTP API, including `/api/state`, `/api/tracking`, `/api/interaction`, and `/api/orientation`.

## Hardware and platform requirements

- A reSpeaker XVF3800 4-Mic Array connected over USB, with firmware exposing stereo 16 kHz `S16_LE` capture. The capture code currently requires exactly two channels and this sample format.
- Linux with ALSA. `arecord` is required for capture and `aplay` is the playback fallback; install them from the `alsa-utils` package on Debian/Ubuntu.
- USB access to the XVF3800 control interface, VID:PID `2886:001a`, to display DOA and other telemetry.
- Python 3.10 or newer.
- Optional: PipeWire tools `wpctl`, `pw-cat`, and `pw-play`. The application uses them for playback-device selection and playback when available.

The web service binds to `127.0.0.1:8765` by default; `XVF_MVP_HOST` and `XVF_MVP_PORT` configure the bind address and port. It is intended for local development and is not an authenticated or production-hardened service.

## Dependencies

The application logic and tests use the Python standard library. PyUSB 1.2.1 is vendored in `vendor/usb/`; its upstream license is in `vendor/PYUSB-LICENSE.txt`. The host also needs ALSA tools and a libusb runtime for USB control. No `pip install` step is required for the checked-in dependency set.

## Setup and run

Install the system packages on Debian/Ubuntu:

```bash
sudo apt update
sudo apt install alsa-utils libusb-1.0-0
```

From the project directory, start the server:

```bash
python3 server.py
```

Open <http://127.0.0.1:8765> in a browser. Stop the service with **Ctrl+C**.

The USB control monitor currently invokes its helper through `sudo -n`. Configure an appropriate local, non-interactive permission policy for that helper, or run the service in an environment where the control interface is accessible through that invocation. Do not grant broad privileges solely for convenience. Without USB control access, ALSA capture may still work, but direction and device telemetry will be unavailable. ALSA capture and speaker playback also require the current user to have access to the relevant audio devices.

To select a PipeWire output explicitly, set `XVF_MVP_PLAYBACK_TARGET` to the sink's node name before starting the server. Use `wpctl status -n` to inspect available nodes. The default logic prefers a built-in analog output over the reSpeaker playback endpoint where possible.

## Usage

- The top direction panel shows the current robot-relative estimate. Use **Calibrate current speaker as robot front (0°)** while a speaker is in front of the robot and XVF3800 speech detection is active. This updates a host-side angle offset only. The offset is saved atomically to `orientation.json` and restored on restart. Set `XVF3800_ROBOT_FORWARD_OFFSET_DEG` to override the saved offset at startup.
- The denoising panel displays Channel 0 input and the denoised mono signal. **Record original + denoised** saves two synchronized 10-second WAV files under `recordings/`; use the two playback buttons for A/B comparison. **Listen to enhanced live output** plays the live mono denoised signal through the selected computer output.
- Raw DOA, selected-beam telemetry, energy, and route details remain visible as secondary diagnostics.

### Host API

- `GET /api/state`: audio status, GUI telemetry, raw DOA, beam data, routes, and `speaker_tracking`.
- `GET /api/tracking`: current direction state. `target_azimuth` and `target_azimuth_robot` are the current robot-relative angle, or `null` when unavailable.
- `POST /api/orientation` with `{"action":"calibrate_front"}`: calibrate the currently detected selected-beam angle as robot-forward. Requires active speech detection.
- `POST /api/orientation` with `{"action":"set_offset","offset_deg":123}`: set a host-only angular offset.
- `POST /api/interaction` with `{"event":"start"}`, `tts_start`, `tts_end`, or `end`: send optional robot interaction lifecycle signals.
- `POST /api/record`: begin synchronized 10-second original/enhanced recording.
- `POST /api/playback`: control live playback or A/B playback; see `server.py` for accepted action names.

The API has no authentication and defaults to loopback. Do not expose it directly to an untrusted network.

## Integration API: enhanced audio and interaction captures

Only one ALSA capture process owns the microphone. HTTP clients share the same
enhanced audio source; they must not open another `arecord` process. The output
contract is **16,000 Hz, mono, signed 16-bit little-endian PCM**. Devices with
another rate, channel count, or format are rejected with a capture error; no
resampling is performed. The original stereo channel 0 remains the signal input.

### Health and deployment

```bash
curl -i http://127.0.0.1:8765/api/health
```

The response includes `status`, `audio_ready`, `telemetry_ready`, `capture_error`,
and `control_error`. HTTP 200 means audio has arrived within one second. The
status is `degraded` if audio is available but direction telemetry is not fresh;
it is `ok` when both are available. HTTP 503 means audio is unavailable. USB
telemetry failure does not prevent audio capture. Telemetry freshness is 0.8 s.

For another computer on a trusted local network to connect:

```bash
XVF_MVP_HOST=0.0.0.0 XVF_MVP_PORT=8765 python3 server.py
# On the client, replace ROBOT_IP with the Linux host's actual address:
curl http://ROBOT_IP:8765/api/health
```

This exposes microphone data and controls without authentication. Use loopback
for same-host integration, or a trusted network and appropriate host firewall.

### Download one interaction as a WAV file

Start a capture while the microphone is ready:

```bash
curl -X POST http://127.0.0.1:8765/api/captures \
  -H 'Content-Type: application/json' \
  -d '{"task_id":"task_001","command_id":"record_001","max_duration_s":30,"no_speech_timeout_s":10,"pre_roll_s":0.256}'
```

HTTP 201 returns a generated `capture_id` and the capture metadata. Replace
`CAPTURE_ID` below with that returned identifier:

```bash
curl http://127.0.0.1:8765/api/captures/CAPTURE_ID
curl -X POST http://127.0.0.1:8765/api/captures/CAPTURE_ID/stop
curl --fail http://127.0.0.1:8765/api/captures/CAPTURE_ID/audio -o instruction.wav
```

| Start field | Default | Accepted values |
| --- | --- | --- |
| `task_id`, `command_id` | `null` | Optional strings, at most 128 characters |
| `max_duration_s` | 30 | 1 through 60 seconds, including pre-roll |
| `no_speech_timeout_s` | 10 | Greater than 0 through 60 seconds after the request |
| `pre_roll_s` | 0.256 | 0 through 0.5 seconds; limited by available history |

The result includes the identifiers, format, `state`, `frames`, `duration_s`,
`start_stamp`, `end_stamp`, actual `pre_roll_s`, limits, `stop_reason`, and `error`.
States are `recording`, `complete`, and `failed`. Timestamps are Unix UTC seconds
estimated on the host, not hardware acquisition timestamps. They describe the
source timeline, including the denoiser's 16 ms algorithmic delay correction.
ALSA/USB buffering and host scheduling add uncertainty; validate synchronization
on hardware before pairing audio with camera frames.

Stopping is idempotent. A capture also completes at the exact sample limit with
`stop_reason=MAX_DURATION`. If no fresh device-reported speech is observed after
the request before the timeout, it fails with `NO_SPEECH`. Missing USB telemetry
therefore also prevents speech detection; increase the timeout or stop manually
before it expires when testing audio alone. There is no automatic end-of-utterance
VAD: the caller stops after its own endpoint detection. Pre-roll speech does not
count toward detecting a new answer.

Interrupted or stalled audio makes the capture fail rather than return a successful
partial recording. Only completed captures can be downloaded. Captures are held
in memory, lost on restart, and limited to 16 records with one active capture.
Starting a new capture evicts the oldest retained record when the limit is reached.
This API does not create WAV files on the server. Existing 10-second A/B recordings
remain separate and continue to be stored under `recordings/`.

Common HTTP errors: 400 invalid JSON/parameters; 404 `CAPTURE_NOT_FOUND` (including
evicted captures); 409 `CAPTURE_BUSY` or `CAPTURE_NOT_COMPLETE`; 413 request body
larger than 4096 bytes; 503 `AUDIO_UNAVAILABLE`. Capture status contains runtime
errors such as `NO_SPEECH`, `CAPTURE_INTERRUPTED`, or `SERVICE_STOPPED`.

A complete Python client using only the standard library:

```python
import json
import time
from urllib.request import Request, urlopen

BASE = "http://127.0.0.1:8765"

def api(path, body=None):
    request = Request(BASE + path,
                      data=None if body is None else json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=10) as response:
        return json.load(response)

capture = api("/api/captures", {"task_id": "task_001", "max_duration_s": 15})
identifier = capture["capture_id"]
time.sleep(5)  # Replace with your own end-of-utterance detection.
result = api(f"/api/captures/{identifier}/stop", {})
if result["state"] != "complete":
    raise RuntimeError(result)
with urlopen(BASE + f"/api/captures/{identifier}/audio", timeout=10) as response:
    with open("instruction.wav", "wb") as output:
        output.write(response.read())
```

### Subscribe to continuous enhanced audio

`GET /api/audio/stream` returns `application/x-ndjson`: one JSON object per line.
Each line contains `sequence`, `capture_stamp`, `frames`, `sample_rate`,
`channels`, `encoding`, `speech_detected`, and `pcm_base64`. Decode `pcm_base64`
to get actual PCM bytes. It is not a WAV stream. `capture_stamp` estimates the
first source sample time as Unix UTC seconds, with the same timing limitations
as interaction captures. Typical blocks contain 1024 samples (64 ms).

```python
import base64
import json
from urllib.request import urlopen

with urlopen("http://127.0.0.1:8765/api/audio/stream", timeout=10) as response:
    with open("enhanced.pcm", "wb") as output:
        previous = None
        for line in response:
            block = json.loads(line)
            if previous is not None and block["sequence"] != previous + 1:
                print("Audio blocks were dropped; reset downstream continuity state.")
            previous = block["sequence"]
            output.write(base64.b64decode(block["pcm_base64"]))
```

Stop the client with Ctrl+C. Play the resulting raw file on Linux with:

```bash
aplay -t raw -f S16_LE -r 16000 -c 1 enhanced.pcm
```

Each subscriber has a 16-block queue; oldest queued blocks are dropped for slow
clients without blocking microphone capture or other clients. Up to 16 stream
clients can connect (503 `STREAM_CLIENT_LIMIT` otherwise). Slow socket writes
time out after five seconds. A stalled source closes the stream; clients must
reconnect and check timestamps for gaps after interruptions. Sequence numbers
are process-local and restart from zero after server restart.

### Direction contract and persistent calibration

```bash
curl http://127.0.0.1:8765/api/tracking
curl -X POST http://127.0.0.1:8765/api/orientation \
  -H 'Content-Type: application/json' -d '{"action":"calibrate_front"}'
```

Stand directly in front of the robot and speak while calibrating. Calibration
requires fresh USB telemetry and active speech. It changes only host orientation,
not firmware settings. `set_offset` remains supported, for example
`{"action":"set_offset","offset_deg":237}`.

| Tracking field | Meaning |
| --- | --- |
| `valid` | Whether the direction is usable now, including a brief pause hold |
| `azimuth_rad` | Robot-relative azimuth in [0, 2*pi), or `null` |
| `frame_id` | Local calibrated direction frame; default `microphone_robot_forward` |
| `positive_direction` | Increasing device azimuth; physical rotation sign must be checked |
| `speech_detected` | Fresh device speech flag; false when telemetry expires |
| `measurement_stamp` | Last valid direction telemetry timestamp, Unix UTC seconds |
| `age_ms` | Monotonic age of the last valid direction measurement, or `null` |
| `direction_status` | `available`, `held`, or `unavailable` |
| `target_azimuth`, `target_azimuth_robot` | Backward-compatible robot-relative degrees |
| `target_azimuth_device` | Device-relative degrees while valid |

Robot forward is zero. The frame name does not establish a ROS TF transform or
guarantee ROS counterclockwise yaw conventions. Verify left/right on the mounted
array before using these measurements for motion. A host offset alone cannot
reverse a physical rotation convention. Direction is not distance, map position,
or persistent speaker identity.

The tracker holds an angle for at most 300 ms after observed speech ends. It
invalidates telemetry after 0.8 s even if processing has stopped; queries recheck
freshness using a monotonic clock. `updated` is processing time, not acquisition
time. Check `valid` and `age_ms` before using an angle.

Orientation writes are atomic and saved to `orientation.json` (Git-ignored).
Use `XVF3800_ORIENTATION_FILE` to select another path. Startup precedence is
`XVF3800_ROBOT_FORWARD_OFFSET_DEG`, then the saved file, then zero. An environment
override remains authoritative on every restart until removed. Use
`XVF3800_DIRECTION_FRAME` to name the local calibrated frame. Configuration must
be valid JSON with a finite `offset_deg`; invalid configuration stops startup.

These APIs implement the microphone front end only. Wake-word detection, Whisper,
automatic utterance segmentation, ROS 2 adapters, and TTS suppression are not
implemented here. The existing interaction lifecycle endpoint remains compatible;
`tts_start`/`tts_end` currently do not suppress robot playback audio.

## Automated verification

Run the existing standard-library test suite:

```bash
python3 -m unittest discover -s tests -v
```

## Current limitations and data handling

- The selected-beam direction is an estimate of the XVF3800's currently selected direction, not an identity-tracked speaker position. If the device switches beams, the displayed direction can switch to another talker.
- Beam energy and DOA do not identify speakers. The host-side spectral denoiser does not separate simultaneous competing speech, and it cannot recover speech suppressed by the device beamformer.
- The XVF3800 `DOA_VALUE` speech flag gates the selected-beam angle. During speech the application uses `AEC_AZIMUTH_VALUES[3]` (auto-selected beam azimuth), which is reported in radians by the device and converted to degrees on the host. Direction accuracy depends on device configuration, microphone orientation, room acoustics, and telemetry behavior.
- The spectral denoiser is a conservative host-side baseline, not a neural speech-enhancement model. It primarily suppresses stationary or slowly changing noise; aggressive suppression can distort or remove quiet speech.
- Recording files contain microphone audio and may contain personal speech. They are kept locally in `recordings/` and are excluded from Git by `.gitignore`. Device backups under `backups/` are also excluded. This project setup does not delete these files.
- Voice identities are not registered or persisted by the current direction tracker.

The device control command IDs follow the official [reSpeaker XVF3800 host-control client](https://github.com/respeaker/reSpeaker_XVF3800_USB_4MIC_ARRAY/blob/master/python_control/xvf_host.py). The vendored PyUSB source is retained with its license.
