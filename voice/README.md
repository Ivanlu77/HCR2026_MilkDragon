# Voice module

Wake word → record one spoken command → English speech-to-text → LLM turns it into a robot plan.

```
"Hi Milk Dragon"  →  plays "我是奶龙"  →  "go to the left table and get the pen"
                                              │
          [1] go_to_table(left)  ◄─  plan  ◄──┘
          [2] pick_up(pen)
          [3] bring_to_user()
```

| Stage | What | Where it runs |
|---|---|---|
| Wake word | openWakeWord, two custom models: `MilkDragon` ("Hi Milk Dragon") and `hey_nailong` ("Hey 奶龙") | local |
| Recording | Silero VAD: starts after the wake sound, ends after 0.8 s of silence (5 s no-speech / 10 s max timeouts) | local |
| Speech-to-text | NVIDIA Parakeet TDT 0.6B v2 (English) via sherpa-onnx, ~0.1 s per command | local |
| Command → plan | LLM with a fixed JSON schema (Gemini now, DeepSeek planned) | API |

## Files

| File | Purpose |
|---|---|
| `voice_command.py` | The full pipeline. This is what you run. |
| `command_parser.py` | Transcript → `CommandPlan`. Can be run on its own with typed text, no mic needed. |
| `wake_test.py` | Wake word only (plays the sound on wake). Also holds the shared audio helpers. |
| `download_models.py` | Downloads the VAD/ASR models into `voice/models/` (not in git, ~650 MB). |
| `MilkDragon.onnx`, `hey_nailong.onnx` | Wake word models. |
| `sounds/<model>.wav` | Sound played when that wake word fires (16-bit PCM wav, any rate). Missing → beep. |

## Setup (once per machine)

```
pip install -r voice/requirements.txt
python voice/download_models.py
```

Then an API key for the LLM, as an environment variable (never commit keys):

| `--llm` | Env var | Default model | Notes |
|---|---|---|---|
| `gemini` (default) | `GEMINI_API_KEY` | `gemini-3.5-flash-lite` | Free tier from https://aistudio.google.com/apikey — use a project **without** billing |
| `deepseek` | `DEEPSEEK_API_KEY` | `deepseek-chat` | Planned final choice |
| `openai` | `OPENAI_API_KEY` | `gpt-4.1-mini` | |

Windows: `setx GEMINI_API_KEY "..."`, then **restart VS Code / open a new terminal from the Start menu** — terminals
that were already open don't see it. For the current PowerShell only:
`$env:GEMINI_API_KEY = [Environment]::GetEnvironmentVariable('GEMINI_API_KEY','User')`.
Override the model with `LLM_MODEL=...`.

## Running

Run from the repo root (`HCR2026_MilkDragon/`):

```
python voice/voice_command.py --speaker default
```

Say "Hi Milk Dragon", wait for "我是奶龙" and then the beep (the mic is ignored until the beep ends), then say the command.
Ctrl+C to stop.

| Option | Default | Meaning |
|---|---|---|
| `--speaker` | reSpeaker output | `default` = system speaker (laptop). The reSpeaker only makes sound if a speaker is plugged into its 3.5 mm jack. |
| `--mic` | reSpeaker | Device index or name substring. |
| `--threshold` | 0.35 | Wake word score needed to trigger. Higher = fewer false wakes, more missed wakes. |
| `--llm` | gemini | `gemini` / `deepseek` / `openai` |
| `--no-llm` | off | Only transcribe, don't call the LLM. |
| `--no-save` | off | Don't keep recordings in `voice/recordings/` (git-ignored). |

### With sound direction (Linux)

`sound_localization/server.py` owns the microphone, so voice reads audio and direction from it over HTTP instead of
opening the mic itself. Start the server first (setup in `sound_localization/README.md`), then:

```
python3 sound_localization/server.py
python3 voice/voice_command.py --audio-source xvf
```

Order of events: wake word heard while audio and direction are being received → the answer plays and the turn starts
at the same time → a beep plays once both have finished → the command is recorded from the end of the beep. The mic
is ignored until then, so anything said before the beep is lost, and direction readings are dropped until the robot
is listening for a wake word again.

The base is not connected yet: `SimulatedTurn` in `wake_response.py` only prints and waits as long as the turn would
take (`--turn-speed`). Replace it with an object that has the same `turn(yaw_rad)` method, which returns when the
turn has ended. `yaw_rad` is relative to the robot's current heading, in (-pi, pi].

| Option | Default | Meaning |
|---|---|---|
| `--audio-source` | `local` | `xvf` = audio and direction from the server. `local` = local mic, no direction, no turn. |
| `--xvf-url` | `http://127.0.0.1:8765` | Where the server is. |
| `--doa-sign` | `1` | `-1` if a speaker on the robot's left gives a negative yaw. Check on the mounted array before connecting a motor. |
| `--min-doa-confidence` | `0.5` | Below this the robot answers without turning. Not yet tuned on hardware. |
| `--turn-speed` | `60` | Deg/s of the simulated turn. |

Each wake prints an `interaction.wake` event (fields as in the interface spec). `doa_confidence` is how much the
direction readings from the last 1.5 s agree, scaled down when there are fewer than 3. It is a heuristic, not a
probability. Run `python -m unittest discover -s tests` from `voice/` to test this without hardware.

Device list: `python -m sounddevice`. On Windows the first run asks for microphone permission — allow it, or the
mic records silence (Settings → Privacy & security → Microphone).

## Testing

**1. LLM only, no mic** — fastest way to check prompt/schema changes:
```
python voice/command_parser.py "go to the left table and get the throne"
python voice/command_parser.py          # interactive, empty line quits
```

**2. Wake word only:** `python voice/wake_test.py --speaker default`

**3. Full pipeline:** `python voice/voice_command.py --speaker default`, then go through:

| Say (after waking) | Expected |
|---|---|
| Go to the left table and bring me the pen. | go_to_table(left), pick_up(pen), bring_to_user() |
| Get the phone from the middle table. | middle / phone (ASR sometimes hears "throne"; the LLM should still give phone) |
| Pick up the book on the right table. | right / book |
| What's the weather today? | understood=False |
| Go to the back table. | understood=False, asks which table |
| Stop! | stop() instantly, no LLM call |
| (nothing for 5 s) | "No command heard", back to waiting for the wake word |

Each command is saved to `voice/recordings/` — listen to it to tell a recording problem from a recognition problem.

## Known issues

- **False / missed wakes.** Threshold 0.35 cuts false wakes, but mumbled real wake words (scores ~0.27–0.33) are
  then missed. `MilkDragon` has fired on "Hey 奶龙". Tuning the threshold only goes so far; retraining the wake
  models with more negative samples is the real fix.
- **Gemini free tier latency** is 1.5–3 s normally, sometimes ~15 s (connection stalls, retried after 6 s) or 503
  "high demand" on the larger Flash models. A proxy helps from mainland China.
- **ASR is English only.** Chinese commands come out empty.
- **Two sentences with a short pause** can end up in one recording (silence threshold 0.8 s, `END_SILENCE`).
- **`--audio-source xvf` has not been run with real audio on Linux.** It was tested on Linux with simulated hardware,
  and with the real reSpeaker on Windows through a temporary bridge to the server's denoiser, tracker and HTTP code.
  WSL is not a usable test bench: USB audio through `usbipd` arrives at half speed, even with plain `arecord`.
- **"Stop" was once heard as "Yeah."** in a noisy lab, so it didn't trigger the instant stop. Cause not confirmed. Keep
  a physical emergency stop once the base can move.

## Plan format (interface for other modules)

`command_parser.parse_command(text)` returns a `CommandPlan`:

```json
{
  "understood": true,
  "steps": [
    {"action": "go_to_table", "table": "left", "object": ""},
    {"action": "pick_up", "table": "left", "object": "pen"},
    {"action": "bring_to_user", "table": "none", "object": ""}
  ],
  "reply": "Going to the left table to get the pen."
}
```

- `action`: `go_to_table` | `pick_up` | `bring_to_user` | `stop`
- `table`: `left` | `middle` | `right` | `none`
- `object`: free text (no fixed object list yet)
- `reply`: short sentence for the robot to say

`stop`/`halt`/`freeze`/`emergency` anywhere in the sentence returns a single `stop` step without calling the LLM.

To add or change actions, edit `ACTIONS`, `Step`, `PLAN_SCHEMA` and the action list in `SYSTEM_PROMPT` together in
`command_parser.py`.

## Next steps

- [ ] **Hand the plan to the robot.** `dispatch()` in `command_parser.py` only prints. Waiting on the other groups to
      decide the interface (ROS2 topic, e.g. `/voice/plan`, or HTTP to `webctl`); then replace `dispatch()`.
      Navigation (`go_to_table`) and vision + arm (`pick_up`) are needed behind it.
- [ ] **Chatbot.** Non-task speech currently returns `understood=False`. Plan: answer it conversationally and speak
      the reply (and the plan's `reply`) with offline TTS (sherpa-onnx). Needs a persona / prompt.
- [ ] **Connect the base.** Replace `SimulatedTurn` and publish the printed wake event on the ROS topic once
      `xlerobot_interfaces` exists. Not started and no owner yet. Notes from reading the `ros2_inference` branch (not run):
      - Suggested shape: `SimulatedTurn` → action client → an `orient_to_user` node → `/cmd_vel` → `omni_drive`. The
        interface spec (section 2.6, `OrientToUser.action`) says the voice module doesn't publish `/cmd_vel` itself.
      - `omni_drive` stops after 0.5 s without a command, and `enable_hardware` defaults to false, so a dry run can
        check `/wheel_speeds` without moving anything.
      - Speed: raw 2500 (launch default cap) is about 88 deg/s. The node's own default of raw 100 is only 3.5 deg/s.
      - Yaw feedback: wheels have no odometry. Options are `/oak/imu/data_filtered` and RTAB-Map's `/odom`.
      - No `twist_mux` yet, so keyboard teleop and a turn would fight over `/cmd_vel`.
      - The `ros2` branches have unrelated git history to this one, so check them out separately.
      - On the robot: calibrate the mic's front (`POST /api/orientation`) and check left/right (`--doa-sign`).
- [ ] **Switch the default LLM to DeepSeek** once there's a key (`--llm` default in both scripts + `provider` in
      `command_parser.py`).
- [ ] Fix the object list when the hardware tasks are decided, and put it in `SYSTEM_PROMPT`.
- [ ] Run on the Jetson: the code is cross-platform, but Linux device names and the reSpeaker output need checking.
