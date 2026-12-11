# Voice module

Wake word → record one spoken command → English speech-to-text. On the robot
this loop runs inside the ROS node `voice_node`
(`mlkdrg_control/voice_node.py`), which turns what was heard into one of the
four tasks and hands it to the Task Manager.

| Stage | What | Runs |
|---|---|---|
| Wake word | openWakeWord, two custom models: `MilkDragon` ("Hi Milk Dragon") and `hey_nailong` ("Hey Nailong") | local |
| Recording | Silero VAD: from the beep until 0.8 s of silence (5 s without speech, or 10 s in all, ends it) | local |
| Speech-to-text | NVIDIA Parakeet TDT 0.6B v2 (English) via sherpa-onnx, about 0.1 s per command | local |
| Command → task | `mlkdrg_control/task_parser.py`: LLM, or keyword rules without one | API |

## On the robot: `voice_node`

Start it with the Task Manager: `./start.sh` (whole robot) or `--voice` in
the other modes; see [LAUNCH_INSTRUCTIONS.md](../../README.md#setup-and-run).
The services and states below are defined in
[INTERFACE_SPEC.md](../README.md#interfaces).

1. **Wake word.** Reported on `/interaction/wake` with the direction of the
   voice. If the Task Manager answers `NOT_STARTED` (nobody pressed Start in
   the console) the wake word is ignored: no answer, no beep, no recording.
   Otherwise the answer sound plays while the Task Manager turns the base to
   the voice; the beep comes when `/task/status` is no longer
   `TURNING_TO_USER`.
2. **Command.** Recorded from the end of the beep and transcribed.
3. **Meaning.** Decided by the node's `understand` parameter, which the
   console sets when Start is pressed:
   - `llm`: the LLM picks `FETCH_BOX`, `FETCH_TABLE`, `TURN_OFF_LIGHT` or
     `THROW_TRASH`, with the object for a fetch. Without an API key, or if
     the call fails, keyword rules decide (light / trash / box / table).
   - `manual`: the task is `manual_task` (with `manual_object`) whatever was
     said, even after silence. The LLM is not called.
4. **Result.** A task goes to `/task/submit`. Not understood while
   `LISTENING`: the robot asks and listens again. Nothing heard:
   `LISTEN_END` on `/task/control`.

Always from the words, never from the LLM: "stop", "halt", "freeze",
"emergency" or "cancel" send `CANCEL`; while the robot waits at the tray
(`WAIT_LOAD` / `WAIT_TAKE`), "done", "ok", "thanks" and the like send
`CONFIRM`.

The console's log and the terminal show each step (`Wake word ...`,
`Heard: ...`, `Understood as: ... [by llm|rules|manual]`, `Result: ...`).
Files: `~/.ros/mlkdrg_voice_logs/<time>.jsonl` (everything) and
`commands.log` there (one line per command, with the LLM's time).

| Parameter | Default | Meaning |
|---|---|---|
| `understand` | `llm` | `llm` or `manual`; can be set while running |
| `manual_task`, `manual_object` | empty | The task (and fetch object) used with `manual` |
| `llm` | `gemini` | `gemini`, `deepseek` or `openai` (launch argument `llm:=`) |
| `use_llm` | `true` | `false`: keyword rules only |
| `mic_service` | `inprocess` | `inprocess`: start the microphone server here, with direction. `external`: use the one at `xvf_url`. `none`: plain microphone, no direction, no turn |
| `xvf_url` | `http://127.0.0.1:8765` | Where the microphone server is |
| `mic`, `speaker` | reSpeaker | Device index or name substring; `speaker:=default` is the system speaker |
| `threshold` | `0.35` | Wake word score needed. Higher: fewer false wakes, more missed ones |
| `min_doa_confidence` | `0.5` | Below this the direction is not used and the robot does not turn |
| `min_doa_energy` | see `direction_calibration.py` | Sound energy below which direction readings are ignored |
| `doa_sign` | `0` | `1` / `-1` forces the left/right sign; `0` uses the calibration |
| `turn_wait_s` | `25.0` | Longest wait for the turn before the beep |
| `save_recordings` | `true` | Keep each command in `voice/recordings/` |
| `log_dir` | `~/.ros/mlkdrg_voice_logs` | Where the logs go |

**Direction calibration.** The microphone's angle must be lined up with the
base once per mounting. With `task_manager.launch.py` running, motors
enabled and *without* `voice:=true`:

```bash
ros2 run mlkdrg_control direction_calibrate                        # clap when told
ros2 run mlkdrg_control direction_calibrate --ros-args -p mode:=follow   # check: it turns to each clap
```

The result is saved in `~/.ros/mlkdrg_direction_calibration.json` and used
by `voice_node` from then on. The microphone server and its HTTP API are
described in [sound_localization/README.md](../sound_localization/README.md).

## Files

| File | Purpose |
|---|---|
| `voice_command.py` | The loop: wake word, answer, beep, recording, transcription. `voice_node` calls its `run()` |
| `wake_response.py`, `xvf_client.py` | Timing of the answer and turn; audio and direction from the microphone server |
| `wake_test.py` | Wake word only. Also holds the shared audio helpers |
| `command_parser.py` | LLM providers. Its table-and-steps plan is only used when the loop runs by itself |
| `download_models.py` | Downloads the VAD and ASR models into `voice/models/` (about 650 MB, not in git) |
| `MilkDragon.onnx`, `hey_nailong.onnx` | Wake word models |
| `sounds/<model>.wav` | Played when that wake word is heard (16-bit PCM). Missing: a beep |

## Setup (once per machine)

In the workspace venv ([setup guide](../../README.md#setup-and-run)):

```bash
sudo apt install libportaudio2
pip install -r voice/requirements.txt
python voice/download_models.py
```

For the reSpeaker's direction without sudo, install
`config/99-mlkdrg-respeaker.rules` (see the root setup guide) and replug the microphone.

The LLM needs an API key in the environment. `start.sh` loads a `.env` file
from the workspace root; never commit keys.

| `llm` | Variable | Default model |
|---|---|---|
| `gemini` | `GEMINI_API_KEY` | `gemini-3.5-flash-lite` (free tier: https://aistudio.google.com/apikey) |
| `deepseek` | `DEEPSEEK_API_KEY` | `deepseek-chat` |
| `openai` | `OPENAI_API_KEY` | `gpt-4.1-mini` |

`LLM_MODEL=...` overrides the model.

## Testing without ROS

From the repository root, with the venv active:

```bash
python -m sounddevice                              # list audio devices
python voice/wake_test.py --speaker default        # wake word only
python voice/voice_command.py --speaker default --no-llm   # wake, beep, transcript
(cd voice && python -m unittest discover -s tests)   # no hardware needed
```

Say "Hi Milk Dragon", wait for the answer and the beep, then speak; the
microphone is ignored until the beep ends. Each command is saved in
`voice/recordings/` (git-ignored): listen to it to tell a recording problem
from a recognition problem. `--audio-source xvf` takes audio and direction
from a running `sound_localization/server.py` instead of the local
microphone. Without `--no-llm` the standalone loop prints an older
table-and-steps plan from `command_parser.py`; the robot does not use it.

The task parser is in `mlkdrg_control/task_parser.py`; unit-test suites are omitted.

## Known issues

- **False and missed wakes.** At threshold 0.35 mumbled wake words (scores
  0.27–0.33) are missed, and `MilkDragon` has fired on "Hey Nailong". Retraining
  the wake models with more negative samples is the real fix.
- **LLM latency.** Gemini's free tier takes 1.5–3 s, sometimes about 15 s
  (calls time out after 6 s and are retried), or answers 503. Keyword rules
  take over when it fails.
- **English only.** Chinese commands come out empty.
- **Two sentences with a short pause** can end up in one recording.
- **"Stop" was once heard as "Yeah."** in a noisy lab and did not cancel.
  Keep a physical emergency stop within reach.
