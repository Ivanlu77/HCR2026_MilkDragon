# Task manager (first version)

Runs the interaction on one Windows PC with the robot's USB plugged in, without ROS:

```
wake word ──> answer + turn towards the user (at the same time) ──> beep ──> command ──> plan
                    │ base: odometry/                                         │
                    └ direction: sound_localization/ via xvf_windows.py       └ printed; navigation and arm not connected
```

| File | Purpose |
|---|---|
| `task_manager.py` | Entry point: `run`, `calibrate`, `turn-test`. Task states and the JSON log. |
| `base_turn.py` | Turns the base in place by a relative angle, closed-loop on the odometry heading. |
| `direction_calibration.py` | Lines up the mic's 0 deg and left/right with the base's turns. |
| `xvf_windows.py` | sound_localization's server on Windows: sounddevice audio, in-process USB direction. |

## Setup (once per PC)

1. `pip install -r voice/requirements.txt` and `python voice/download_models.py` (see `voice/README.md`).
2. `pip install pyserial libusb-package`.
3. **Stop the base's floor mouse moving your cursor.** It is an HP mouse, USB ID `03F0 094A`. Open
   [Zadig](https://zadig.akeo.ie/), tick *Options → List All Devices*, pick the entry whose USB ID is
   `03F0 094A` (not your own mouse), choose **WinUSB** and *Replace Driver*. Windows then no longer treats it as a
   mouse; `odometry/mouse_usb.py` can still read it. To undo, uninstall the device in Device Manager (tick *delete
   the driver*) and plug it in again. Do not change the reSpeaker's driver: its direction is read as it is.

The base adapter is found by its USB serial number (`58CD176774`), so its COM number does not matter. On this PC it
is COM4, not the COM5 that `odometry/base.py` assumes; `--port` overrides.

## Use, in this order

```
python task_manager/task_manager.py turn-test 30      # wheels off the floor first
python task_manager/task_manager.py turn-test -- -30
python task_manager/task_manager.py calibrate
python task_manager/task_manager.py run --speaker default
```

- **turn-test** turns by the given angle and prints the measured turn. Positive must turn the robot **left**
  (counter-clockwise seen from above). If it turns the wrong way, stop: the base's yaw sign is wrong and nothing
  below will be right.
- **calibrate** asks you to speak three times: in front of the robot, after it turns left 90 deg, and after it turns
  back. It sets the mic's 0 deg to "in front" and works out whether the mic's angle runs the same way as the base's
  turns. The offset is saved by sound_localization (`orientation.json`), the sign in `direction_calibration.json`.
  It warns if the direction changed by much more or less than the turn, or if the last reading does not match the
  first.
- **run** is the full loop. It takes all of `voice/voice_command.py`'s options (for example `--no-llm`,
  `--speaker default`) and `--min-turn` (turns under 10 deg are skipped).

`--no-base` simulates the base for any of them. `--phone` also uses the phone compass from `odometry/` for heading;
without it heading comes from the wheel encoders. `--turn-rate` caps the turn speed (default 34 deg/s).

## Is it aligned? The log

Each `run` writes `task_manager/logs/<date>_<time>.jsonl`, one line per step: `wake` (with the full wake event),
`turn_start`, `turn_done` (requested and measured degrees, seconds), `listening`, `command` (text, plan), `stopped`.

The `command` line has `user_after_turn_deg`: where the user was while giving the command, measured after the turn.
If voice and turn are aligned it is close to 0. A consistent offset means the 0 deg calibration is off; an error that
grows with the turn angle means the sign or the base's turn is wrong. The terminal also prints it as `[align]`.

## Not done or not verified

- Only tested with a simulated base and the real microphone. The real base has not been turned by this code yet.
- Heading from the wheel encoders drifts with wheel slip, and odometry/README.md notes wheel 7 creeps.
- A plan is printed only. "Stop" stops the base, but the base is not moving at that point anyway.
- The ROS 2 branches (`ros2`, `ros2_inference`) have their own base stack with Nav2's Spin; this version does not
  use ROS.

Tests (no hardware): `cd task_manager && python -m unittest discover -s tests`
