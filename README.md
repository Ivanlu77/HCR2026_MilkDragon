# Jetson Motor Control (LeKiwi / XLeRobot, Feetech STS3215)

Minimal, safety-first scripts to talk to the Feetech STS3215 serial-bus servos
(arm + mobile base) on a Jetson Orin Nano running
[lerobot](https://github.com/huggingface/lerobot).

All scripts default to **read-only** behaviour where possible, always finish by
**stopping motion and disabling torque**, and keep moves small and bounded.

## Hardware map

Each Feetech USB bus adapter is a CH340 (`1a86:55d3`). Port numbers (`/dev/ttyACMx`)
can change between boots, so identify a bus by its **stable serial number** under
`/dev/serial/by-id/`.

| Bus   | Adapter serial     | Motor IDs | Model   | Typical voltage | Mode             |
|-------|--------------------|-----------|---------|-----------------|------------------|
| Base | `58CD176774` | 7, 8, 9 | STS3215 | ~12 V | velocity (wheel) |
| SO101 `follower_arm_right` | `58CD176748` | 1–6 | STS3215 | ~12 V | position |
| SO101 `leader_arm_right` | `5A46084459` | 1–6 | STS3215 | ~5 V | read-only during teleop |
| SO101 `follower_arm_left` | `5AE6085963` | 1–6 | STS3215 | ~12 V | position |
| SO101 `leader_arm_left` | `58FA092587` | 1–6 | STS3215 | ~5 V | read-only during teleop |

> STS3215 operating voltage is **6–12.6 V**. At ~5 V the servos will answer pings
> and report position but **cannot drive the motor** (they brown out and drop off
> the bus the moment torque is enabled). Give the bus a proper 7.4 V / 12 V supply.

## Data collection setup (Jetson/Linux)

Install Git and Python 3.12 with `venv`, then clone this project and LeRobot.
The recording scripts expect the LeRobot checkout and its virtual environment at
`lerobot/.venv` inside this project. The commit below matches the LeRobot version
used with these scripts.

```bash
git clone https://github.com/Ivanlu77/HCR2026_MilkDragon.git
cd HCR2026_MilkDragon
git clone https://github.com/huggingface/lerobot.git
cd lerobot
git checkout d3793b7e
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[core_scripts,feetech,pyzmq-dep]" "depthai>=3,<4"
cd ..
```

This installs LeRobot's recording tools and Feetech motor support, plus ZeroMQ
and DepthAI for the OAK-D head camera. The wrist camera uses OpenCV, which LeRobot
installs. For robot assembly and calibration, see the
[XLeRobot guide](https://xlerobot.readthedocs.io/en/latest/).

Before recording, connect and calibrate the SO-101 leader and follower arms,
the OAK-D head camera, and the USB wrist camera. Check the serial ports with
`ls -l /dev/serial/by-id/` and the wrist camera with `ls -l /dev/v4l/by-id/`.
Update the device paths in `commands/record.sh` if they differ from your setup.
Then, from this project's root, run:

```bash
./commands/record.sh your_name/my_dataset
```

Recordings are saved under `data/your_name/my_dataset/`; the script does not
upload them. To use a different wrist camera device path, run for example:

```bash
WRIST_CAMERA=/dev/video2 ./commands/record.sh your_name/my_dataset
```

### Two-arm data collection

The dual-arm scripts pair two identical SO101 leader/follower sets. Each arm
has five joints and one gripper, using motor IDs 1–6 (gripper ID 6), for a
combined 12-value action. The original follower is `follower_arm_right` and
the replacement is `follower_arm_left`; their leaders are `leader_arm_right`
and `leader_arm_left`. Dataset keys use `left_` and `right_`; camera keys are
`left_wrist`, `right_wrist`, and `head`. The project-owned
`commands/mixed_so.py` retains its module and registered device type names
for the existing launch scripts, with six-motor SO101 implementations on both sides.
The left USB adapter paths are retained: verify them if adapters changed with the arm.

```bash
./commands/teleop_vision_dual.sh
./commands/record_dual.sh your_name/two_arm_dataset "Pick and place the vial"
```

Calibrate each arm separately from the project root. Run one command, finish
its prompts, then run the next. These commands use the calibration IDs in the
dual scripts:

```bash
lerobot/.venv/bin/python -m commands.calibrate_arm follower-left
lerobot/.venv/bin/python -m commands.calibrate_arm follower-right
lerobot/.venv/bin/python -m commands.calibrate_arm leader-left
lerobot/.venv/bin/python -m commands.calibrate_arm leader-right
```

All four calibration files live in the repository at
`extra_dependnecies/calibration/` (the same files as the inference branch).
Every record, teleop, inference and GUI script sets `HF_LEROBOT_CALIBRATION`
to that folder, so `~/.cache/huggingface/lerobot/calibration` is no longer
used. `calibrate_arm` writes there too: commit the changed files afterwards,
and copy them to the inference branch so both use the same calibration.

If an arm already has a calibration file and you want to recalibrate it, type
`c` at LeRobot's prompt. The helper closes the selected motor bus when the
calibration ends or is interrupted. Calibration asks you to sweep every motor:
six on each SO101, including `wrist_roll` on both arms. Move
`wrist_roll` through its full intended travel; it no longer receives the
automatic full-encoder range during calibration.

The dual recorder creates a new local dataset under `data/` or resumes one
at the same path. It does not upload. Both wrist cameras report the same USB
serial, so the scripts select them by USB port path: keep the USB cabling in
the same ports, or set `RIGHT_WRIST_CAMERA` and `LEFT_WRIST_CAMERA` to the
new camera paths. The OAK-D supplies `head` video. Run
`DRY_RUN=1 ./commands/record_dual.sh your_name/two_arm_dataset` to inspect
the LeRobot command without connecting to the arms or cameras. Use a fresh
dataset name for this 12-action layout; previous 14-action datasets are
incompatible. The default dataset is now `jay/recording_dual_so101`.
A saved calibration with different motor names or IDs is rejected. Calibrate
the replacement arm before use; the new IDs also require calibration for the
other arms. `FOLLOWER_ID` (default `follower_arm`) and `LEADER_ID` (default
`leader_arm`) set the dual rig's calibration ID prefixes; use the same values
for calibration, recording, teleoperation, and the GUI.

The original `commands/record.sh`, `commands/teleop.sh`, and
`commands/teleop_vision.sh` use the right SO101 only, with calibration IDs
`follower_arm_right` and `leader_arm_right`. `infer_so101.sh` also uses
`follower_arm_right`. Their wrist camera uses the right USB port path to
avoid selecting the left wrist camera through the duplicate EMEET serial.

The motor test scripts below use an older LeRobot 0.4.x conda environment with
`scservo_sdk` and `pyserial`. Activate it with `conda activate lerobot` when
running those scripts.

## Scripts

### `scan_servos.py` — read-only bus scan
Pings IDs and prints model / position / voltage / temperature. Nothing moves.

```bash
python scan_servos.py /dev/ttyACM1          # scan a bus
```

### `move_motor.py` — gently move ONE motor, then stop + disable torque
Velocity-mode motors (wheels) spin briefly then stop; position-mode motors (arm
joints) move by a small relative delta and return.

```bash
python move_motor.py <ID> <PORT> [DELTA]
python move_motor.py 7 /dev/ttyACM1         # nudge base wheel 7
python move_motor.py 6 /dev/ttyACM2 250     # arm joint 6, +250 ticks (~22 deg) and back
```

### `move_joints.py` — move several arm joints one at a time
Holds the whole arm (torque on all 6), then moves each listed joint by a small
delta and returns it, finally disabling all torque.

```bash
python move_joints.py <PORT> <ID,ID,...> [DELTA]
python move_joints.py /dev/ttyACM2 1,2,3,4,5 150
```

### `motor_position_gui.py` — calibrated follower-arm position control

Open the desktop GUI from a graphical session on the Jetson:

```bash
lerobot/.venv/bin/python motor_position_gui.py
```

Select `follower_arm_right` or `follower_arm_left` and a named motor, then click **Connect**.
The GUI loads the arm's saved calibration from LeRobot's default calibration
directory (`robots/so_follower/follower_arm_{left,right}.json` below
`HF_LEROBOT_CALIBRATION`). If `FOLLOWER_ID` was set for calibration, set it
to the same value before starting the GUI. A missing or mismatched calibration
prevents connection. The serial port defaults to the bus's stable
`/dev/serial/by-id/` path and can be edited before connecting.

**Refresh** shows the present position and stored goal in calibrated degrees
(and raw ticks), plus the operating mode and torque state. The gripper follows
LeRobot's 0–100% convention instead of degrees. **Enable torque (verified)**
first writes the present position as the goal and checks that the servo stored
it. Set an angle or gripper percentage with the slider or number field and click
**Move to target**. Targets must stay within the saved calibration range and
within 500 raw ticks of the current position. Click **Disable torque** when
finished; disconnecting or closing the window also disables torque if this GUI
enabled it. The arm may become limp when torque is off.

This GUI controls position-mode follower joints only. The base wheels use velocity
commands and are not offered here. It uses the installed LeRobot 0.6.x
`SerialMotorsBus`; the older move scripts above use a separate LeRobot 0.4.x
environment.

## Leader arm (teleoperation) — from a Windows PC

A leader arm is moved by hand, so its torque stays off and it is only ever
*read*. It runs happily on ~5 V (logic/encoders only); the 6–12 V supply is
needed by the follower arm, which has to produce torque.

These two scripts talk to a Feetech bus over a plain COM port and implement
just enough of the protocol with `pyserial`, so no vendor SDK is required:

```bash
python scan_servos_win.py COM4 20     # read-only scan: ids, position, volts, temp
python live_leader.py COM4 12         # stream joint positions for 12s while you move it
```

## Web control app

See `webctl/` — a FastAPI server plus browser UI with logins and roles, a
single-driver control lock, an E-stop, dead-man base driving and arm joint
sliders. Start it on the Jetson with `bash webctl/run.sh` (listens on :8000).

## Safety notes

- Ensure the base is on the floor (or wheels clear) and the arm has clearance
  before running any move script.
- Moves are deliberately small; raise `DELTA` / speed only when you know the pose
  is safe.
- Every move script disables torque on exit, so the robot goes limp when done —
  support the arm if it would fall under gravity.
