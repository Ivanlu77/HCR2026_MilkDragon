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
| SO-101 follower | `58CD176748` | 1–6 | STS3215 | ~12 V | position |
| SO-101 leader | `5A46084459` | 1–6 | STS3215 | ~5 V | read-only during teleop |
| SO-100 follower | `5AE6085963` | 1–8 | STS3215 | ~12 V | position |
| SO-100 leader | `58FA092587` | 1–8 | STS3215 | ~5 V | read-only during teleop |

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

The mixed-arm scripts pair the SO-101 leader/follower with the SO-100
leader/follower. The SO-101 contributes six motor actions. The SO-100 hardware
connected here answers on motor IDs 1–8, so the project-owned
`commands/mixed_so.py` device type records all eight (ID 8 is treated as the
gripper), for a combined 14-value action. Dataset keys use `left_` for SO-100
and `right_` for SO-101; camera keys are `left_wrist`, `right_wrist`, and `head`.

```bash
./commands/teleop_vision_dual.sh
./commands/record_dual.sh your_name/two_arm_dataset "Pick and place the vial"
```

Calibrate each arm separately from the project root. Run one command, finish
its prompts, then run the next. These commands use the calibration IDs in the
dual scripts:

```bash
lerobot/.venv/bin/python -m commands.calibrate_arm so100-leader
lerobot/.venv/bin/python -m commands.calibrate_arm so100-follower
lerobot/.venv/bin/python -m commands.calibrate_arm so101-leader
lerobot/.venv/bin/python -m commands.calibrate_arm so101-follower
```

If an arm already has a calibration file and you want to recalibrate it, type
`c` at LeRobot's prompt. The helper closes the selected motor bus when the
calibration ends or is interrupted. Calibration asks you to sweep every motor:
eight on SO-100 and six on SO-101, including `wrist_roll` on both arms. Move
`wrist_roll` through its full intended travel; it no longer receives the
automatic full-encoder range during calibration.

The dual recorder creates a new local dataset under `data/` or resumes one
at the same path. It does not upload. Both wrist cameras report the same USB
serial, so the scripts select them by USB port path: keep the USB cabling in
the same ports, or set `SO101_WRIST_CAMERA` and `SO100_WRIST_CAMERA` to the
new camera paths. The OAK-D supplies `head` video. Run
`DRY_RUN=1 ./commands/record_dual.sh your_name/two_arm_dataset` to inspect
the LeRobot command without connecting to the arms or cameras. You can set
`SO100_MOTOR_IDS` to an ordered eight-ID list (seven joints, then gripper) if
the SO-100 motor IDs change. A saved calibration with different IDs is rejected;
set new `MIXED_FOLLOWER_ID` and `MIXED_LEADER_ID` values to calibrate a new map.
Calibration prompts may appear on first use because the corrected left/right
layout uses new calibration IDs.

The original `commands/record.sh` and `commands/teleop_vision.sh` remain the
SO-101-only path. Their default wrist camera now uses the SO-101 USB port path
to avoid selecting the SO-100 wrist camera through the duplicate EMEET serial.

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
