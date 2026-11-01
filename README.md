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
| Base  | `58CD176774`       | 7, 8, 9   | STS3215 | ~12 V           | velocity (wheel) |
| Arm   | `58CD176748`       | 1 – 6     | STS3215 | ~12 V           | position         |
| (spare) | `5AE6085963`     | —         | —       | —               | no servos seen   |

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

## Windows policy inference (single SO-101 follower)

See [local_inference_windows/README.md](local_inference_windows/README.md) for the
Windows ROS2 inference node and the Linux robot bridge interface.

## Safety notes

- Ensure the base is on the floor (or wheels clear) and the arm has clearance
  before running any move script.
- Moves are deliberately small; raise `DELTA` / speed only when you know the pose
  is safe.
- Every move script disables torque on exit, so the robot goes limp when done —
  support the arm if it would fall under gravity.
