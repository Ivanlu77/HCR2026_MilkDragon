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

## Requirements

- Python in the `lerobot` conda env (lerobot 0.4.x, `scservo_sdk`, `pyserial`).

```bash
conda activate lerobot
```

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

## Base odometry + teleop — from a Windows PC

See `odometry/` — keyboard driving of the omni base with a live map in metres, using an
optical mouse under the chassis for translation and a phone (Android app included) as a
compass for absolute heading, plus a tape-measure calibration routine and one-key return
to home.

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
