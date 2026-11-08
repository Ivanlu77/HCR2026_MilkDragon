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

The Windows PC runs the fine-tuned π₀.₅ model (`Pi05_rtc`) and sends timed joint
targets to the Jetson's `so101_bridge` (branch `ros2_inference`, package
`mlkdrg_control`) over ROS 2 on Ethernet. Real-time chunking (RTC) is on by
default: the model's next chunk is conditioned on the actions the arm executes
while it is being computed, so chunks join without jumps. Protocol details are
in [local_inference_windows/README.md](local_inference_windows/README.md)
(Chinese) and the `ros2_inference` branch README, section *Real-time chunking*.

### Setup, step by step

Both computers use `ROS_DOMAIN_ID=10` and ROS 2 Jazzy's default RMW
(`rmw_fastrtps_cpp`).

**1. Network.** Connect the PCs by Ethernet with static addresses, e.g. Jetson
`192.168.50.1/24` and Windows `192.168.50.2/24` (no gateway). Mark the Windows
Ethernet network *Private* and allow the ROS 2 Python executable (or UDP ports
7400–7600) through Windows Defender Firewall. `ping` both ways. If discovery
fails, temporarily disable Wi-Fi/VPN on Windows.

**2. ROS 2 Jazzy on Windows.** Install the pixi-based Jazzy binary, e.g. under
`D:\Programs\ros2\jazzy`. Load it in **every** PowerShell used below
(same as [local_inference_windows/ros2_env.txt](local_inference_windows/ros2_env.txt)):

```powershell
cd D:\Programs\ros2\jazzy
pixi shell
. D:\Programs\ros2\jazzy\local_setup.ps1
$env:ROS_DOMAIN_ID = "10"
```

**3. Python packages, in that same shell.** One Python must import ROS 2, CUDA
PyTorch and LeRobot. LeRobot needs Python ≥ 3.12 (`python --version`). Pick the
PyTorch CUDA build for your GPU (RTX 50-series needs CUDA 12.8 or newer):

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
git clone https://github.com/huggingface/lerobot.git D:\src\lerobot
cd D:\src\lerobot
git checkout dd5313e305ff7aaa5b6c7b4769d1b26650ce250b
python -m pip install -e ".[pi]"
```

Use exactly this LeRobot commit (the one on the Jetson). Older commits such as
`d3793b7e`, used for data collection above, cannot load the RTC checkpoint.

**4. This repository.**

```powershell
git clone --branch Local_Inference_Windows `
  https://github.com/Ivanlu77/HCR2026_MilkDragon.git D:\src\HCR2026_MilkDragon_Inference
cd D:\src\HCR2026_MilkDragon_Inference
python -c "import torch, lerobot, rclpy, sensor_msgs, trajectory_msgs; print(torch.cuda.is_available())"
python -m unittest discover -s local_inference_windows/tests -v
```

The import check must print `True`.

**5. Model.** Copy the whole `models/Pi05_rtc` folder (~9.4 GB) from the Jetson
(`HCR_ws/src/HCR2026_MilkDragon/models/Pi05_rtc`) to e.g. `D:\models\Pi05_rtc`,
by USB drive or `scp`. It must contain `config.json`, `model.safetensors`,
`policy_preprocessor.json`, `policy_postprocessor.json`, their two
`*_processor.safetensors` files, and the `tokenizer\` subfolder; the server
refuses to start without `tokenizer\`. The checkpoint has 12-dim state/action
(six joints + six zero-padding slots); the server pads and crops automatically.
`--task` must be exactly a task string of the training dataset
(`meta/tasks.parquet` of `Lerobot_1028_12_dim`, which has two tasks).

**6. ROS link test** (optional, recommended first time). On the Jetson run
`scripts/ros2_link_test.py` from the `ros2_inference` branch; on Windows run
`python test/link_test.py` and confirm messages arrive.

**7. Start the Jetson bridge first, in dry run** (motor writes disabled):

```bash
source /home/jay/HCR_ws/use_lerobot_ros.bash
ros2 launch mlkdrg_control so101_bridge.launch.py use_arm:=true enable_hardware:=false
```

**8. Check the observations on Windows.** Each should be about 30 Hz:

```powershell
ros2 topic hz /so101/head/image/compressed
ros2 topic hz /so101/wrist/image/compressed
ros2 topic hz /so101/joint_states
ros2 topic hz /so101/policy_cursor
```

**9. Start the server.**

```powershell
cd D:\src\HCR2026_MilkDragon_Inference
python -m local_inference_windows.server `
  --checkpoint D:\models\Pi05_rtc `
  --task "<exact training task text>" `
  --device cuda --infer-hz 3 --control-hz 30
```

It runs three warm-up inferences, logs their times, and prints
`Ready: trained RTC, max delay 15, 40 points at 30.0 Hz`. If it warns that
inference is longer than the trained RTC delay, chunks will be rejected:
inference plus network must stay under ~500 ms. If loading needs Hugging Face
access for PaliGemma files, run `hf auth login` with an account that accepted
the PaliGemma license (never put the token in code). Once cached, you may set
`$env:HF_HUB_OFFLINE = "1"`.

**10. Verify on the Jetson.** The bridge logs `DRY RUN: received 40 points (rtc
delay=N, starting at M)` for each accepted chunk; after the first (`delay=0`)
the delay should be non-zero. `Rejected RTC trajectory` warnings mean chunks
arrive too late or out of sequence. If the server logs that
`/so101/policy_cursor` is missing, the Jetson bridge is out of date.

**11. Enable motion** only after the dry-run targets look right, with a
physical power cutoff at hand:

```bash
ros2 launch mlkdrg_control so101_bridge.launch.py \
  use_arm:=true enable_hardware:=true max_step:=2.0 max_speed:=60.0
```

Stopping the server makes the arm hold within 0.6 s. Latch an emergency hold
with `ros2 topic pub --once /so101/estop std_msgs/msg/Bool '{data: true}'`.
`--no-rtc --chunk-steps 15` selects the old unconditioned contract.

## Safety notes

- Ensure the base is on the floor (or wheels clear) and the arm has clearance
  before running any move script.
- Moves are deliberately small; raise `DELTA` / speed only when you know the pose
  is safe.
- Every move script disables torque on exit, so the robot goes limp when done —
  support the arm if it would fall under gravity.
