# HCR2026 MilkDragon

ROS 2 software for the MilkDragon home robot: a three-wheel omni base with an
OAK-D camera, a reSpeaker microphone array, an SO-101 arm and a tray on its
back. The user calls the robot by voice and it does one of four tasks:

| Task | What the robot does |
|---|---|
| `FETCH_BOX` | Takes an object out of the box and brings it to the user |
| `FETCH_TABLE` | Takes an object from the table and brings it to the user |
| `TURN_OFF_LIGHT` | Drives to the light switch and turns the light off |
| `THROW_TRASH` | Collects rubbish from the user and drops it in the bin |

Platform: Ubuntu 24.04, ROS 2 Jazzy, Python 3.12.

For head-camera training photos with a desktop GUI and chassis controls,
see [the capture GUI guide](docs/CAPTURE_GUI.md).
Imported ZX1 annotations and new captures can be combined with
[the training data workflow](docs/TRAINING_DATA.md).

## How a run goes

```text
Start (console)  ->  wake word  ->  turn to the voice  ->  listen
                 ->  understand (LLM, or the task chosen in the console)
                 ->  the task's own steps (drive, arm, hand-over)  ->  home
```

1. **Start** is pressed in the browser console. Until then a wake word does
   nothing (`wait_for_start:=false` removes this gate).
2. The user says the wake word. The base turns to where the voice came from.
3. After the beep the user says the command.
4. The command becomes one of the four tasks: understood by an LLM (keyword
   rules without an API key), or fixed to the task chosen in the console.
5. The Task Manager runs that task's steps through the navigation and arm
   modules, and returns the robot home.

## Install, step by step

From two bare computers to a running robot. Do part A on the laptop and
part B on the arm Jetson; part C joins them. Each step says how to check it
worked before going on.

| Computer | Runs | Needs |
|---|---|---|
| **Laptop** (main) | everything but the arms: base, navigation, voice, gaze, YOLO, Task Manager, console | Ubuntu 24.04, x86-64 |
| **Arm Jetson** | `arm_station` only: the two SO-101 arms, their wrist cameras, the ACT policies on the GPU | Jetson Orin, JetPack 7 (Ubuntu 24.04, CUDA 13) |

They talk over one Ethernet cable (laptop `192.168.50.1`, Jetson
`192.168.50.2`). Why it is split like this: [docs/ARM_JETSON.md](docs/ARM_JETSON.md).

You need access to two repositories:

- this one, branch `feature/arm-jetson-split`:
  `git@github.com:Ivanlu77/HCR2026_MilkDragon.git`
- the team's LeRobot fork, `https://github.com/Shad0wSAMA/lerobot`
  (only on the Jetson). It is upstream LeRobot plus the threshold gripper
  the arm models were trained with. Never use `pip install lerobot`: with
  upstream LeRobot the gripper barely opens.

`setup.sh` at the root of this repository does most of the work on both
machines. It is safe to run again at any time: it only does what is
missing, then lists what is still missing.

### A. The laptop

#### A1. ROS 2 Jazzy

Follow the official guide, "Ubuntu (deb packages)", desktop install:
<https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html>.

Check: `ls /opt/ros/jazzy/setup.bash` exists.

#### A2. Clone this repository

It must be in `~/HCR_ws/src/` (`setup.sh` refuses any other layout):

```bash
mkdir -p ~/HCR_ws/src
git clone -b feature/arm-jetson-split \
    git@github.com:Ivanlu77/HCR2026_MilkDragon.git ~/HCR_ws/src/HCR2026_MilkDragon
```

#### A3. Run setup.sh

```bash
~/HCR_ws/src/HCR2026_MilkDragon/setup.sh --all
```

It asks for your sudo password and takes a while (it downloads PyTorch and
the speech models). In order, it:

1. links `start.sh`, `start_mapping.sh`, `start_arm.sh` and
   `set_ros_domain_10.bash` into `~/HCR_ws` (links, not copies: a
   `git pull` updates them);
2. `--deps`: installs the apt packages and runs rosdep;
3. `--python`: creates `~/HCR_ws/venv` with the wheel servo SDK, voice,
   gaze, PyTorch and YOLO, and downloads their models;
4. `--link`: sets the Ethernet cable to `192.168.50.1`, the clock server
   for the Jetson (chrony), the udev rules for the OAK-D, the floor mouse
   and the microphone, your `dialout`/`plugdev` groups, and no suspend
   when the lid closes;
5. `--build`: builds the workspace.

The steps one by one, and what each command does: [docs/SETUP.md](docs/SETUP.md).

If the cable step cannot find the Ethernet port (a USB Ethernet adapter
must be plugged in), give its name: `ip link` lists them, then
`scripts/setup_link.sh main --ifname enx...`.

#### A4. Copy what is not in git

From a laptop that already runs the robot:

| What | Where it goes |
|---|---|
| The maps: one folder per map with `map.db` and `waypoints.yaml` | `~/HCR_ws/map_sets/<name>/` (`1` is used by default) |
| The API key for understanding commands (optional) | `~/HCR_ws/.env`, a line `GEMINI_API_KEY=...` |

```bash
scp -r <old-laptop>:HCR_ws/map_sets/1 ~/HCR_ws/map_sets/
```

No map yet? Build one: [docs/NAVIGATION.md](docs/NAVIGATION.md).

#### A5. Log out and in, replug the USB devices

The new groups and udev rules apply after a new login and a replug of the
OAK-D, the wheels' servo board, the floor mouse and the microphone.

#### A6. Check

```bash
~/HCR_ws/src/HCR2026_MilkDragon/setup.sh     # every line "ok"
~/HCR_ws/start.sh sim                        # nothing moves; the console opens
```

`setup.sh` names each missing piece and the command for it. The console is
<http://127.0.0.1:8090>.

### B. The arm Jetson

#### B1. JetPack 7 and ROS 2 Jazzy

Flash JetPack 7 (Ubuntu 24.04, CUDA 13). Install ROS 2 Jazzy with the same
official guide as A1; `ros-jazzy-ros-base` is enough (no desktop tools).
Connect the Jetson to Wi-Fi: it needs the internet for the steps below, and
Wi-Fi SSH is the safe way in while the cable is being set up.

Check: `ls /opt/ros/jazzy/setup.bash` exists, and `nvidia-smi` or
`tegrastats` shows the GPU.

#### B2. Clone this repository

Same command as A2, on the Jetson:

```bash
mkdir -p ~/HCR_ws/src
git clone -b feature/arm-jetson-split \
    git@github.com:Ivanlu77/HCR2026_MilkDragon.git ~/HCR_ws/src/HCR2026_MilkDragon
```

#### B3. Run setup.sh

On a Jetson it sets up the arm side by itself (`arm`):

```bash
~/HCR_ws/src/HCR2026_MilkDragon/setup.sh --all
```

1. links `start_arm.sh` and the others into `~/HCR_ws`;
2. `--deps`: the apt packages (`python3-zmq` and the like);
3. `--python`: LeRobot, in its own venv `~/venvs/lerobot`:
   - PyTorch for CUDA 13, first;
   - the LeRobot fork, cloned into `~/lerobot` and installed editable,
     keeping the CUDA PyTorch;
4. `--link`: the cable to `192.168.50.2`; the clock follows the laptop;
5. `--build`: builds `xlerobot_interfaces` and `arm_station` only.

What step 3 runs, if you want to do it by hand:

```bash
python3 -m venv ~/venvs/lerobot
~/venvs/lerobot/bin/pip install torch torchvision \
    --index-url https://download.pytorch.org/whl/cu130
git clone https://github.com/Shad0wSAMA/lerobot.git ~/lerobot
~/venvs/lerobot/bin/pip install -e "$HOME/lerobot[feetech,smolvla]" \
    -c <(~/venvs/lerobot/bin/pip freeze | grep -E '^torch')
```

Check LeRobot:

```bash
~/venvs/lerobot/bin/python -c "import torch; print(torch.cuda.is_available())"   # True
~/venvs/lerobot/bin/python -c "import lerobot; print(lerobot.__file__)"          # in ~/lerobot/src
```

#### B4. Copy the arm models

The checkpoints are not in git. Copy each model's `pretrained_model` folder
(`config.json`, `model.safetensors`, the processor files) from where they
were trained:

```text
~/HCR_ws/src/HCR2026_MilkDragon/checkpoints/light/
~/HCR_ws/src/HCR2026_MilkDragon/checkpoints/bin/
~/HCR_ws/src/HCR2026_MilkDragon/checkpoints/box/
```

Which model does which task: `models:` and `policies:` in
`config/arm_local.yaml`.

#### B5. Plug in the arms and check the ports

The two servo boards are found by serial number, in any USB port. The two
wrist cameras look the same to Linux, so they are found by USB port; keep
them in these ports of the Jetson's hub:

| Hub port | Device |
|---|---|
| 2.1 | left wrist camera |
| 2.3 | right wrist camera |
| 2.2, 2.4 | the two servo boards |

```bash
ls -l /dev/serial/by-id/ /dev/v4l/by-path/
```

compare with `left_port`, `right_port`, `left_wrist_camera`,
`right_wrist_camera` in `config/arm_local.yaml`. A different Jetson or hub:
unplug one camera at a time to tell left from right and change those lines.

The calibration of both arms is in this repository
(`extra_dependnecies/calibration/`) and is used from there: nothing to
copy.

#### B6. Check

```bash
~/HCR_ws/src/HCR2026_MilkDragon/setup.sh     # every line "ok" but "stow pose"
```

The stow pose is taught in C3, once both machines run.

### C. Join them and run

#### C1. The cable

Plug the cable between the laptop's Ethernet port (or USB adapter) and the
Jetson. Both addresses come up by themselves (A3 and B3 set them):

```bash
ping 192.168.50.2      # on the laptop
ping 192.168.50.1      # on the Jetson
```

The link should be 1000 Mbit/s: the console's **Jetson** page shows it. A
USB 2 adapter gives 100 Mbit/s, enough but with no margin.

#### C2. Start

On the Jetson:

```bash
~/HCR_ws/start_arm.sh
```

On the laptop:

```bash
~/HCR_ws/start.sh
```

The order does not matter; each waits for the other. Open the console
<http://127.0.0.1:8090>:

- **Jetson** page: the Jetson reports (CPU, GPU, temperatures, the cable);
- **Arm** page: both arms and both wrist cameras connected.

Stop either with Ctrl+C. When `start_arm.sh` stops, the arms go back to the
stow pose and their torque goes off: they must rest on their own.

#### C3. Teach the stow pose (once)

Put both arms by hand into their resting pose, then, on the Jetson in a
second terminal:

```bash
source ~/HCR_ws/set_ros_domain_10.bash && source ~/HCR_ws/install/setup.bash
ros2 run arm_station teach_stow --release
```

Once the arms are in the stow pose, `arm_station` loads every model onto
the GPU (about 20 s); the Jetson page lists them under "Models on the GPU".

#### C4. Start arm_station at boot (optional)

```bash
~/HCR_ws/src/HCR2026_MilkDragon/scripts/setup_link.sh arm --service
sudo systemctl start mlkdrg-arm
journalctl -u mlkdrg-arm -f          # its log
```

`scripts/mlkdrg-arm.service` is written for the user `milk-dragon`; on
another user, change `User=`, `HOME=` and the path in it first.

### Updating

On both machines:

```bash
git -C ~/HCR_ws/src/HCR2026_MilkDragon pull
```

`start.sh` and `start_arm.sh` rebuild what changed by themselves. On the
Jetson, LeRobot is updated with `git -C ~/lerobot pull` (editable install:
nothing to reinstall).

### When something is wrong

| Symptom | Cause, fix |
|---|---|
| `setup.sh`: "not in a folder named src" | The clone is somewhere else: clone it again as in A2 |
| The console page is blank | Reload it (Ctrl+F5); `start.sh` prints the error otherwise |
| Jetson page "never seen" | `start_arm.sh` not running, or the cable: C1 |
| Ping works, but no Jetson data | Both must use `ROS_DOMAIN_ID` 10 (`start.sh` and `start_arm.sh` set it; other terminals: `source ~/HCR_ws/set_ros_domain_10.bash`) |
| "waiting for the arms in the stow pose to preload" | Put the arms in the stow pose (Arm page, "Go to stow"), or teach it: C3 |
| A model "left out" on the Jetson page | It takes other cameras, joints or picture sizes than the others: all models must match |
| The gripper barely opens | LeRobot is not the fork: `start_arm.sh` warns so. Redo B3 |
| `calibration missing: ...follower_arm_left.json` | `extra_dependnecies/calibration/` is missing a file: `git pull`, or recalibrate (`docs/ARM_JETSON.md`) |
| A wrist camera "missing" | It is in another USB port: B5 |

### Everyday use

```bash
~/HCR_ws/start.sh sim                 # rehearse the task flow: nothing moves
~/HCR_ws/start.sh nomap --hw --voice  # wake word, turn and listen; no map needed
~/HCR_ws/start.sh                     # whole robot: MOTORS ENABLED
~/HCR_ws/start.sh --lan               # same, console open to the local network
```

The script sources ROS, rebuilds when needed, checks the hardware, launches
and opens the console at <http://127.0.0.1:8090>. See
[LAUNCH_INSTRUCTIONS.md](docs/LAUNCH_INSTRUCTIONS.md).

## Documentation

| Document | Read it to |
|---|---|
| [docs/SETUP.md](docs/SETUP.md) | Install everything on a new computer, each command explained |
| [docs/LAUNCH_INSTRUCTIONS.md](docs/LAUNCH_INSTRUCTIONS.md) | Start the robot, use the console, debug a task step by step |
| [docs/INTERFACE_SPEC.md](docs/INTERFACE_SPEC.md) | Look up the state machine and the ROS interfaces between modules |
| [docs/NAVIGATION.md](docs/NAVIGATION.md) | Calibrate odometry, build a map, set waypoints, navigate |
| [docs/ARM_JETSON.md](docs/ARM_JETSON.md) | The laptop (navigation, voice, tasks) and the arm Jetson (arms and policy) over Ethernet; or everything on one Jetson |
| [voice/README.md](voice/README.md) | Wake word, speech-to-text and direction calibration |
| [sound_localization/README.md](sound_localization/README.md) | The reSpeaker microphone server |
| [docs/GAZE.md](docs/GAZE.md) | Which table the user looks at while asking, and how the camera is shared |
| [docs/DATA_COLLECTION.md](docs/DATA_COLLECTION.md) | Record training data by hand or with DAgger, and copy it to the laptop |
| [docs/LESSONS_LEARNED.md](docs/LESSONS_LEARNED.md) | 踩过的坑：problems met so far, their causes and fixes |

## Architecture

```text
 reSpeaker ─► voice_node ──/interaction/wake, /task/submit, /task/control──┐
                                                                           ▼
 browser ◄─► debug_console ──parameters, /task/control──────────────► task_manager ──► /task/status
                                                                       │        │
                                              /navigation/move_to (MoveTo)    /manipulation/execute (ArmTask)
                                                                       ▼        ▼
                                                    move_to_server ─► Nav2    arm module
                                                           │
                               twist_mux ◄─ keyboard / turns / Nav2
                                   ▼
                              omni_drive ─► wheel servos
```

- **`task_manager`** owns the state machine. It never moves a motor itself:
  it sends goals to the navigation and arm modules and reacts to results.
- **`voice_node`** hears the wake word, measures its direction, records the
  command and submits the task.
- **`move_to_server`** turns the base in place and drives to named waypoints
  through Nav2. Localization is RTAB-Map on the OAK-D; odometry fuses the
  wheels, a floor-facing optical mouse, the OAK-D IMU and a phone compass.
- **`debug_console`** is the browser page, in eight workspaces: Run (one task
  from start to finish), Tasks (the flow with breakpoints), Map (map sets
  and waypoints), Manual (drive by hand, line up with an object, teach the
  arm), Arm (the arm Jetson's link, arms and policies), Jetson (the arm
  Jetson's CPU, memory, GPU, temperatures, power and models), Debug (one
  module at a time) and System (connections, launch settings, calibration
  tools, log). Its top bar has the CPU gauges and the two stop buttons.

## Repository layout

| Path | Content |
|---|---|
| `mlkdrg_control/` | The ROS nodes (Python) and the console page |
| `arm_station/` | Arm control and policy workers used by the local and remote arm modes |
| `extra_dependnecies/` | The two arms' calibration (LeRobot itself is the team's fork, cloned by `setup.sh`) |
| `xlerobot_interfaces/` | Message, service and action definitions |
| `launch/`, `config/`, `urdf/` | Launch files, parameters, udev rules, robot model |
| `setup.sh` | Sets up a fresh clone: links, packages, venvs, the cable, the build |
| `scripts/start.sh` | One-command start (`~/HCR_ws/start.sh` links to it) |
| `voice/`, `sound_localization/` | Voice loop and microphone server |
| `gaze/` | Head pose and eye gaze with the OAK-D (oakd-gaze, `git subtree`) |
| `test/` | Unit tests: `python3 -m pytest test` in a sourced terminal |
| `docs/` | The documents above |
