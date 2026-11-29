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

## Quick start

On a new computer, clone into `<workspace>/src/` and run `setup.sh`: it
links `start.sh` and `start_arm.sh` into the workspace and reports what is
still missing (`./setup.sh --all` installs everything; see
[SETUP.md](docs/SETUP.md)):

```bash
mkdir -p ~/HCR_ws/src
git clone -b feature/arm-jetson-split git@github.com:Ivanlu77/HCR2026_MilkDragon.git \
    ~/HCR_ws/src/HCR2026_MilkDragon
~/HCR_ws/src/HCR2026_MilkDragon/setup.sh --all     # laptop; on the arm Jetson: setup.sh arm --all
```

Then:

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
| [docs/SETUP.md](docs/SETUP.md) | Install everything on a new computer |
| [docs/LAUNCH_INSTRUCTIONS.md](docs/LAUNCH_INSTRUCTIONS.md) | Start the robot, use the console, debug a task step by step |
| [docs/INTERFACE_SPEC.md](docs/INTERFACE_SPEC.md) | Look up the state machine and the ROS interfaces between modules |
| [docs/NAVIGATION.md](docs/NAVIGATION.md) | Calibrate odometry, build a map, set waypoints, navigate |
| [docs/ARM_JETSON.md](docs/ARM_JETSON.md) | The laptop (navigation, voice, tasks) and the arm Jetson (arms and policy) over Ethernet; or everything on one Jetson |
| [voice/README.md](voice/README.md) | Wake word, speech-to-text and direction calibration |
| [sound_localization/README.md](sound_localization/README.md) | The reSpeaker microphone server |
| [docs/GAZE.md](docs/GAZE.md) | Which table the user looks at while asking, and how the camera is shared |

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
| `extra_dependnecies/` | LeRobot source and calibration references for arm setup |
| `xlerobot_interfaces/` | Message, service and action definitions |
| `launch/`, `config/`, `urdf/` | Launch files, parameters, udev rules, robot model |
| `scripts/start.sh` | One-command start (`~/HCR_ws/start.sh` links to it) |
| `voice/`, `sound_localization/` | Voice loop and microphone server |
| `gaze/` | Head pose and eye gaze with the OAK-D (oakd-gaze, `git subtree`) |
| `test/` | Unit tests: `python3 -m pytest test` in a sourced terminal |
| `docs/` | The documents above |
