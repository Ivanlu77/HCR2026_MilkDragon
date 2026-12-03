# The laptop and the arm Jetson

The robot runs on two computers joined by one Ethernet cable:

* the **laptop** (the main computer: CPU, no NVIDIA GPU) runs everything
  that needs CPU: the base and odometry, RTAB-Map, Nav2, the Task Manager,
  the console, voice, gaze and the object detector (YOLO on the CPU, about
  14 ms a frame on a Ryzen 7 7840HS). The navigation OAK-D, the gaze OAK-D,
  the wheels' servo board, the floor mouse, the BNO08x IMU and the
  microphone array are plugged into it.
* the **arm Jetson** runs only `arm_station`: the two SO-101 arms, their
  wrist cameras and the arm's learned policy (ACT or SmolVLA, with LeRobot)
  on its GPU. The two servo boards and the two wrist cameras take its four
  USB ports.

```text
Laptop (start.sh, arm:=remote)                      Arm Jetson (start_arm.sh)
OAK-D (navigation) ── arm_head_camera ── head picture ──► arm_station ── ZMQ 127.0.0.1 ──┐
Task Manager ──────── /manipulation/execute (ArmTask) ──►   │                           ▼
   operation + instruction ("Pick and place the vial…")      └─ lerobot rollout ── left arm,  left wrist camera
safety_stop ───────── /safety/stop_active, /estop_latched ──►     (ACT/SmolVLA)  └ right arm, right wrist camera
robot_state ───────── /robot/state (heartbeat, base stopped) ─►
robot_state, console ◄── /arm_station/status (2 Hz): devices, policies, arms stowed
Task Manager, console ── /arm_station/command (PREPARE, LOAD, SLEEP…) ──►
```

The head camera is the navigation OAK-D, on the laptop, so its picture goes
over the cable. Both computers use **this branch**: the laptop builds
everything, the Jetson only `xlerobot_interfaces` and `arm_station`, so the
messages are the same on both by construction. The arms' settings are
`config/arm_local.yaml` (ports, wrist cameras, models), the same file
whether the arms are driven from the laptop or the whole robot runs on the
Jetson ([Local inference](#local-inference-armlocal)).

Model update 2026-12-02: the four ACT checkpoints from
`~/HCR_ws/models/eight_models_pretrained/act/` are installed on the arm
Jetson under `checkpoints/{table,light,bin,box}/pretrained_model`. They
share the three 640×480 camera inputs and 12 joints; each checkpoint's
saved processor resizes the pictures to 256×256. `PICK_TO_TRAY` uses
`table`, with the `box` destination selecting `box`; the light and bin
operations use `light` and `bin`. All four loaded together on the Jetson
GPU and produced finite 12-dimensional actions on synthetic observations
without connecting the arms. Existing checkpoints and the previous
configuration are preserved in
`~/HCR_ws/model_backups/20261202_models_v1/` on that Jetson. The laptop's
backup folder of the same name holds the old local configurations, file
hashes and copies of the Jetson deployment and validation reports.

The laptop now selects `four_classes_best.pt` from
`~/HCR_ws/models/` (also included in `identification/models/`). Its classes
are purple-label `pill_bottle`, `cardboard_box`, `dragon_drawing`, and
`trash_bin`. The rubbish-bin slot still needs a real alignment reference
`~/.ros/mlkdrg_object_reference_rubbish_bin.yaml`; select `rubbish_bin`
on `/object_depth/select`, then use `/object_approach/capture_reference`
with the base at the demonstrated working position. This replacement
did not start the robot or run a physical manipulation task.

## 1. Connect the two

### How they talk

| Layer | What |
|---|---|
| Cable | Gigabit Ethernet, laptop `192.168.50.1/24` (USB adapter), Jetson `192.168.50.2/24` (`enP8p1s0`); no gateway, so internet stays on Wi-Fi. |
| ROS | ROS 2 Jazzy, Fast DDS, `ROS_DOMAIN_ID` 10 on both. Nodes find each other by multicast on the cable (SPDP, UDP 9900 for domain 10) and then send by unicast (UDP 9910+). Nodes on the same machine use shared memory. |
| DDS only on the cable | `scripts/ros_env.sh` writes `~/.ros/fastdds_link.xml`: shared memory, `127.0.0.1` and this machine's `192.168.50.x` only. Without it DDS would also use Wi-Fi: the head pictures twice, and every robot on the same Wi-Fi and domain 10 in the graph. `start.sh`, `start_arm.sh` and `set_ros_domain_10.bash` source it. Fast DDS takes the addresses it sees at start: **plug the cable in before starting ROS**. A terminal for `ros2 topic ...` must source `set_ros_domain_10.bash` too (and `ros2 daemon stop` once), or it sees nothing. `MLKDRG_DDS_ANY=1` turns this off. |
| Traffic | The head picture, 640×480 JPEG of 50-100 kB at up to 30 Hz (12-24 Mbit/s) and only while the arm station is awake; `/robot/state` 10 Hz, `/arm_station/status` 2 Hz, the stops, the `ArmTask` action and `ArmCommand` service: a few kB/s. |
| Clock | chrony over the cable (UDP 123): the Jetson follows the laptop, because it tells the age of a head picture from its stamp. |
| Not on the cable | ZMQ 5555 (`arm_station` → LeRobot) stays inside the Jetson. The console is the laptop's `127.0.0.1:8090`. SSH to the Jetson goes over Wi-Fi. |

When the cable or the laptop goes away, `/robot/state` falls silent and the
Jetson stops the policy within 1 s (the arms go back). When the Jetson goes
away, `/arm_station/status` falls silent, the arms are not known and the
base does not drive.

### Once, on each

Clone the repository into `~/HCR_ws/src/` on both and run `setup.sh`
(`setup.sh --all` on the laptop, `setup.sh arm --all` on the Jetson; see
[SETUP.md](SETUP.md)). Its `--link` step is the cable setup:

```bash
scripts/setup_link.sh main --ifname enx50f8ade25dd8   # on the laptop
scripts/setup_link.sh arm --service                   # on the Jetson, over Wi-Fi SSH
```

It sets, on both: the NetworkManager profile `mlkdrg-link` with the static
address (priority 100; older profiles on the same port stop autoconnecting),
the DDS socket buffers (`/etc/sysctl.d/60-ros-dds.conf`: a head picture is
many UDP fragments, and Linux's default 200 kB buffers lose whole pictures)
and chrony. On the laptop also the udev rules of `config/` (OAK-D without
USB autosuspend, floor mouse, reSpeaker), no suspend when the lid is closed
(after a reboot) or when idle. On the Jetson `--service` installs and
enables `mlkdrg-arm.service`, so `arm_station` starts at boot.

USB on the laptop: each OAK-D in its own USB 3 port on the laptop itself;
the wheels' board, mouse, IMU, microphone array and the Ethernet adapter
may share a powered hub.

Then test ROS over the cable without the arms:

```bash
ping 192.168.50.2                                        # laptop
source set_ros_domain_10.bash
python3 scripts/ros2_link_test.py publish --label laptop # laptop
python3 scripts/ros2_link_test.py listen                 # Jetson
```

If ping works but nothing arrives: ROS was started before the cable was
plugged in (restart it), a terminal without `set_ros_domain_10.bash`, or a
firewall (`ufw`). `chronyc tracking` on the Jetson shows the clock offset;
the console shows it too.

## 2. Start

On the Jetson (or `sudo systemctl start mlkdrg-arm`):

```bash
~/HCR_ws/src/HCR2026_MilkDragon/scripts/start_arm.sh
```

On the laptop, the whole robot:

```bash
./start.sh                              # arm:=remote is the default on a laptop
./start.sh arm_host:=192.168.50.3       # the Jetson at another address
```

On a Jetson `start.sh` still defaults to `arm:=local` (everything on one
Jetson). The order of the two does not matter; each side waits for the
other. `start.sh` says whether the Jetson answers ping.

`arm:=remote` adds two nodes to the Task Manager launch and turns on
`require_robot_state`:

| Node | What it does |
|---|---|
| `arm_head_camera` | `/oak/rgb/image_raw` → `/arm/head/image/compressed`: the middle cut to 4:3, 640×480 JPEG, at most 30 Hz, best effort; only while `arm_station` is awake (`/arm/head/enable`; `head_always_on:=true` for an arm station that never says so) |
| `robot_state` | `/robot/state` at 10 Hz: `base_stopped` (wheel odometry), `safety_ok` (`/safety/stop_active`), the tray (task flow and the arm Jetson's results), `arms_stowed` from `/arm_station/status` |

Nav2, RTAB-Map and move_to_server keep running while the arm works
(`quiet_during_arm` is false with `remote`): the policy has the Jetson's
CPU to itself, and the next drive does not wait for them to resume.

**Field of view.** The policy was trained on the OAK-D's own 640×480
output used during data collection. The
navigation driver's picture may be another size; `arm_head_camera` cuts its
middle to 4:3 and scales it. Compare the console's **Arm** picture with a
training picture before trusting the policy; if they differ, set the
OAK-D driver's RGB size (config/oakd_slam.yaml) or `crop:=false`.

## 3. Between the two

| Topic / action | Type | From → to | QoS | Content |
|---|---|---|---|---|
| `/manipulation/execute` | `ArmTask.action` | Task Manager → arm | action | operation, object, place, `instruction`, `timeout_s`; result `success`, `arms_stowed`, `error` |
| `/arm/head/image/compressed` | `sensor_msgs/CompressedImage` | main → arm | best effort, depth 1 | head camera, JPEG, the camera's stamp |
| `/robot/state` | `RobotState.msg` | main → arm (and Task Manager) | reliable | the arm Jetson's heartbeat: it stops the arms when this is silent for 1 s, and starts only with `base_stopped` and `safety_ok` |
| `/safety/stop_active` | `std_msgs/Bool` | main → arm | reliable, latched | soft stop (and hard): end the policy, arms back to where they started |
| `/safety/estop_latched` | `std_msgs/Bool` | main → arm | reliable, latched | hard stop: kill the policy at once, arms hold where they are |
| `/arm_station/status` | `ArmStationStatus.msg` | arm → main | reliable, 2 Hz | below |
| `/arm_station/command` | `ArmCommand.srv` | Task Manager, console → arm | service | `PREPARE`, `LOAD`, `START`, `STOP`, `UNLOAD`, `SLEEP` ([section 6](#6-the-model-kept-loaded-load--start--stop--unload)) |
| `/arm/head/enable` | `std_msgs/Bool` | arm → main | reliable, latched | the arm station is awake: `arm_head_camera` sends pictures only then |
| `/arm_jetson/system` | `std_msgs/String` (JSON) | arm → main | 1 Hz, about 2 kB | the Jetson itself, for the console's **Jetson** page ([section 4](#the-jetson-page)) |

"main" is the laptop.

`ArmStationStatus.msg` (in `xlerobot_interfaces`): the station's `state`
(`IDLE`, `CHECKING`, `RUNNING`, `STOWING`, `HOLDING`, `FAULT`) and `detail`;
for each arm whether its servo board is there and whether the servos
answered the last check; each wrist camera; the head pictures as received
(rate, age); the operations it has a policy for, with the policy type; the
stow pose; `arms_stowed` from the last check; the latched hard stop;
whether it hears `/robot/state`; and the last finished operation, with a
counter so that `robot_state` knows when one ended.

The sentence for the policy is set here, in `config/arm_instructions.yaml`,
one per operation. SmolVLA only works with the wording of its training data,
so copy the task text of the dataset there. ACT ignores it.

## 4. What the console checks

The **Arm** workspace and the System page go from the cable to the policy,
so the first red row is where it breaks:

| Row | Red when | Look at |
|---|---|---|
| Arm Jetson network | `ping arm_host` fails | cable, power, the static addresses |
| Arm Jetson ROS link | ping works, `/arm_station/status` does not arrive | `ROS_DOMAIN_ID`, firewall, `arm_station` running |
| Arm Jetson hears this one | it reports no `/robot/state` | `arm:=remote` here, DDS in that direction |
| Arm Jetson clock | more than 0.5 s apart (yellow) | chrony |
| Left / right arm | servo board missing, or servos do not answer | its USB cable, the arm's power |
| Left / right wrist camera | not connected | its USB cable |
| Head camera to the arm Jetson | not sent here (no OAK-D driver), or < 5 Hz arrives (yellow) | the OAK-D, the link |
| Arm policies | no operation has a policy | `config/arm_station.yaml` there |
| Arm stow pose | not taught (yellow) | `ros2 run arm_station teach_stow` there |

The Tasks page counts an operation without a policy as a gap of the task,
as it did untaught motions. The Manual page tries one operation at a time.

### The Jetson page

The console's **Jetson** workspace shows the arm Jetson itself, as
`jetson_monitor` (started by `arm_station.launch.py`, so by `start_arm.sh`
and `mlkdrg-arm.service`; `monitor:=false` leaves it out) reads it once a
second from `/proc`, `/sys`, `tegrastats`, `nvpmodel` and `chronyc`:

- the board, L4T release, power mode, uptime, and its clock against the
  laptop's (chrony offset);
- CPU over all cores and per core (busy share and clock), load average;
- GPU busy share and clock, the memory bus (EMC), memory and swap (the GPU
  shares the memory: the policy's GPU memory is part of it);
- the busiest processes, with the arm station and its policy worker always
  listed;
- the models on the GPU (all of them with `preload_models`), the ones left
  out and why, the worker's GPU memory, CPU and inference time;
- the cable: interface, link speed (1000 Mbit/s expected), traffic in and
  out, errors and drops;
- temperatures, power rails (whole board `VDD_IN` and each rail), the fan
  and the root disk.

While it reports, the top bar also shows a **Jetson** chip with its CPU and
GPU next to the laptop's own CPU and memory; the chip greys when the Jetson
falls silent and opens the page when clicked. Without `tegrastats` (not a
Jetson) the GPU, power and EMC figures are empty.

## 5. What the arm Jetson does with an operation

1. **Checking.** Refused at once, with the error in the result, if: it is
   busy (`ARM_BUSY`), the hard stop is latched (`ESTOP_LATCHED`), a stop is
   active (`SAFETY_STOP`), `/robot/state` is silent (`MAIN_JETSON_SILENT`)
   or the base is moving (`BASE_NOT_STOPPED`), no policy is set for the
   operation (`NO_POLICY`), an arm or wrist camera is missing
   (`ARM_NOT_CONNECTED`, `WRIST_CAMERA_MISSING`), no head picture came in the
   last second (`NO_HEAD_IMAGES`), there is no stow pose (`NO_STOW_POSE`).
   Then it reads both arms' joints without touching the torque: servos that
   do not answer give `ARM_NOT_RESPONDING`. Arms out of the stow pose are
   first moved there (`auto_stow`, on by default; Go to stow's slow joint
   move); only if that fails, or with `auto_stow: false`, is it refused
   (`NOT_STOWED_AT_START`, `NOT_STOWED_AFTER_MOVE`). Never while the arms
   hold after a hard stop.
2. **Acting.** It runs the operation's policy with LeRobot for its
   `duration_s` (at most `timeout_s` minus the time to come back), with the
   head picture, both wrist cameras and both arms, and the instruction as the
   task.
3. **Stowing.** LeRobot brings the arms back to where they started, which
   is the stow pose, then lets go of them (torque off). It reads the joints
   again: `arms_stowed` in the result.

While acting it stops the policy (the arms go back to where they started)
on a cancel (`CANCELED`), a stop (`SAFETY_STOP`), `/robot/state` silent for
1 s (`MAIN_JETSON_LOST`), head pictures silent for 1 s
(`HEAD_IMAGES_LOST`) or `timeout_s` (`TIMEOUT`). On the hard stop it kills
the policy without any motion back and the servos keep holding where they
are (`ESTOP_HOLD`, state `HOLDING`) until the stop is released here.
A policy that crashes gives `POLICY_FAILED`.

A policy that ran to its end counts as a success; nothing checks whether
the object is on the tray. The Task Manager then checks the tray state, as
before.

## 6. The model kept loaded: Load / Start / Stop / Unload

The policy runs in a worker process (`commands/policy_worker.py`, the
LeRobot venv) that keeps one checkpoint on the GPU and holds both arms
between runs, so a run starts at once instead of after LeRobot's start-up.

```text
 Unloaded ──Load──► Loading ──► Ready ──Start──► Running ──(time up | Stop)──► Going back ──► Ready
     ▲                                                                                        │
     └─────────────────────────────── Unload (back, torque off, GPU freed) ◄──────────────────┘
```

* **Load** (`LOAD`): refused unless the arms and wrist cameras are
  connected, head pictures arrive (LeRobot reads one as it connects:
  `NO_HEAD_IMAGES`), the stow pose is set and the arms are in it: where
  they are at loading is where every run ends. Out of it, they are moved
  there first (`auto_stow`), else `NOT_STOWED_AT_START`. Loading another operation's model unloads the first. The base may
  move while a model is only loaded, not while it runs.
* **Start** (`START`, needs `Ready`): the run checks of section 5 (base
  still, `/robot/state`, head pictures, no stop). `duration_s` 0 means the
  operation's `duration_s`; an empty instruction its configured one.
* **Stop** (`STOP`): the arms go back to the pose of the load and hold
  there; the model stays loaded. The run reasons of section 5 do the same.
* **Unload** (`UNLOAD`): back, torque off, GPU freed.
* The **hard stop** kills the worker at once (arms hold where they are,
  `HOLDING`); load again after releasing it.

By hand: the console's **Arm** page (Inference card), or
`ros2 service call /arm_station/command xlerobot_interfaces/srv/ArmCommand
"{command: LOAD, operation: PICK_TO_TRAY}"` (`START`, `STOP`, `UNLOAD`).
A task's `ArmTask` goal loads the model if needed, runs it and leaves it
loaded (`keep_loaded: false` in the config unloads after each). While a
model is loaded `check`, `release` and `teach_stow` are refused: the
worker owns the servo boards.

`/arm_station/status` also carries `model_state`, the GPU memory, the
worker's memory and CPU, the inference time and rate, the control rate,
the run's elapsed time, and `load_blocker` / `start_blocker`: why Load or
Start would be refused now (the console greys the buttons with the reason).
With `preload_models` it lists every model on the GPU (`loaded_models`)
and the ones left out with why (`skipped_models`, `skipped_reasons`).

Measured on the Orin Nano Super (ACT `act_1120_01`, three 640×480 cameras,
`n_action_steps: 50`): load 1.6 s once LeRobot is up (about 12 s from Load to Ready in
all), 217 MB GPU, 1.9 GB process memory, about 72 % of one
CPU core while running, 135 ms per inference (the first one about 1 s),
28–30 Hz arm commands.

### Every model loaded from the start (`preload_models`)

On the arm Jetson (`config/arm_local.yaml`, branch `jetson-arm`) one worker
holds **every ACT model** of `models:` (table, light, bin, box) on the GPU,
so a run of any of them starts at once (0.35-0.4 s from the goal to
RUNNING with a test robot, instead of a load of ~12 s first). A model's
`extra_args` apply only when it is the first one loaded.

* **When.** As soon as the arms are known to be in the stow pose and head
  pictures come: at start, and again after a hard stop or an UNLOAD once
  something brings them back (Go to stow, PREPARE, a task, a LOAD). The
  station never moves the arms by itself just to preload; with
  `auto_stow` it does when something needs them, and after a task's run
  that did not bring them back (it unloads, moves them, then preloads
  again). `start.sh` on the laptop must be
  running, since loading needs a head picture.
* **How.** The first model (the one of the first operation) is loaded by
  LeRobot as before: the arms, the wrist cameras, the head camera. Each
  other model gets its own policy, processors and inference engine on the
  same arms and cameras, through the same hooks: the state clamp, no
  non-finite action, and for ACT the asynchronous 20-action chunks with
  aligned overlap blending (`commands/act_async.py`). Each is warmed up with
  one prediction from a real observation (nothing is sent to the arms), so
  even the first run of each model starts with a usual inference time.
  A checkpoint that does not take the same cameras, joints and state, or is
  not ACT, is left out (the station's log says why) and refused with
  `NO_POLICY`.
* **Which one runs.** A task's goal and `START <operation or model>` pick
  the model; LOAD and PREPARE of a loaded model only wake the station.
  Switching needs the arms back at the stow pose (`ARM_BUSY` while a run or
  the way back is on).
* **Between runs.** The arms hold the stow pose with torque on (the base
  may drive: they count as stowed). SLEEP and the end of a task only stop
  the head pictures; while no policy runs the head relay repeats the last
  picture once a second, because LeRobot's ZMQ camera closes after about a
  minute without one. The checks before and during a run count real
  pictures only.
* **Letting go.** UNLOAD by hand unloads every model and turns the torque
  off; nothing loads again until a LOAD, PREPARE or task. The hard stop
  kills the worker as before (arms hold where they are); after it is
  released and the arms are back at the stow pose, the models load again.
* **Memory.** About 220 MB of GPU memory per ACT model.

`preload_models: false` (the default in `arm_station/config/arm_station.yaml`)
keeps one model loaded at a time, as above.

## 7. Quiet while the arm works

Only with `arm:=local` (the default `quiet_during_arm` there): with the
laptop, the policy has the Jetson's CPU to itself.

The policy is held back by the CPU, not the GPU: an ACT chunk took
~190 ms in a run with every core busy, ~75-85 ms with the CPU freer (the
GPU was busy only 31-65% of the time even running back to back). While
the arm works the base stands still, so the Task Manager (for a task's
arm step) and the console (for a run started by hand) pause
(`mlkdrg_control/quiet_mode.py`):

| What | How | Measured, idle |
|---|---|---|
| Nav2 | `lifecycle_manager_navigation` PAUSE / RESUME | ~110% -> ~19% of a core |
| RTAB-Map | `/rtabmap/pause`, `/rtabmap/resume` (map -> odom still published) | ~36% -> ~23% |
| move_to_server | `/navigation/enable` false: no timer, no odometry or IMU callbacks | ~37% |

Odometry, the console, the cameras, robot_state, safety_stop and the voice
node (it listens for "stop") keep running. A task's arm step result goes
to the state machine only once Nav2 and RTAB-Map have answered the resume
(at most 20 s), so the next navigation finds them active; a goal wakes
move_to_server by itself. `quiet_during_arm:=false` (a parameter of
task_manager and debug_console) switches it off.

## Local inference (`arm:=local`)

Everything in one Jetson: the two arms, their wrist cameras and the policy
run on the main Jetson, with no arm Jetson and no cable.

```text
OAK-D ── arm_head_camera ── /arm/head/image/compressed ──► arm_station ── ZMQ 127.0.0.1:5555 ──┐
Task Manager ── /manipulation/execute ──────────────────►   │                                ▼
safety_stop, robot_state ── stops, /robot/state ────────►   └─ lerobot rollout (ACT/SmolVLA) ── arms, wrist cameras
```

It is the same `arm_station` node as on the arm Jetson, with the same
checks before a start and the same reasons to stop, started by
`task_manager.launch.py` (and `robot.launch.py`) when `arm:=local`. Its
settings are `config/arm_local.yaml` (`arm_config:=` another file).
`arm_head_camera` and `robot_state` start as with `remote`, and the Task
Manager checks `/robot/state` before every step. The console's Arm page
leaves out the network and clock rows.

**USB ports.** The two servo boards and the two wrist cameras are on this
Jetson next to the OAK-D, the wheels' servo board, the mouse and the
microphone array: use a powered USB hub. `58CD176774` is the wheels'
board; never give it as an arm port.

**Set up, once:**

1. `sudo apt install python3-zmq` (the node's head relay; `python3-opencv`,
   `python3-yaml` and `python3-numpy` are there already).
2. LeRobot in its own venv, `~/venvs/lerobot` (`lerobot_python`). Not the
   workspace venv: LeRobot pins its own versions. It is the team's fork,
   <https://github.com/Shad0wSAMA/lerobot>: upstream plus the threshold
   gripper (opens fully at an action of 25 or more, stops and holds at
   contact while closing). The models were trained with it. Upstream
   LeRobot, or `pip install lerobot`, leaves the gripper nearly shut.
   JetPack 7.2 has CUDA 13, so PyTorch comes from the official CUDA 13
   index, installed first:

   ```bash
   python3 -m venv ~/venvs/lerobot
   ~/venvs/lerobot/bin/pip install torch torchvision \
       --index-url https://download.pytorch.org/whl/cu130
   git clone https://github.com/Shad0wSAMA/lerobot.git ~/lerobot
   cd ~/lerobot     # main; tested at 8d1745b8
   ~/venvs/lerobot/bin/pip install -e ".[feetech,smolvla]" \
       -c <(~/venvs/lerobot/bin/pip freeze | grep -E '^torch')
   ```

   The `-c` keeps the CUDA torch; check it with `torch.cuda.is_available()`.
   On a venv that already has every dependency, `pip install --no-deps -e
   ~/lerobot` is enough. Update with `git -C ~/lerobot pull`: it is an
   editable install. This wheel has no Orin (sm_87) build of its
   own and warns so at start; it runs Orin with its sm_80 code, checked
   against the CPU on ResNet-18 and a transformer (about 25 ms per ACT-sized
   step).
3. Ports and wrist cameras in `config/arm_local.yaml`
   (`ls -l /dev/serial/by-id/ /dev/v4l/by-path/`). Plug the wrist cameras
   in one at a time to tell left from right.
4. Calibration: `follower_arm_left.json` and `follower_arm_right.json`
   in this repository, `extra_dependnecies/calibration/robots/so_follower/`
   (`robot_id: follower_arm`, `calibration_dir:`). arm_station points
   LeRobot there at every start (`HF_LEROBOT_CALIBRATION`), whatever is in
   `~/.cache/huggingface/lerobot/calibration`, and does not start when one
   is missing. To recalibrate an arm, `python -m commands.calibrate_arm
   follower-left` (from `arm_station/`) writes the new file there; commit
   it.
5. Checkpoints: each model's `pretrained_model` folder by name under
   `models:` (`table`, `light`, `bin`, `box`); `policies:` says which
   model each task operation uses (`PICK_TO_TRAY: table`). The console's
   Arm page loads any model by its name. `checkpoints/` in this
   repository is not in git.
6. Build (`start.sh` builds `arm_station` with the rest), start with
   `./start.sh arm:=local`, then teach the stow pose:
   `ros2 run arm_station teach_stow --release`.

The policy shares the GPU with navigation and the object detector: watch
`tegrastats` during the first operations.

For ACT models, the policy worker predicts on a background thread and
executes 20 actions from each prediction. It requests the next chunk with
about 10 actions left. When the predictions overlap, it blends the first
six pending joint targets at equal weight, aligned to the observation's
control cursor. A stop or stale prediction invalidates pending actions.
Other policy types keep their existing inference path.

**Asleep between operations** (`sleep_when_idle: true`). The station
starts asleep: no head pictures (`/arm/head/enable` false, so
`arm_head_camera` decodes nothing) and no reading of the arms every
`idle_check_s`; its state is `ASLEEP`. The Task Manager wakes it on the
drive to the place where the arm works (`prepare_arm:=true`, ArmCommand
`PREPARE`): the arms go to the stow pose if they are not known to be
there, and the policy loads, while the base drives. The goal on arrival
then starts at once. After the task's last arm operation (or when the
task ends any other way) `SLEEP` unloads the policy and the station goes
back to sleep. A LOAD from the console wakes it too; an UNLOAD puts it to
sleep.

For the base to drive meanwhile, `robot_state` counts the arms as stowed
while the policy loads or unloads from the stow pose
(`load_while_driving:=true`; the arms do not move) and while they move to
the stow pose (`stow_while_driving:=true`; they DO move while the base
drives: set it to false to keep the base still until they are there).
`object_depth` sleeps the same way (`start_awake:=false` in the task
launch): it takes no images until `object_approach` starts a fine
positioning.

### SmolVLA TensorRT

The default Jetson task mappings now select the shared-VLM TensorRT SmolVLA
backend; the original ACT models remain available by name. See
[SmolVLA TensorRT deployment](SMOLVLA_TENSORRT.md) for configuration, the
40-step aligned asynchronous queue, and offline verification commands.
