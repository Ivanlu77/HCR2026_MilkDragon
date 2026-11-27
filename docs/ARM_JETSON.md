# The arm Jetson

The two SO-101 arms and their wrist cameras are on a second Jetson, the
**arm Jetson**. It runs the arm's learned policy (ACT or SmolVLA, with
LeRobot) and nothing else. This Jetson, the **main Jetson**, keeps the
base, navigation, voice, the Task Manager and the console, and sends the
arm Jetson what it needs over one Ethernet cable:

```text
Main Jetson                                         Arm Jetson (branch arm-station)
OAK-D (navigation) ── arm_head_camera ── head picture ──► arm_station ── ZMQ ──┐
Task Manager ──────── /manipulation/execute (ArmTask) ──►   │                  ▼
   operation + instruction ("Pick and place the vial…")      └─ lerobot rollout ── left arm,  left wrist camera
safety_stop ───────── /safety/stop_active, /estop_latched ──►     (ACT/SmolVLA)  └ right arm, right wrist camera
robot_state ───────── /robot/state (heartbeat, base stopped) ─►
robot_state, console ◄── /arm_station/status (2 Hz): devices, policies, arms stowed
```

Why so: a Jetson has four USB ports, and the two arms and the two wrist
cameras take all four. The head camera is the navigation OAK-D, which stays
here, so its picture goes over the cable.

The arm Jetson's software is on its own branch, **`arm-station`**: the
`arm_station` ROS package, the LeRobot rollout scripts and a copy of
`xlerobot_interfaces`. Its README covers installing it. The two copies of
`xlerobot_interfaces` must stay the same: after changing a message here,
copy the folder there and rebuild both.

The same `arm_station` package is also in this repository
(`arm_station/`), so it can run **on this Jetson** instead: see
[Local inference](#local-inference-armlocal) at the end. Keep the two
copies of `arm_station` the same as well.

## 1. Connect the two Jetsons

1. Ethernet cable between them. Static addresses on that port, no gateway:
   main `192.168.50.1/24`, arm `192.168.50.2/24`. For example with
   NetworkManager (the port's name from `nmcli device`):

   ```bash
   sudo nmcli connection add type ethernet ifname eth0 con-name arm-link \
       ipv4.method manual ipv4.addresses 192.168.50.1/24 ipv6.method disabled
   ```

   (`192.168.50.2/24` on the arm Jetson.) `ping 192.168.50.2` must work
   both ways.
2. The same `ROS_DOMAIN_ID` (10) and RMW (`rmw_fastrtps_cpp`, the default)
   on both: `source set_ros_domain_10.bash` in every terminal, or put it in
   `~/.bashrc`. `start.sh` already does it here.
3. The clocks. The arm Jetson tells how old a head picture is from its
   stamp, so the two clocks must agree to a few milliseconds. Let the arm
   Jetson follow this one with chrony: `sudo apt install chrony` on both;
   here add `allow 192.168.50.0/24` and `local stratum 10` to
   `/etc/chrony/chrony.conf`; there add `server 192.168.50.1 iburst prefer`.
   Restart chrony on both. The console shows the difference.
4. Socket buffers, on both. A head picture is 50-100 kB, which DDS sends
   as many UDP fragments; with Linux's default buffers (about 200 kB)
   whole pictures are lost when a few arrive together. Fast DDS, without
   its own settings, takes the system's *default* buffer size, so raise
   the defaults too, not only the maximum:

   ```bash
   sudo tee /etc/sysctl.d/60-ros-dds.conf <<'EOF'
   net.core.rmem_max=2147483647
   net.core.wmem_max=2147483647
   net.core.rmem_default=8388608
   net.core.wmem_default=8388608
   net.ipv4.ipfrag_time=3
   net.ipv4.ipfrag_high_thresh=134217728
   EOF
   sudo sysctl --system
   ```

   Then restart the ROS nodes. The console's **Debug** page (arm Jetson
   link) shows this Jetson's values.
5. Test ROS over the cable, without the arms (`scripts/ros2_link_test.py` is
   on both branches):

   ```bash
   python3 scripts/ros2_link_test.py publish --label main    # here
   python3 scripts/ros2_link_test.py listen                  # there
   ```

   If ping works but nothing arrives: the domain ID, a firewall (`ufw`), or
   DDS using Wi-Fi instead of the cable.

## 2. Start

Here, the whole robot with the arm Jetson:

```bash
./start.sh arm:=remote                         # or robot.launch.py arm:=remote
./start.sh arm:=remote arm_host:=192.168.50.2  # another address
```

`arm:=remote` adds two nodes to the Task Manager launch and turns on
`require_robot_state`:

| Node | What it does |
|---|---|
| `arm_head_camera` | `/oak/rgb/image_raw` → `/arm/head/image/compressed`: the middle cut to 4:3, 640×480 JPEG, at most 30 Hz, best effort |
| `robot_state` | `/robot/state` at 10 Hz: `base_stopped` (wheel odometry), `safety_ok` (`/safety/stop_active`), the tray (task flow and the arm Jetson's results), `arms_stowed` from `/arm_station/status` |

On the arm Jetson: `ros2 launch arm_station arm_station.launch.py` (see its
README). The order does not matter; each side waits for the other.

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

## 5. What the arm Jetson does with an operation

1. **Checking.** Refused at once, with the error in the result, if: it is
   busy (`ARM_BUSY`), the hard stop is latched (`ESTOP_LATCHED`), a stop is
   active (`SAFETY_STOP`), `/robot/state` is silent (`MAIN_JETSON_SILENT`)
   or the base is moving (`BASE_NOT_STOPPED`), no policy is set for the
   operation (`NO_POLICY`), an arm or wrist camera is missing
   (`ARM_NOT_CONNECTED`, `WRIST_CAMERA_MISSING`), no head picture came in the
   last second (`NO_HEAD_IMAGES`), there is no stow pose (`NO_STOW_POSE`).
   Then it reads both arms' joints without touching the torque: servos that
   do not answer give `ARM_NOT_RESPONDING`, arms out of the stow pose
   `NOT_STOWED_AT_START`.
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
  `NO_HEAD_IMAGES`), the stow pose is set and the arms are in it
  (`NOT_STOWED_AT_START`): where they are at loading is where every run
  ends. Loading another operation's model unloads the first. The base may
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

Measured on the Orin Nano Super (ACT `act_1120_01`, three 640×480 cameras,
`n_action_steps: 50`): load 1.6 s once LeRobot is up (about 12 s from Load to Ready in
all), 217 MB GPU, 1.9 GB process memory, about 72 % of one
CPU core while running, 135 ms per inference (the first one about 1 s),
28–30 Hz arm commands.

## 7. Quiet while the arm works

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
   workspace venv: LeRobot pins its own versions. JetPack 7.2 has CUDA 13,
   so PyTorch comes from the official CUDA 13 index, installed first:

   ```bash
   python3 -m venv ~/venvs/lerobot
   ~/venvs/lerobot/bin/pip install torch torchvision \
       --index-url https://download.pytorch.org/whl/cu130
   git clone https://github.com/huggingface/lerobot.git ~/lerobot
   cd ~/lerobot && git checkout <the training revision>
   ~/venvs/lerobot/bin/pip install -e ".[feetech,smolvla]"
   ```

   Check that pip kept the CUDA torch (`torch.cuda.is_available()`); to
   stop it replacing torch, add `-c <(~/venvs/lerobot/bin/pip freeze | grep -E '^torch')`
   to the LeRobot install. This wheel has no Orin (sm_87) build of its
   own and warns so at start; it runs Orin with its sm_80 code, checked
   against the CPU on ResNet-18 and a transformer (about 25 ms per ACT-sized
   step).
3. Ports and wrist cameras in `config/arm_local.yaml`
   (`ls -l /dev/serial/by-id/ /dev/v4l/by-path/`). Plug the wrist cameras
   in one at a time to tell left from right.
4. Calibration: `follower_arm1_left.json` and `follower_arm1_right.json`
   in `~/.cache/huggingface/lerobot/calibration/robots/so_follower/`
   (`robot_id: follower_arm1`).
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

