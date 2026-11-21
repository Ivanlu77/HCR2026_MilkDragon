# MilkDragon arm station (the arm Jetson)

This branch is only what runs on the **arm Jetson**: the two SO-101 arms,
their wrist cameras, and the arm's learned policy (ACT or SmolVLA, with
LeRobot). Everything else (base, navigation, voice, Task Manager, console,
head camera) runs on the main Jetson, from the `integration` branch line
(`docs/ARM_JETSON.md` there). The two talk ROS 2 over one Ethernet cable.

It has no history in common with the main branches on purpose: it is
never merged into them.

```text
arm_station/                ROS 2 package (ament_python)
  arm_station/station_node.py   /manipulation/execute, /arm_station/status, the watchdogs
  arm_station/supervisor.py     when to start, when to stop, the LeRobot process
  arm_station/head_relay.py     head camera from ROS → LeRobot ZMQ camera
  arm_station/config.py         settings, the LeRobot command line
  arm_station/teach_stow.py     ros2 run arm_station teach_stow
  commands/                 run by the LeRobot Python, not by ROS
    mixed_rollout.py, mixed_so.py, mixed_entrypoint.py   from the act-infer branch, unchanged
    calibrate_arm.py                                      from the act-infer branch, unchanged
    arm_tool.py                                           read the joints / torque off
  config/arm_station.yaml   ports, cameras, LeRobot Python, one policy per operation
  launch/arm_station.launch.py
xlerobot_interfaces/        a copy of the main branch's; keep the two the same
scripts/ros2_link_test.py   test ROS over the cable
set_ros_domain_10.bash
```

## What it does

```text
main Jetson ──/arm/head/image/compressed──► head_relay ── ZMQ 127.0.0.1:5555 ──┐
main Jetson ──/manipulation/execute (operation, instruction)──► station_node     │
main Jetson ──/robot/state, /safety/*──► (heartbeat, base stopped, stops)       ▼
                                          └─ python -m commands.mixed_rollout (LeRobot)
                                               left arm + left wrist cam, right arm + right wrist cam, head
station_node ──/arm_station/status (2 Hz)──► main Jetson
```

One arm operation (`ArmTask` goal):

1. **CHECKING**: refused at once if busy (`ARM_BUSY`), the hard stop is
   latched (`ESTOP_LATCHED`), a stop is active (`SAFETY_STOP`), no
   `/robot/state` for 1 s (`MAIN_JETSON_SILENT`), the base is moving
   (`BASE_NOT_STOPPED`), no policy for it (`NO_POLICY`), an arm or a wrist
   camera is missing (`ARM_NOT_CONNECTED`, `WRIST_CAMERA_MISSING`), no head
   picture for 1 s (`NO_HEAD_IMAGES`) or no stow pose (`NO_STOW_POSE`).
   Then both arms are read (no torque change): `ARM_NOT_RESPONDING`, or
   `NOT_STOWED_AT_START` if they are not in the stow pose.
2. **ACTING**: `commands/mixed_rollout.py` runs the operation's checkpoint
   for its `duration_s` (shortened to fit the goal's `timeout_s`), with
   `--task=<instruction>` (from the goal, else the policy's own).
3. **STOWING**: LeRobot brings the arms back to where they started (the
   stow pose), then turns their torque off. The arms are read again; the
   result's `arms_stowed` is whether they are in the stow pose.

While it acts: a cancel (`CANCELED`), the soft stop (`SAFETY_STOP`), no
`/robot/state` for 1 s (`MAIN_JETSON_LOST`), no head picture for 1 s
(`HEAD_IMAGES_LOST`) or the goal's timeout (`TIMEOUT`) end the policy with
one SIGINT: LeRobot stops and brings the arms back. The **hard stop**
(`/safety/estop_latched`) kills it instead: no motion back, the servos keep
their torque and hold where they are (`ESTOP_HOLD`, state `HOLDING`). After
the stop is released on the main Jetson the arms still hold there; turn
them off and put them back by hand (below). A LeRobot crash is
`POLICY_FAILED`; its output is in `log_dir`.

Success means the policy ran to its end; nothing here checks the object.

## Set up the arm Jetson

**1. ROS 2 Jazzy and the network.** As on the main Jetson. Static address
`192.168.50.2/24` on the cable's port (the main Jetson is `192.168.50.1`),
`ROS_DOMAIN_ID=10` (`source set_ros_domain_10.bash`, or in `~/.bashrc`),
and chrony following the main Jetson (`server 192.168.50.1 iburst prefer`
in `/etc/chrony/chrony.conf`). Details: `docs/ARM_JETSON.md` on the main
branch.

```bash
sudo apt install python3-zmq python3-opencv python3-yaml chrony
```

**2. LeRobot in its own venv**, with CUDA PyTorch for the Jetson. Use the
LeRobot revision the checkpoints were trained with (it must have
`lerobot.scripts.lerobot_rollout` and the ZMQ camera):

```bash
git clone https://github.com/huggingface/lerobot.git ~/lerobot
cd ~/lerobot && git checkout <the training revision>
python3 -m venv .venv && .venv/bin/pip install -e ".[feetech,smolvla]"
# then the Jetson's CUDA PyTorch wheel into the same venv
```

Set `lerobot_python` in `config/arm_station.yaml` to `~/lerobot/.venv/bin/python`.

**3. Build** (system Python, not inside the venv):

```bash
mkdir -p ~/arm_ws/src && cd ~/arm_ws/src
git clone -b arm-station <this repository> milkdragon_arm
cd ~/arm_ws && source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3
source install/setup.bash
```

**4. The devices.** Both servo boards and both wrist cameras on this
Jetson's four USB ports. Put their stable names in
`arm_station/config/arm_station.yaml` (`ls -l /dev/serial/by-id/`,
`ls -l /dev/v4l/by-path/`; plug the cameras in one at a time to tell them
apart, and keep each in its port). The user needs the `dialout` and
`video` groups.

**5. Calibration.** The rollout uses `<robot_id>_left` and
`<robot_id>_right`. Copy the calibration files from the data collection
machine (`~/.cache/huggingface/lerobot/calibration/robots/so_follower/`),
or calibrate again, from `arm_station/`:

```bash
cd ~/arm_ws/src/milkdragon_arm/arm_station
FOLLOWER_ID=follower_arm1 ~/lerobot/.venv/bin/python -m commands.calibrate_arm follower-left
FOLLOWER_ID=follower_arm1 ~/lerobot/.venv/bin/python -m commands.calibrate_arm follower-right
```

(`calibrate_arm.py` has the ports of the data collection rig; check them.)

**6. The policies.** Copy each checkpoint's `pretrained_model` folder to
this Jetson and give its path per operation under `policies:`. Its
`config.json` says whether it is ACT or SmolVLA. For SmolVLA, the sentence
comes from the main Jetson's `config/arm_instructions.yaml`; it must be the
wording of the training data.

## Run

```bash
ros2 launch arm_station arm_station.launch.py
```

On the main Jetson: `./start.sh arm:=remote`. Its console's **Arm** page
shows every check, from the cable to the policy.

**Stow pose**, once (the station must be running):

```bash
ros2 run arm_station teach_stow --release   # torque off, put the arms on their rests, Enter
ros2 run arm_station teach_stow             # or: the arms are already there
```

The arms must be in it before every operation: LeRobot brings them back
to where they started.

| Service (`std_srvs/Trigger`) | Does |
|---|---|
| `/arm_station/check` | read both arms now (no torque change) |
| `/arm_station/release` | torque off, e.g. after a hard stop, to put the arms back by hand |
| `/arm_station/teach_stow` | save where the arms are as the stow pose |

```bash
ros2 topic echo /arm_station/status
ros2 action send_goal /manipulation/execute xlerobot_interfaces/action/ArmTask \
  "{operation: PICK_TO_TRAY, instruction: 'Pick and place the vial from the table to the platform.', timeout_s: 120}" --feedback
```

(A goal needs `/robot/state` from the main Jetson with the base stopped,
and its head pictures.)

Logs: `~/.ros/arm_station_logs/<time>_<operation>.log` (LeRobot's output)
and `..._action_trace.jsonl` (every command sent to the arms).

## Tests

```bash
cd arm_station && python3 -m pytest -q test
```

They need no arm and no LeRobot. With the hardware, test in this order:
the link (`scripts/ros2_link_test.py`), `/arm_station/check`, the status on
the main Jetson's console, then one operation with someone at the hard
stop.

## Known limits

- The policy is loaded again for every operation (SmolVLA about 40 s);
  `startup_s` keeps that inside the goal's timeout.
- After an operation LeRobot turns the torque off: the stow pose must be a
  pose the arms can rest in.
- LeRobot's own speed limit (`max_relative_target`) is not set; add it in a
  policy's `extra_args` if needed, e.g.
  `--robot.left_arm_config.max_relative_target=10`.
