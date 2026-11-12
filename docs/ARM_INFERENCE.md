# SO-101 arm: Pi0.5 inference on a Windows PC

The arm policy (a fine-tuned Pi0.5) runs on a Windows GPU PC. The robot
computer runs `so101_bridge`, which owns the arm's serial port and both
cameras, publishes observations and plays the trajectories the policy sends
back. The two computers talk ROS 2 (DDS) over Ethernet; there is no server
address to configure.

**Relation to the task system.** The bridge is not connected to the Task
Manager yet. Tasks ask the arm to work through the `ArmTask` action
`/manipulation/execute` ([INTERFACE_SPEC.md](INTERFACE_SPEC.md)), and today
only the simulated arm (`sim_robot`, started with `arm:=sim`) serves it.
Nothing serves it with the real arm, so the arm steps of a task only run in
simulation. This page is how to run the policy on the real arm by itself.

Install ROS 2, the workspace venv, LeRobot and build the package first:
[SETUP.md](SETUP.md). A machine that runs the bridge also needs the LeRobot
patch in [patches/README.md](patches/README.md) (`max_gripper_torque`).

## Data flow

```text
Robot computer (Linux)                             Windows PC
OAK-D CAM_A ───┐
wrist camera ──┼─ so101_bridge ── observations ──► local_inference_windows.server
SO-101 joints ─┘       ▲                                  │ Pi0.5
                       └──── /so101/policy_trajectory ────┘
        30 Hz playback, checks, limits ──► SO-101 motors
```

| Direction | Topic | Type | Content |
| --- | --- | --- | --- |
| Linux → Windows | `/so101/head/image/compressed` | `sensor_msgs/CompressedImage` | Head camera, 640×480 JPEG |
| Linux → Windows | `/so101/wrist/image/compressed` | `sensor_msgs/CompressedImage` | Wrist camera, 640×480 JPEG |
| Linux → Windows | `/so101/joint_states` | `sensor_msgs/JointState` | Six LeRobot calibrated `.pos` values |
| Linux → Windows | `/so101/policy_cursor` | `sensor_msgs/TimeReference` | Which chunk the arm is playing (for RTC) |
| Windows → Linux | `/so101/policy_trajectory` | `trajectory_msgs/JointTrajectory` | A chunk of absolute position targets |
| Local, Linux | `/so101/estop` | `std_msgs/Bool` | `true` latches an emergency hold |

- Joint order, everywhere: `shoulder_pan.pos`, `shoulder_lift.pos`,
  `elbow_flex.pos`, `wrist_flex.pos`, `wrist_roll.pos`, `gripper.pos`. The
  values are LeRobot calibrated positions (degrees; the gripper is 0–100),
  not radians and not raw motor ticks.
- The observations of one read share one `header.stamp` (the Linux ROS clock
  after the read, not the camera exposure time). They are published at
  `observation_hz` (default 30) with sensor-data QoS; the trajectory
  subscription is reliable with depth 1.
- Head camera: an OAK-D if one is detected, otherwise
  `head_camera_fallback` (`/dev/video0`). Wrist camera: `wrist_camera` (a
  `/dev/v4l/by-path/...` link), otherwise `wrist_camera_fallback`
  (`/dev/video2`). The choice is made at start and logged
  (`Head camera: ...; wrist camera: ...`). A fallback camera may not show
  what the model was trained on: look at the images before enabling motion.
- Only the bridge may open the arm's serial port and these cameras. Stop
  `lerobot-record`, `lerobot-teleoperate`, `oakd_pointcloud`, `oakd_slam` and
  any other bridge first.

The model is `models/Pi05_rtc`: 12-dim state and action (six joints plus six
padding slots), 40-point chunks, trained with real-time chunking
(`rtc_training_max_delay=15`).

## 1. Connect the two computers

1. Connect them by Ethernet and give the link static addresses, for example
   `192.168.50.1/24` on Linux and `192.168.50.2/24` on Windows, no gateway.
   Check `ping` in both directions.
2. Use the same `ROS_DOMAIN_ID` (10) and the default RMW
   (`rmw_fastrtps_cpp`) on both. On Linux, in every terminal:

   ```bash
   source /opt/ros/jazzy/setup.bash
   source ~/HCR_ws/install/setup.bash
   source ~/HCR_ws/src/HCR2026_MilkDragon/set_ros_domain_10.bash
   ```

   On Windows, in every PowerShell with ROS 2 loaded: `$env:ROS_DOMAIN_ID = "10"`.
3. On Windows, mark the Ethernet network *Private* and allow ROS 2's Python
   (or UDP ports 7400–7600) through the firewall.
4. Test the link without the arm or cameras. Start the receiver on Windows:

   ```powershell
   ros2 topic echo /so101/link_test std_msgs/msg/String
   ```

   then publish from Linux (once a second until Ctrl+C):

   ```bash
   cd ~/HCR_ws/src/HCR2026_MilkDragon
   python3 scripts/ros2_link_test.py publish --label linux
   ```

   Windows should print messages with a rising `seq`. For the other
   direction:

   ```bash
   python3 scripts/ros2_link_test.py listen --topic /so101/link_test_reply
   ```

   ```powershell
   ros2 topic pub -r 1 /so101/link_test_reply std_msgs/msg/String "{data: windows-to-linux}"
   ```

If ping works but the topics do not arrive, check the domain ID, the
firewall, and that DDS is not using Wi-Fi or a VPN instead of the cable.

## 2. Run without an arm

Opens the two cameras only. Joint states are simulated
(`header.frame_id` is `simulated_no_arm`, values from `mock_joint_positions`,
default zeros) and every received trajectory is printed, never executed.

```bash
ros2 launch mlkdrg_control so101_bridge.launch.py use_arm:=false
```

Check from another terminal; the images should print `jpeg`:

```bash
ros2 topic echo --qos-reliability best_effort --once \
  /so101/head/image/compressed sensor_msgs/msg/CompressedImage --field format
ros2 topic echo --qos-reliability best_effort --once /so101/joint_states
ros2 topic hz /so101/wrist/image/compressed
```

To test the receiving side without Windows, publish a sample; the bridge
prints it under `NO ARM`:

```bash
ros2 topic pub --once /so101/policy_trajectory \
  trajectory_msgs/msg/JointTrajectory \
  '{joint_names: [shoulder_pan.pos], points: [{positions: [1.0]}]}'
```

## 3. Run with the arm, motion disabled

This is the launch file's default (`use_arm:=true enable_hardware:=false`).
The arm must be connected and have a LeRobot calibration file for
`robot_id` (default `my_follower`); the bridge never starts an interactive
calibration. **Torque is switched off in this mode, so support the arm
before starting.**

```bash
ros2 launch mlkdrg_control so101_bridge.launch.py
```

The bridge reads the real joints and cameras, checks every trajectory as it
would for motion, and logs each accepted one instead of moving:
`DRY RUN: received 40 points (rtc delay=11, starting at 10); first=... last=...`.

## 4. Set up and start the Windows server

The server lives on the `Local_Inference_Windows` branch of this repository.
One Python must import ROS 2, CUDA PyTorch and LeRobot, so install
everything inside the ROS 2 Jazzy shell (pixi-based binary install):

```powershell
cd D:\Programs\ros2\jazzy
pixi shell
. D:\Programs\ros2\jazzy\local_setup.ps1
$env:ROS_DOMAIN_ID = "10"

python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
git clone https://github.com/huggingface/lerobot.git D:\src\lerobot
cd D:\src\lerobot
git checkout dd5313e305ff7aaa5b6c7b4769d1b26650ce250b
python -m pip install -e ".[pi]"

git clone --branch Local_Inference_Windows `
  https://github.com/Ivanlu77/HCR2026_MilkDragon.git D:\src\HCR2026_MilkDragon_Inference
cd D:\src\HCR2026_MilkDragon_Inference
python -c "import torch, lerobot, rclpy, sensor_msgs, trajectory_msgs; print(torch.cuda.is_available())"
python -m unittest discover -s local_inference_windows/tests -v
```

The import check must print `True`. The LeRobot commit is the one used on
Linux; older ones cannot load this checkpoint's RTC settings.

Copy the whole `models/Pi05_rtc` folder (about 9.4 GB, including its
`tokenizer/` subfolder) to Windows, for example `D:\models\Pi05_rtc`.

Start the bridge on Linux first (step 2 or 3). On Windows, each of
`ros2 topic hz /so101/head/image/compressed`, `.../wrist/image/compressed`,
`/so101/joint_states` and `/so101/policy_cursor` should show about 30 Hz.
Then start the server:

```powershell
python -m local_inference_windows.server `
  --checkpoint D:\models\Pi05_rtc `
  --task "<exact training task text>" `
  --device cuda --infer-hz 3 --control-hz 30
```

`--task` must be exactly one of the task strings of the training dataset.
The server prints `Ready: trained RTC, max delay 15, 40 points at 30.0 Hz`
after loading and three warm-up inferences. If the model needs PaliGemma
files from Hugging Face, run `hf auth login` once with an account that has
accepted its license.

Back on Linux, watch the bridge's `DRY RUN` lines. The first chunk has
`rtc delay=0`; later ones should have a non-zero delay. `Rejected ...`
warnings mean chunks arrive too late or out of sequence (see RTC below).

## 5. Enable motion

Only after the dry-run targets look right, with the arm in a safe pose and a
hardware power cut-off within reach:

```bash
ros2 launch mlkdrg_control so101_bridge.launch.py \
  enable_hardware:=true max_step:=2.0 max_speed:=60.0 max_gripper_torque:=300
```

Start order is always bridge, then server. What protects the arm:

- **Joint limits.** Taken from the follower's calibration file unless both
  `joint_min` and `joint_max` are given (six values each, to narrow the
  range). They are logged at start (`Joint limits: min=..., max=...`). They
  are calibration limits, not collision-free limits. The bridge refuses to
  start if the saved calibration differs from what the servos hold.
- **Checks on every chunk.** Rejected if the frame ID, joint order, point
  count or timing (points `1 / control_hz` apart) is wrong, if it carries
  velocities, accelerations or efforts, or if any target is non-finite or
  outside the limits.
- **Step and speed caps.** Each command is at most `max_step` (default 2.0)
  from the measured pose and changes by at most `max_speed` (default 60.0)
  units per second.
- **Gripper torque.** `max_gripper_torque` is 0–1000 in 0.1 % steps
  (default 500 = 50 %); it affects the gripper only.
- **Hold.** When a chunk ends, when no chunk is accepted for
  `trajectory_timeout_s` (0.6 s), or when the joint reading is older than
  0.15 s, the bridge drops the chunk and sends one hold command at the
  measured pose. So stopping the server stops the arm.
- **Emergency hold.** Latched until the bridge is restarted:

  ```bash
  ros2 topic pub --once /so101/estop std_msgs/msg/Bool '{data: true}'
  ```

A read or write error stops the node and disconnects the arm; support the
arm if it could fall. None of this replaces a physical emergency stop.

## Real-time chunking (RTC)

RTC is the default on both sides. While the model computes the next chunk
the arm keeps playing the current one; the actions it will play meanwhile
become the fixed first `delay` points of the new chunk, so the new chunk
continues from where the arm actually is. The computers' clocks need not be
synchronised: every time is a Linux ROS time.

- With each observation the bridge publishes `/so101/policy_cursor`:
  `header.stamp` is the observation stamp, `time_ref` the stamp of the chunk
  being played (zero when idle).
- An RTC trajectory has `header.frame_id = policy_action_rtc:<delay>:<source>`
  and `header.stamp` = the observation it was predicted from. Point `i` is
  due at `stamp + time_from_start[i]`; points already past on arrival are
  skipped. `<source>` is the stamp of the chunk that supplied the prefix
  (`0` with `delay` 0: a fresh chunk). It may carry 2–50 points.
- The bridge rejects an RTC chunk, and keeps playing the current one, if the
  observation is older than `rtc_max_latency_s` (0.6 s) on arrival, if
  `<source>` is not the chunk being played, if it arrived more than
  `<delay>` points late, or if no future point is left. In practice
  inference plus network must stay under about 0.5 s (15 points at 30 Hz).

The legacy contract (server option `--no-rtc --chunk-steps 15`) has
`frame_id = policy_action`, a zero stamp, exactly `trajectory_points`
(default 15) points, and plays from the moment it is received.
`trajectory_points` applies to legacy chunks only.

## Launch arguments

`ros2 launch mlkdrg_control so101_bridge.launch.py name:=value ...`

| Argument | Default | Meaning |
| --- | --- | --- |
| `use_arm` | `true` | `false`: cameras only, simulated joints, print trajectories |
| `enable_hardware` | `false` | `true`: write motor targets (needs `use_arm:=true`) |
| `port` | `/dev/serial/by-id/usb-1a86_USB_Single_Serial_58CD176748-if00` | Follower serial port |
| `robot_id` | `my_follower` | Name of the LeRobot calibration |
| `wrist_camera` | `/dev/v4l/by-path/pci-0000:04:00.3-usb-0:2.2:1.0-video-index0` | Wrist camera |
| `head_camera_fallback`, `wrist_camera_fallback` | `/dev/video0`, `/dev/video2` | Used when the OAK-D or the wrist link is absent |
| `mock_joint_positions` | six zeros | Joint state published with `use_arm:=false` |
| `observation_hz` | `30.0` | Observation rate, at most 30 |
| `control_hz` | `30.0` | Playback rate; must match the server's `--control-hz` |
| `trajectory_points` | `15` | Point count of legacy chunks |
| `trajectory_timeout_s` | `0.6` | Hold when no chunk was accepted for this long |
| `rtc_max_latency_s` | `0.6` | Oldest observation an RTC chunk may be based on |
| `joint_min`, `joint_max` | from calibration | Six values each, both or neither |
| `max_step`, `max_speed` | `2.0`, `60.0` | Caps per command and per second |
| `max_gripper_torque` | `500` | Gripper torque limit, 0–1000 |
| `venv_python` | `<workspace>/venv/bin/python` | Python that has LeRobot |
