# Software

All implementation and executable analysis code lives in this directory.
Setup, operation and handover are summarized in the [root README](../README.md).
Experimental data and figures are in [experiments/](../experiments/README.md).

| Path | Purpose |
|---|---|
| `mlkdrg_control/` | Base, navigation, task manager, interaction, safety and web console |
| `arm_station/` | Dual-arm station, ACT/SmolVLA execution, recording and DAgger |
| `xlerobot_interfaces/` | ROS messages, services and actions |
| `identification/` | Object detection packages, bundled detector models and training tools |
| `voice/`, `sound_localization/`, `gaze/` | Speech, wake words, sound direction and gaze |
| `launch/`, `config/`, `urdf/` | Launch entry points, parameters and robot model |
| `extra_dependnecies/` | Leader/follower calibration; spelling preserved for compatibility |
| `scripts/`, `setup.sh`, `set_ros_domain_10.bash` | Setup, startup, networking and live diagnostics |
| `firmware/` | ESP32 IMU firmware |
| `tools/smolvla_tensorrt/` | Export, engine build and numerical verification |
| `experiments/navigation/scripts/` | Navigation recording and result reproduction |
| `checkpoints/README.md` | Required arm model artifacts, not bundled |
| `setup.py`, `setup.cfg`, `package.xml`, `resource/` | Main ROS package metadata |

Physical connections, assembly notes and 3D models are indexed in
[hardware/](../hardware/README.md); firmware source remains here.

Use [setup and run](../README.md#setup-and-run) from a fresh clone. Shell commands
in component guides that use relative source paths assume the current directory is
this `code/` directory, unless the guide explicitly names another working directory.
The ROS workspace stays at `~/HCR_ws`; source is now
`~/HCR_ws/src/HCR2026_MilkDragon/code`.

## Interfaces

| Interface | Purpose / definition |
|---|---|
| `/task/submit`, `/task/control`, `/task/status` | Submit, arm/pause/confirm/cancel/reset and observe tasks; [definitions](xlerobot_interfaces/) |
| `/navigation/move_to` | Named waypoint or turn request; [MoveTo.action](xlerobot_interfaces/action/MoveTo.action) |
| `/manipulation/execute` | Arm operation and result; [ArmTask.action](xlerobot_interfaces/action/ArmTask.action) |
| `/arm_station/command`, `/arm_station/status` | Load/stow/policy management and station health |
| `/robot/state`, `/safety/stop_active`, `/safety/estop_latched` | Robot readiness, soft stop and latched hard stop |

[task_fsm.py](mlkdrg_control/task_fsm.py) owns the task flow;
[task_parser.py](mlkdrg_control/task_parser.py) maps words to the four tasks.
A normal run goes through wake/turn/listen, navigation/alignment/manipulation,
optional `WAIT_LOAD`/`WAIT_TAKE`, then home. Failed tasks need reset; handovers
need confirmation. Navigation and arm actions execute movement, not the parser.

## Navigation and calibration

The base uses wheel/floor-mouse odometry and the BNO08x IMU, an EKF, RTAB-Map
localization and Nav2. Configuration is in `config/odometry_sensors.yaml`,
`config/ekf*.yaml`, `config/oakd_slam.yaml`, `config/nav2.yaml` and
`config/map_sets.yaml`. Maps live outside git at `~/HCR_ws/map_sets/<name>/`;
keep each `map.db` with its own `waypoints.yaml`. Use the console Map view to
place/adjust waypoints and `~/HCR_ws/start_mapping.sh <name>` to survey a map.

IMU wiring and level calibration: [hardware guide](../hardware/imu/README.md).
Mouse scale/rotation tools: `mouse_distance_test` and `mouse_rotation_calibrate`.
Voice direction calibration: [voice guide](voice/README.md).
Object approach slots and reference depths: `config/align_slots.yaml`,
`mlkdrg_control/object_approach.py` and the console Manual view. Re-capture
alignment references if the camera, object or arm working pose changes.

## Data collection

From this `code/` directory, `bash scripts/capture_gui.sh` starts the head-camera
photo collector. `bash scripts/train_yolo.sh --label-only` prepares labels;
`bash scripts/train_yolo.sh --epochs 100 --imgsz 640 --device cpu` runs the
existing training workflow, requiring the workspace venv and dataset. Detailed
training implementation is under `identification/object_locator/training/`.

The console Data view records on the arm Jetson, with leader arms on the laptop.
Start sending leader data, choose record or DAgger, set `owner/name` and the task's
training sentence, then open a session. In DAgger, **Take over and record** pauses
the policy and aligns the leaders; **Save and continue** saves the correction and
resumes with a cleared queue. Only corrections are recorded. Close the session
when finished; tasks cannot use the arms while a data session is open.

Datasets go to `~/HCR_ws/data/<owner>/<name>` on the Jetson. Relevant settings are
`leader_host`, leader ports 5571/5572, `leader_stale_s`, `data_dir` and camera/arm
paths in `config/arm_local.yaml`. SmolVLA DAgger requires TensorRT, not its torch
backend. Preserve calibration and normalization across training and deployment;
merge datasets with matching features (`intervention` may need reconciliation).
A stale leader/head stream halts collection. Soft stop discards the unfinished
episode and holds; hard stop kills the worker. Keep clear of the moving leaders.

Save measured evaluation data under [experiments/](../experiments/README.md) and
analysis code under `code/experiments/<module>/`.
