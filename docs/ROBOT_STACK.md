# Running the whole robot

One launch file starts everything; nothing in it opens a window, so it runs
over SSH or from systemd.

```bash
ros2 launch mlkdrg_control robot.launch.py mode:=task enable_hardware:=true
```

| Argument | Values | Meaning |
|---|---|---|
| `mode` | `task` (default) | Localise on the saved map, Nav2, Task Manager, console, voice. |
| | `mapping` | The same, but RTAB-Map builds a new map. Do this once per room. |
| | `turn` | No map, no Nav2: wake word, turn to the speaker, listen. |
| `arm` | `none` (default) | No arm. A task that needs it fails at that step. |
| | `real` | `so101_bridge` + `arm_task_server` on the right arm; `/robot/state` is checked before every step. |
| | `sim` | Simulated arm (`sim_robot`). |
| `nav` | `real` / `sim` | `sim`: MoveTo goals succeed without driving. |
| `enable_hardware` | `false` (default) / `true` | `true` turns the wheel (and arm) motors on. |
| `voice`, `speaker`, `llm`, `console_host`, `map` | | Passed on to `task_manager.launch.py`. |

Dry run of a whole task with nothing moving:

```bash
ros2 launch mlkdrg_control robot.launch.py mode:=turn arm:=sim nav:=sim
```

## Stopping

`safety_stop` always runs and does not depend on the wake word, the LLM or
the task flow.

| Topic | Type | Effect |
|---|---|---|
| `/stop` | `std_msgs/Empty` | Soft stop: cancel the task, hold the base at zero speed for 2 s, the arm server drops its motion. |
| `/estop` | `std_msgs/Bool` | `true`: the same, held until `false` arrives, and the arm bridge latches (restart it to move the arm again). |
| `/safety/stop_active` | `std_msgs/Bool` | True while the base is held. |

```bash
ros2 topic pub --once /stop std_msgs/msg/Empty "{}"
ros2 topic pub --once /estop std_msgs/msg/Bool "{data: true}"
```

While the robot is moving (`TURNING_TO_USER`, `NAVIGATING`, `MANIPULATING`,
`RETURNING`) the voice node listens for "stop", "halt", "freeze" or
"emergency" **without a wake word** and publishes `/stop`.

None of this replaces a hardware power cut-off within reach.

## The arm

`arm_task_server` serves `/manipulation/execute` on the real arm by moving
through taught poses and then back to the stow pose. An operation with no
taught poses is refused (`NO_MOTION_TAUGHT`); it never pretends to succeed.
A learned policy can take the place of the taught poses behind the same
action.

Teach with the bridge running and the arm where it should be:

```bash
ros2 run mlkdrg_control arm_teach stow              # this pose is "stowed"
ros2 run mlkdrg_control arm_teach add PICK_TO_TRAY  # once per pose, in order
ros2 run mlkdrg_control arm_teach show
```

Poses are kept in `~/.ros/mlkdrg_arm_motions.yaml`. With `arm:=real` the
base does not move until a stow pose is taught and the arm is in it.

`/robot/state` comes from measurements where there are any: `arms_stowed`
(joint angles), `base_stopped` (wheel odometry), `safety_ok` (no stop in
force). There is no tray sensor, so `tray_state` follows the task flow, and
`hands_clear` / `departure_area_clear` are reported as not valid.

Only the right arm is driven.

## Voice

* English only (the speech-to-text model is English).
* An LLM key goes in `~/HCR_ws/.env`: `DEEPSEEK_API_KEY=...` (used first) or
  `GEMINI_API_KEY=...`. Without one, keyword rules decide: the command must
  contain "box", "table", "light" or "trash", and the object is not picked out.
* The robot says what it understood (confirmation, question back or refusal)
  if a speaker is connected and the voice model is installed:
  `pip install -r voice/requirements.txt && python voice/download_models.py`.

## As a service

```bash
sudo cp scripts/mlkdrg-robot.service /etc/systemd/system/ && sudo systemctl daemon-reload
sudo systemctl start mlkdrg-robot      # run now; restarts itself if it fails
journalctl -u mlkdrg-robot -f          # the log
sudo systemctl enable mlkdrg-robot     # also at boot: MOTORS ENABLED at power-on
```

Settings in `~/HCR_ws/robot.env`:

```bash
MLKDRG_MODE=task        # task | mapping | turn
MLKDRG_ARM=none         # none | real | sim
MLKDRG_HARDWARE=true    # false: nothing moves
MLKDRG_ARGS="console_host:=0.0.0.0"
```

## Object detection and approach

`object_depth` runs a YOLO `.pt` model on the PC's GPU on the camera
images the stack already publishes (the OAK-D stays with the DepthAI
driver), and reads each box's depth as the median of its central 30 %.
`object_approach` then drives the base slowly to centre the object in the
image (strafing) and hold a saved depth to it.

PyTorch and ultralytics are installed in the workspace venv
([SETUP.md](SETUP.md), section 3); the model is `~/HCR_ws/models/yolov8n.pt`.
The detector uses the GPU when PyTorch finds one, else the CPU.

The `identification/` packages (message types, the on-camera
`object_locator` node) sit inside this package's folder, so colcon needs
them as an extra base path:

```bash
colcon build --base-paths src src/HCR2026_MilkDragon/identification --symlink-install
```

Run it next to the navigation, mapping or robot launch:

```bash
ros2 launch mlkdrg_control object_depth.launch.py target:=bottle
# custom model: model:=$HOME/HCR_ws/models/<name>_best.pt target:=<name>
```

| Topic / service | What |
| --- | --- |
| `/object_depth/detections` | `object_locator_interfaces/DetectedObjectArray`: box, depth, position |
| `/object_depth/image` | annotated camera image (box, depth patch, depth) |
| `/object_approach/enable` | `std_msgs/Bool`; the keyboard window sends it on `c` (on) / `v` (off) |
| `/object_approach/capture_reference` | `std_srvs/Trigger`: save the object's current depth as the target |

| `/object_approach/align` | `xlerobot_interfaces/ApproachObject` action: switch the controller on, succeed once the base has stayed at the target for 1 s, switch it off |

### After Nav2, in a task

`robot.launch.py` and `start.sh` (full mode) start both nodes themselves
(`align_target:=bottle`) and tell the Task Manager to position the base on the object as soon as Nav2
has arrived at `box` or `table` (`align_waypoints`), before the arm
starts. The state is `ALIGNING` meanwhile. Switch it off with
`align_waypoints:="['']"`.

To look for the team's pill bottle instead of the stock `bottle` class,
give the detector the trained YOLOv8 model (the `pill_bottle_best.pt` that
the training notebook downloads):

```bash
~/HCR_ws/start.sh align_target:=pill_bottle \
    align_model:=$HOME/HCR_ws/models/pill_bottle_best.pt
```

`identification/models/pill_bottle_oak.tar.xz` is the same detector
compiled for the OAK-D's own chip (a `.blob`). It only runs on the camera,
through `object_locator`, which needs the camera to itself; while
navigating, the camera belongs to the DepthAI ROS driver, so the `.pt`
is the one to use here.

Save the reference once per pick-up pose: drive the base to where the arm
picks well, with the object in view, then

```bash
ros2 service call /object_approach/capture_reference std_srvs/srv/Trigger
```

The task fails at that step with `NO_REFERENCE` (none saved),
`OBJECT_LOST` (not seen for 5 s), `TIMEOUT` (60 s) or
`ALIGN_SERVER_UNAVAILABLE` (`object_approach` not running). The heading
is not changed: only the sideways offset and the depth are corrected.

The target depth lives in `~/.ros/mlkdrg_object_reference.yaml`. The
controller acts on the median of recent detections, rejects outliers,
holds still when the object is not seen, moves at most 4 cm/s, never
closer than 0.30 m, and any drive key overrides it (twist_mux input
`/cmd_vel_object`, priority 40).
