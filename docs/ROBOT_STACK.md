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
