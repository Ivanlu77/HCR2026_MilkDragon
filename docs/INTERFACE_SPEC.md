# Task state machine and ROS 2 interfaces

How the four tasks run, and the interfaces between the modules. To install,
see [SETUP.md](SETUP.md); to run, see
[LAUNCH_INSTRUCTIONS.md](LAUNCH_INSTRUCTIONS.md).

## 1. Tasks and modules

| Task | Flow |
|---|---|
| `FETCH_BOX` | go to the box → pick onto the tray → go to the user → turn 180° → user takes the item and confirms → home |
| `FETCH_TABLE` | the same, from the table |
| `TURN_OFF_LIGHT` | go to the switch → switch off → home |
| `THROW_TRASH` | go to the user → turn 180° → user loads the tray and confirms → go to the bin → drop → home |

One task runs at a time. The tray is on the robot's back, so every hand-over
is: drive up to the user, turn 180°, wait for the user to say they are done.

```text
 Debug console (browser) ── parameters, ARM / CANCEL / CONTINUE / RESET ──┐
                                                                          │
 Voice node ── Wake.srv, SubmitTask.srv, TaskControl.srv ──►  Task Manager (state machine)
 (wake word, direction, speech, LLM)                           │              │
                                                        MoveTo.action   ArmTask.action
                                                               ▼              ▼
                                                          Navigation     Manipulation
 /robot/state ──► Task Manager ──► /task/status
```

- **Task Manager** owns the state machine. It never drives a motor: it sends
  goals and changes state on their results.
- **Voice node** hears the wake word, records, understands, and **submits the
  task**. Audio, speech-to-text and the LLM stay inside it.
- **Debug console** only sets parameters and sends control operations. It
  never wakes the robot and never submits a task.
- **Navigation** (`move_to_server`) turns in place and drives to waypoints.
  **Manipulation** runs the two arms on the arm Jetson (`arm_station`,
  [ARM_JETSON.md](ARM_JETSON.md)), or simulated (`sim_robot`).

## 2. One run, start to finish

| # | Step | Who | What happens |
|---|---|---|---|
| 0 | start | console | **Start** sets the breakpoints and the voice node's `understand` parameters, then sends `ARM`: `IDLE` → `WAIT_WAKE` |
| 1 | `turn_to_user` | voice → Task Manager | wake word → `/interaction/wake`; the base turns to the voice (`TURNING_TO_USER`) |
| 2 | `listen` | voice | beep, then record the command (`LISTENING`) |
| 3 | understand | voice | decide the task and call `/task/submit` (see below). With gaze, where the user looked can pick the task, and the camera goes back to navigation first ([GAZE.md](GAZE.md)) |
| 4… | task steps | Task Manager | the steps of that task (section 4) |

Steps 1 and 2 are the same for every task. Step 3 depends on the voice node's
parameters, which can be changed while it runs:

| `understand` | The task is |
|---|---|
| `llm` (default) | what the LLM understands from the words; keyword rules if there is no API key or the call fails |
| `manual` | always `manual_task` (with `manual_object` for a fetch), whatever is said, even silence. The LLM is not called |

In both modes "stop" and the hand-over confirmation go by the words.

**Start gate.** With `wake_needs_start` true, a wake word heard in `IDLE` is
refused with `NOT_STARTED`, and the voice node stays silent: no answer, no
beep, no recording. `ARM` is good for **one task**: when the task ends
(completed, failed or cancelled) the state is `IDLE` again. An interaction that
ends without a task (nothing heard, listening timed out) goes back to
`WAIT_WAKE`. `CANCEL` disarms. With `wake_needs_start` false, any wake word
heard in `IDLE` starts the interaction; `ARM` is allowed but not needed.
`task_manager.launch.py` sets it from `wait_for_start`, which defaults to the
value of `console`.

## 3. States

| State | Meaning | Leaves on |
|---|---|---|
| `IDLE` | nothing running | `ARM` → `WAIT_WAKE`; wake word (only if `wake_needs_start` is false); a direct `/task/submit` |
| `WAIT_WAKE` | started, waiting for the wake word. No timeout | wake word; `CANCEL` → `IDLE` |
| `TURNING_TO_USER` | base turning to the voice | turn ended, even if it failed → `LISTENING` |
| `LISTENING` | waiting for the voice node to submit | task submitted; `LISTEN_END` or 30 s timeout → `WAIT_WAKE` / `IDLE` |
| `NAVIGATING` | driving to a waypoint, or the 180° turn | goal succeeded |
| `ALIGNING` | Nav2 has arrived at one of `align_waypoints`: the base centres the detected object and holds the saved depth (`/object_approach/align`). Part of the drive's step | goal succeeded |
| `MANIPULATING` | arm working | goal succeeded with the arm stowed |
| `WAIT_LOAD` / `WAIT_TAKE` | tray facing the user | `CONFIRM`; 120 s timeout → `FAILED` |
| `RETURNING` | driving home | goal succeeded |
| `PAUSED` | at a breakpoint: nothing moves, no timeout | `CONTINUE`; `CANCEL` |
| `COMPLETED` | published once, then `IDLE` | at once |
| `CANCELED` | published once the executor confirmed it stopped, then `IDLE` | at once |
| `FAILED` | stopped with `error` set; nothing more is sent | `RESET` → `IDLE` |

What a wake word does, by state:

| State | Result |
|---|---|
| `IDLE` | `NOT_STARTED` if `wake_needs_start`; otherwise as `WAIT_WAKE` |
| `WAIT_WAKE` | turn if the direction is reliable and at least `min_turn_deg` (10°) off straight ahead and the MoveTo server is up; otherwise straight to `LISTENING` |
| `LISTENING`, or `PAUSED` after `turn_to_user` | at least `realign_min_deg` (20°) off: the first turn missed, turn again. Less: no turn. In `LISTENING` the listening timer restarts; in `PAUSED` the answer is `BUSY` |
| `WAIT_LOAD` / `WAIT_TAKE` | accepted, never turns (the tray must stay facing the user) |
| `FAILED` | `FAILED_NEEDS_RESET` |
| anything else | `BUSY`; the voice node still records so that "stop" can cancel |

## 4. Task steps

Step names are what breakpoints and `/task/status.step` use.

| Task | Steps after `turn_to_user` and `listen` |
|---|---|
| `FETCH_BOX` / `FETCH_TABLE` | `go_to_source` → `pick` → `go_to_user` → `wait_take` → `return_home` |
| `TURN_OFF_LIGHT` | `go_to_switch` → `switch_off` → `return_home` |
| `THROW_TRASH` | `go_to_user` → `wait_load` → `go_to_bin` → `drop` → `return_home` |

| Step | Goal sent |
|---|---|
| `go_to_source` | MoveTo `WAYPOINT` `box` or `table` |
| `go_to_user` / `go_to_bin` / `go_to_switch` / `return_home` | MoveTo `WAYPOINT` `user_delivery` / `rubbish_bin` / `light_switch` / `home` |
| `pick` / `drop` / `switch_off` | ArmTask `PICK_TO_TRAY` / `DROP_TRASH` / `TURN_OFF_LIGHT`, with `target_id` = the last waypoint |
| `wait_take` / `wait_load` | none: waits for `CONFIRM` |

The `user_delivery` waypoint should leave the tray within the user's
reach: there is no turn before the hand-over. The table is `TASK_FLOWS` in
`mlkdrg_control/task_fsm.py`.

## 5. Breakpoints

Two Task Manager parameters, changeable while running (the console's dots and
"Start here" set them):

| Parameter | Default | Meaning |
|---|---|---|
| `debug_pause_after` | empty | step names after which to stop in `PAUSED`. `all`: after every step. `['']` clears it |
| `debug_start_at` | `''` | start tasks at this step, skipping the earlier ones |

- A breakpoint fires after a step **succeeded**. A failed step goes to `FAILED`.
- In `PAUSED`, `step` is the step just finished. `CONTINUE` starts the next
  one; `CANCEL` ends the run. Submits are refused with `BUSY`.
- `turn_to_user`: pauses before listening, and only if the robot did turn.
  `listen`: pauses once the task is accepted, before its first step.
- `wait_load` / `wait_take` pause after `CONFIRM`. The last step never pauses.
- Skipped steps count as done (starting at `drop` assumes a loaded tray at the
  bin). The robot must really be there: nothing checks. A step that is not in
  the submitted task is refused with `UNKNOWN_START_STEP`.

```bash
ros2 param set /task_manager debug_pause_after "['go_to_source', 'pick']"
ros2 service call /task/control xlerobot_interfaces/srv/TaskControl "{operation: CONTINUE}"
```

## 6. Interfaces

All types are in the `xlerobot_interfaces` package. An empty string means "not
applicable".

| Name | Type | Direction | Purpose |
|---|---|---|---|
| `/interaction/wake` | `Wake.srv` | voice → Task Manager | wake word and its direction |
| `/task/submit` | `SubmitTask.srv` | voice → Task Manager | start a task |
| `/task/control` | `TaskControl.srv` | console, voice → Task Manager | arm, cancel, confirm, continue, reset |
| `/navigation/move_to` | `MoveTo.action` | Task Manager → navigation | waypoint, pose, turn in place |
| `/manipulation/execute` | `ArmTask.action` | Task Manager → arm Jetson | one arm operation |
| `/robot/state` | `RobotState.msg` | `robot_state` → Task Manager, arm Jetson | tray and safety observations |
| `/arm_station/status` | `ArmStationStatus.msg` | arm Jetson → `robot_state`, console | its devices, policies, arms stowed |
| `/arm/head/image/compressed` | `sensor_msgs/CompressedImage` | `arm_head_camera` → arm Jetson | the head camera for the policy |
| `/arm/head/enable` | `std_msgs/Bool` (latched) | `arm_station` → `arm_head_camera` | head pictures only while the arm is awake |
| `/arm_station/command` | `ArmCommand.srv` | console, Task Manager → arm Jetson | LOAD / START / STOP / UNLOAD; PREPARE (stow and load while driving) / SLEEP |
| `/task/status` | `TaskStatus.msg` | Task Manager → everyone | state, on every change |
| `/gaze/decide`, `/gaze/release` | `GazeDecision.srv`, `std_srvs/Trigger` | voice → gaze | which region (`left`, `table`, `box`, `right`) the user looked at; give the camera back ([GAZE.md](GAZE.md)) |

### 6.1 Wake.srv

```text
bool has_direction     # false: the direction of the voice is unknown or unreliable
float32 yaw_degrees    # relative to the robot front, counter-clockwise positive
---
bool accepted
bool turning           # true: wait for /task/status LISTENING before recording
string state           # the Task Manager's state after this call
string error           # "" / NOT_STARTED / BUSY / FAILED_NEEDS_RESET
```

| Answer | The voice module should |
|---|---|
| `accepted`, `turning` | play its answer, wait for `LISTENING`, then beep and record |
| `accepted`, not `turning` | play its answer, then beep and record |
| `NOT_STARTED` | do nothing |
| `BUSY`, `FAILED_NEEDS_RESET` | still record, but only "stop" has an effect |

### 6.2 SubmitTask.srv

```text
string task_type       # FETCH_BOX / FETCH_TABLE / TURN_OFF_LIGHT / THROW_TRASH
string object_name     # fetch tasks: what to fetch; otherwise ""
string description     # features of the object the user gave; may be ""
string location        # always "": each task drives to its own waypoint
---
bool accepted
string task_id         # task_001, task_002, ...
string error
```

Accepted in `IDLE`, `WAIT_WAKE` and `LISTENING`. Where things are comes from
the waypoint file, never from the caller. `location` could choose between
named places through the `table_waypoints` parameter, but that list is empty
by default and nothing sends a location: gaze chooses the task, not a place.

| `error` | When |
|---|---|
| `BUSY` | any other state |
| `FAILED_NEEDS_RESET` | in `FAILED` |
| `INVALID_TASK` | unknown type, or a fetch with neither `object_name` nor `description` |
| `INVALID_LOCATION` | `location` is not `''` and not in `table_waypoints` (empty by default), or the task is not `FETCH_TABLE` |
| `UNKNOWN_START_STEP` | `debug_start_at` is not a step of this task |

### 6.3 TaskControl.srv

```text
string task_id        # "" means the current task
string command_id     # not used
string operation
---
bool success
string state
string error
```

| `operation` | Effect | Valid in | `error` otherwise |
|---|---|---|---|
| `ARM` | take the next wake word: → `WAIT_WAKE` | `IDLE`, `WAIT_WAKE` | `BUSY`, `FAILED_NEEDS_RESET` |
| `CANCEL` | stop the task or the interaction, and disarm | `WAIT_WAKE`, the interaction, any task state | `NO_ACTIVE_TASK`, `TASK_MISMATCH` |
| `CONFIRM` | the user has loaded or emptied the tray | `WAIT_LOAD`, `WAIT_TAKE` | `NOT_WAITING` |
| `LISTEN_END` | no command was heard or understood: `LISTENING` → `WAIT_WAKE` / `IDLE` | always succeeds | — |
| `CONTINUE` | go on from a breakpoint | `PAUSED` | `NOT_PAUSED` |
| `RESET` | `FAILED` → `IDLE` | `FAILED` | `NOT_FAILED` |

Anything else: `UNKNOWN_OPERATION`. `CANCEL` returns at once. With a goal
running, `CANCELED` is published only when the executor confirms it stopped;
without that confirmation within `cancel_timeout_s` (5 s) the state is
`FAILED` (`STOP_NOT_CONFIRMED`). `CONFIRM` is trusted: the tray is not checked.

### 6.4 MoveTo.action

```text
string task_id
string command_id
string target_type     # WAYPOINT / POSE / TURN
string waypoint        # WAYPOINT: name in the waypoint file; otherwise ""
float64 x              # POSE: metres in the map frame
float64 y
float64 yaw_degrees    # POSE: final heading. TURN: angle to turn, counter-clockwise positive
float32 timeout_s      # 0 means the server's default
---
bool success
string error
float64 turned_degrees # TURN: measured turn; otherwise 0
---
string stage           # LOCALIZING / MOVING / TURNING
float32 distance_remaining_m    # WAYPOINT / POSE
float32 angle_remaining_degrees # TURN
int16 number_of_recoveries
```

The Task Manager only sends `WAYPOINT` and `TURN`. One goal runs at a time; a
second is rejected. Cancelling stops the base.

- **`TURN`** needs only the base: no map, no Nav2. Closed loop on the heading
  (wheel odometry, corrected by the phone compass when it publishes), 0.2 to
  0.6 rad/s, done within ±1.5°. No obstacle avoidance. Default timeout: the
  time the turn should take plus 3 s.
- **`WAYPOINT` / `POSE`** go through Nav2 `navigate_to_pose`, after RTAB-Map
  has matched the live view to the saved map (`LOCALIZING`, up to 60 s).
  Arrival is within 0.15 m and 0.20 rad. Default timeout 180 s.
- **Waypoints** are `waypoints: {<name>: {x, y, yaw_degrees}}` in the active
  map set's `waypoints.yaml` (`~/HCR_ws/map_sets/<set>/`), read again for
  every goal. They are only valid for that set's map. The tasks need `home`,
  `user_delivery`, `box`, `table`, `light_switch` and `rubbish_bin`; set them
  in the console. See [NAVIGATION.md](NAVIGATION.md).
- With `simulate_navigation` true, `WAYPOINT` and `POSE` succeed after 3 s
  without moving.

| `error` | When |
|---|---|
| `INVALID_TARGET` | bad `target_type`, no waypoint name, or a number that is not finite |
| `UNKNOWN_WAYPOINT` | not in the waypoint file, or its entry is incomplete |
| `NOT_LOCALIZED` | RTAB-Map did not localize in time |
| `NAV_UNAVAILABLE` | Nav2 is not running or not active |
| `REJECTED` / `ABORTED` | Nav2 refused the goal / could not reach it |
| `CANCELED` / `TIMEOUT` | cancelled / took longer than `timeout_s` |
| `NO_ODOMETRY` | `TURN`: no wheel odometry, or it stopped for 0.5 s |
| `INTERNAL_ERROR` | the server hit an unexpected error |

### 6.5 ArmTask.action

```text
string task_id
string command_id
string operation       # PICK_TO_TRAY / TURN_OFF_LIGHT / DROP_TRASH
string target_id       # the waypoint the robot is at
string object_name
string description
string instruction    # the sentence for the policy (config/arm_instructions.yaml)
float32 timeout_s
---
bool success
bool arms_stowed
string error
---
string stage           # CHECKING / ACTING / VERIFYING / STOWING
```

A result with `success` but `arms_stowed` false counts as failed
(`ARMS_NOT_STOWED`): the base may not move with the arm out. Navigation is only
accurate to 0.15 m and 0.20 rad, so the arm must find its target itself. The
real server is `arm_station` on the arm Jetson ([ARM_JETSON.md](ARM_JETSON.md)),
which runs the operation's policy; its errors are listed there.
`instruction` is filled in by the Task Manager from
`config/arm_instructions.yaml` (`{object}`, `{place}`); a language-conditioned
policy (SmolVLA) is given it as its task. `sim_robot` (`arm:=sim`) answers
every operation after four 0.5 s stages and publishes a simulated
`/robot/state`.

### 6.6 RobotState.msg

```text
std_msgs/Header header
string tray_state               # EMPTY / LOADED / UNKNOWN
float32 empty_stable_seconds
bool base_stopped
bool base_stopped_valid
bool arms_stowed
bool arms_stowed_valid
bool hands_clear
bool hands_clear_valid
bool departure_area_clear
bool departure_area_clear_valid
bool safety_ok
bool safety_ok_valid
```

A value counts only while its `_valid` flag is true. Read only when
`require_robot_state` is true (section 8); the state machine uses `tray_state`,
`base_stopped`, `arms_stowed` and `safety_ok`. Publish at about 10 Hz: a
message older than `max_state_age_s` (0.5 s) is treated as missing.

### 6.7 TaskStatus.msg

```text
std_msgs/Header header
string task_id
string task_type
string state               # one of the states in section 3
string step                # the step running; in PAUSED, the step just finished
string active_command_id   # nav_001, arm_002, ...; "" when no goal is running
string error
```

Published on every change with `RELIABLE` + `TRANSIENT_LOCAL` QoS, so a late
subscriber gets the latest one. `task_id` and `task_type` keep the last task
until the next `ARM` or wake word.

Errors in `FAILED`: the executor's own error (6.4, 6.5), or

| `error` | When |
|---|---|
| `NAV_SERVER_UNAVAILABLE` / `ARM_SERVER_UNAVAILABLE` | the action server was not up within 3 s |
| `REJECTED` | the server refused the goal |
| `TIMEOUT` | no result by the step's timeout plus 5 s; the goal was cancelled |
| `STOP_NOT_CONFIRMED` | a cancelled goal did not confirm that it stopped |
| `WAIT_LOAD_TIMEOUT` / `WAIT_TAKE_TIMEOUT` | the user did not confirm in time |
| `ARMS_NOT_STOWED` | the arm finished without stowing |
| `STEP_FAILED` | a goal failed without giving an error |
| `ROBOT_STATE_MISSING`, `ROBOT_STATE_STALE`, `SAFETY_NOT_OK`, `BASE_NOT_STOPPED`, `TRAY_NOT_LOADED`, `VERIFICATION_FAILED`, `TRAY_EMPTIED_IN_TRANSIT` | only with `require_robot_state` (section 8) |

## 7. Writing a voice module

`voice_node` is the implementation in this repository; a replacement has to do
the following and nothing else.

1. On a wake word, call `/interaction/wake` and act on the answer (6.1). Keep
   detecting the wake word while waiting for a command: call again, and the
   Task Manager decides whether to turn again.
2. Read the current state from `/task/status`.
3. After recording, do exactly one of:

| Heard | State | Call |
|---|---|---|
| "stop" and the like | any | `/task/control` `CANCEL` |
| "done", "taken", … | `WAIT_LOAD` / `WAIT_TAKE` | `/task/control` `CONFIRM` |
| one of the four tasks | `LISTENING` | `/task/submit` |
| noise, or not understood | `LISTENING` | none: ask the user and record again |
| silence | `LISTENING` | `/task/control` `LISTEN_END` |
| not understood | `WAIT_LOAD` / `WAIT_TAKE` | none: the robot keeps waiting |

- "Stop" must be recognised locally by keyword, so that it works without a
  network.
- Give only the task type, object name and description, never coordinates.
- Stop asking once `/task/status` is no longer `LISTENING`.
- Honour `understand` / `manual_task` / `manual_object` as in section 2: the
  console sets them as parameters of the node named `voice_node`.

`voice_node` logs every interaction to `~/.ros/mlkdrg_voice_logs/`. See
[../voice/README.md](../voice/README.md) for the voice loop itself.

## 8. Safety rules

Always enforced:

- A failed step never leads to the next one: the state stays `FAILED`, with
  the error, until `RESET`.
- Every goal and every wait for the user has a timeout.
- `CANCEL` only cancels the running goal, and waits for it to stop.
- A result that does not belong to the running goal (late or repeated) is
  ignored. Every goal has its own `command_id`.
- The base does not move after an arm result without `arms_stowed`.
- A wake word never turns the robot during a hand-over or while it works.

Only with `require_robot_state` true. The launch files turn it on with
`arm:=remote` (`robot_state` publishes `/robot/state`); otherwise it is false
and the Task Manager warns about that at start:

- The base starts only with `safety_ok` and `arms_stowed`; the arm only with
  `safety_ok` and `base_stopped`; `DROP_TRASH` only with the tray `LOADED`.
- After `PICK_TO_TRAY` the tray must read `LOADED`, after `DROP_TRASH`
  `EMPTY`, within 3 s.
- A tray that reads `EMPTY` while carrying aborts the drive.

## 9. Task Manager parameters

All can be set while running (`ros2 param set /task_manager <name> <value>`).

| Parameter | Default | Meaning |
|---|---|---|
| `wake_needs_start` | `false` (the launch file sets it from `wait_for_start`) | a wake word needs `ARM` first |
| `min_turn_deg` | 10 | a voice closer to straight ahead is not turned towards |
| `realign_min_deg` | 20 | second wake word further off than this: turn again. 0: never |
| `listen_timeout_s` | 30 | `LISTENING` without a task |
| `wait_user_timeout_s` | 120 | `WAIT_LOAD` / `WAIT_TAKE` without `CONFIRM` |
| `nav_timeout_s` / `arm_timeout_s` | 180 / 120 | sent with the goal |
| `align_waypoints` | empty (the launch files: the filled slots of `config/align_slots.yaml`) | waypoints where the fine positioning follows the drive at once. `['']` clears it |
| `align_timeout_s` | 60 | sent with the fine positioning goal |
| `table_waypoints` | empty | `<location>:<waypoint>` pairs a `FETCH_TABLE` with a `location` may drive to. Empty: any `location` but `''` is refused |
| `turn_timeout_s` | 0 | 0: the navigation server decides |
| `result_margin_s` | 5 | extra time for a result after the step's timeout |
| `cancel_timeout_s` | 5 | time for a cancelled goal to confirm it stopped |
| `precondition_timeout_s` | 3 | time for a step's start conditions and checks |
| `require_robot_state` | `false` | section 8 |
| `max_state_age_s` | 0.5 | oldest `/robot/state` that counts |
| `debug_pause_after` / `debug_start_at` | empty | section 5 |
| `log_dir` | `~/.ros/mlkdrg_task_logs` | one JSON-lines file per run, every step |

## 10. Code

| File | What |
|---|---|
| `xlerobot_interfaces/` | the interface package (`srv/`, `action/`, `msg/`) |
| `mlkdrg_control/task_fsm.py` | the state machine, no ROS; tests in `test/test_task_fsm.py` |
| `mlkdrg_control/task_manager_node.py` | connects it to ROS |
| `mlkdrg_control/voice_node.py`, `task_parser.py` | voice node; text → task |
| `mlkdrg_control/move_to_server.py`, `base_turn.py` | `/navigation/move_to` |
| `mlkdrg_control/object_depth.py`, `object_approach.py` | object detection; `/object_approach/align` |
| `mlkdrg_control/sim_robot.py` | simulated arm and `/robot/state` |
| `mlkdrg_control/robot_state.py` | `/robot/state` with the arm Jetson |
| `mlkdrg_control/arm_head_camera.py` | the head camera for the arm Jetson |
| `mlkdrg_control/arm_instructions.py`, `config/arm_instructions.yaml` | the sentence of each arm operation |
| `mlkdrg_control/debug_console.py`, `.html` | the browser console |
| `launch/task_manager.launch.py` | starts all of the above |
