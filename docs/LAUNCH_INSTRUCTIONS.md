# Launch instructions

How to start the robot, run a task from the console and debug it step by
step. Installation is in [SETUP.md](SETUP.md); states, steps and ROS
interfaces are defined in [INTERFACE_SPEC.md](INTERFACE_SPEC.md); maps and
waypoints are in [NAVIGATION.md](NAVIGATION.md).

## 1. Start

`~/HCR_ws/start.sh` sources ROS, rebuilds when needed, checks the serial
port and the microphone, launches, and opens the console. Run it from any
directory, without sourcing anything first.

```bash
~/HCR_ws/start.sh                       # whole robot: MOTORS ENABLED
~/HCR_ws/start.sh --dry --no-voice      # whole robot, no motor writes, no voice
~/HCR_ws/start.sh nomap --hw --voice    # wake word, turn, listen; no map needed
~/HCR_ws/start.sh sim                   # rehearse the task flow; nothing moves
```

| Mode | Starts | Motors | Voice |
|---|---|---|---|
| `full` (default) | Navigation (second terminal) + Task Manager | on (`--dry`: off) | on (`--no-voice`: off) |
| `nomap` | Task Manager and base. Tasks fail at their first drive | off (`--hw`: on) | off (`--voice`: on) |
| `sim` | Task Manager with simulated navigation and arm | off (`--hw`: on) | off (`--voice`: on) |

| Option | Effect |
|---|---|
| `--lan` | Other computers on the network can open the console (section 3) |
| `--build` / `--no-build` | Force or skip the build check |
| `--no-browser` | Do not open the console page |
| `-n` | Print the launch commands without running them |
| `name:=value` | Passed to `task_manager.launch.py`; overrides the mode's defaults |

- Ctrl+C stops everything, including the navigation terminal.
- With the motors on, the script refuses to start if the wheel serial port is
  missing.
- Voice uses the computer's speaker (`speaker:=default`); pass `speaker:=''`
  for the reSpeaker's output.
- The base stops by itself 0.5 s after the last velocity command.

### Launch arguments

For `task_manager.launch.py`, directly or through `start.sh`:

| Argument | Default | Meaning |
|---|---|---|
| `enable_hardware` | `false` | `true` writes to the motors; also give `wheel_ids:=[7,8,9]` |
| `nav` | `real` | `sim`: drives to waypoints succeed after 3 s without moving. Turns stay real |
| `arm` | `local` | `remote`: the arm Jetson ([ARM_JETSON.md](ARM_JETSON.md)): head camera sent to it, `/robot/state` from `robot_state`, checked before every step (`start.sh arm:=remote`; `arm_host:=` its address). `local`: the same `arm_station` on this Jetson, arms and policy here (`start.sh arm:=local`; settings `config/arm_local.yaml`, `arm_config:=` another file; [ARM_JETSON.md](ARM_JETSON.md#local-inference-armlocal)). `sim`: simulated arm server and `/robot/state`: arm steps succeed after 2 s and nothing moves. `real`: nothing is started for the arm. `start.sh` passes `remote` on a laptop and `local` on a Jetson; the launch file's own default is `local`: without LeRobot installed `arm_station` stops at start, `/robot/state` reports the arms as unknown and the base will not drive: use `arm:=real` or `arm:=sim` then |
| `align_waypoints` | `auto` | After driving to these waypoints, position the base on the object seen there. `auto`: every filled slot of `config/align_slots.yaml` ([ROBOT_STACK.md](ROBOT_STACK.md)); `"['']"`: never |
| `voice` | `false` | Start the voice node |
| `gaze` | `false` | Lend the OAK-D to gaze while listening, to see where the user looks: light switch, pick-from table, box or rubbish bin, which picks the task (`start.sh --gaze`; [GAZE.md](GAZE.md)). `gaze_python`: the Python with DepthAI and MediaPipe (default: the venv) |
| `llm` | `gemini` | `gemini`, `deepseek` or `openai` (keys: [SETUP.md](SETUP.md)) |
| `mic_service` | `inprocess` | `inprocess`: read the sound direction in the voice node. `external`: use a running `sound_localization/server.py`. `none`: plain microphone, no turn |
| `console` | `true` | Start the browser console |
| `console_host`, `console_port` | `127.0.0.1`, `8090` | `0.0.0.0` opens the console to the network |
| `wait_for_start` | same as `console` | `true`: a wake word counts only after Start. `false`: any wake word starts a run |
| `map` | active set | Map set whose waypoints the tasks use; give navigation the same |
| `pause_after`, `start_at` | empty | Breakpoints and start step (section 4) |
| `realign_min_deg` | `20.0` | A second wake word from at least this far off straight ahead turns the robot again. `0`: never |
| `use_compass`, `phone_ip` | `true`, any | Phone compass for turn headings; accept data from one phone only |
| `use_mouse` | `true` | Floor-mouse odometry |
| `base`, `cmd_vel_topic` | `true`, `/cmd_vel` | With navigation running: `base:=false cmd_vel_topic:=/cmd_vel_turn` |
| `require_robot_state` | `false` | Check `/robot/state` interlocks before moving. Needs a real publisher |

### Whole robot by hand

What `start.sh` runs in `full` mode, in two terminals:

```bash
ros2 launch mlkdrg_control navigation.launch.py enable_hardware:=true 'wheel_ids:=[7,8,9]'
ros2 launch mlkdrg_control task_manager.launch.py \
  base:=false cmd_vel_topic:=/cmd_vel_turn voice:=true speaker:=default
```

Navigation starts the base, so the Task Manager must not (`base:=false`),
and its turns go through `twist_mux`. Velocity priority: keyboard > turns >
Nav2. Needs a map and the six waypoints (`home`, `user_delivery`, `box`,
`table`, `light_switch`, `rubbish_bin`).

The arm steps need the arm Jetson (`arm:=remote`, [ARM_JETSON.md](ARM_JETSON.md)),
or the arms and policy on this Jetson (`arm:=local`).
Without it they fail with `ARM_SERVER_UNAVAILABLE`; to test real navigation
alone, add `arm:=sim`.

## 2. Run a task

The console's **Tasks** workspace lists a run from top to bottom:

| Step | What happens |
|---|---|
| `turn_to_user` | Wake word heard; the base turns to the voice. Same for every task |
| `listen` | After the beep, the command is recorded. Same for every task |
| `understand` | The task is decided, by the switch on this row |
| the task's steps | Driving, arm work and the hand-over (see [INTERFACE_SPEC.md](INTERFACE_SPEC.md)) |

The `understand` switch:

- **Choose here**: the run does the task picked on the page (with an
  optional object for the two fetch tasks), whatever is said. No LLM call.
  Silence after the beep starts it too.
- **LLM understands**: the voice node sends what it heard to the LLM;
  without an API key, keyword rules decide. The four task buttons cannot be
  pressed: the task the LLM understood is marked there, and its steps
  appear below, once the command is understood.

"Stop", and "done" at a hand-over, always go by the spoken words.

To run:

1. Choose the mode, the task and any breakpoints.
2. Press **Start**. The state becomes `WAIT_WAKE`.
3. Say the wake word ("Hi Milk Dragon" or "Hey Nailong"). The robot answers and
   turns to you.
4. After the beep, say the command.
5. At a hand-over the robot stops with its back (the tray) to you. Load or
   empty the tray, then say the wake word and, after the beep, "done". Or
   press **User confirmed**.

Rules:

- **Without Start a wake word does nothing**: no answer, no turn, no
  recording. The log shows `Wake word ... ignored: no run was started`.
- One Start is one task. After the task ends (completed, failed or
  canceled) press Start again.
- If nothing was heard or understood, the state returns to `WAIT_WAKE`: say
  the wake word again.
- Not facing you after the turn? Say the wake word again after the beep; the
  robot turns again if you are more than `realign_min_deg` off.
- Not understood: the robot plays the ask sound and listens again, until the
  listening timeout (30 s).
- **Cancel** stops the run at any point. After a failure, clear the scene
  and press **Reset**.
- The voice node must be running (`--voice`): it hears the wake word and
  submits the task. Start reports an error without it.
- For a robot that answers any wake word without the page (a demo), launch
  with `wait_for_start:=false`. Commands are then understood as the voice
  node's `understand` parameter says (`llm` by default).

Before the first real run, calibrate the microphone direction (see
[voice/README.md](../voice/README.md)); the Task Manager must be running
without the voice node:

```bash
ros2 run mlkdrg_control direction_calibrate
```

## 3. The console

Opens at <http://127.0.0.1:8090>. The page has eight workspaces, chosen in
the rail on the left; it is in English or Chinese, light or dark with the
system.

| Area | Content |
|---|---|
| Top bar (always there) | This computer's CPU and memory, the arm Jetson's CPU and GPU while it reports (click: the Jetson workspace), modules ready, motor state (**motors live** or dry run), Task Manager state, and the two stop buttons: **Stop** (`/stop`) and **E-stop** (`/estop`, held until released on the page). See [ROBOT_STACK.md](ROBOT_STACK.md), "Stopping" |
| **Run** | For the person next to the robot: what is happening, what to do now, and the one button for it (Start, Continue, the hand-over confirmation, Reset). The run's steps, what the voice node heard and understood, the camera picture with the detections, which of the four tasks can run, the safety observations, the latest log lines |
| **Tasks** | Section 2; breakpoints in section 4. What each task still lacks: modules, waypoints, taught arm motions, saved alignment distances |
| **Map** | Map set, map, costmap, waypoints, Go; **Drive to a point** sends a pose placed on the map |
| **Manual** | Keyboard drive (its switch goes off when the workspace is left); a measured turn of 90° or 180°; the fine positioning on a detected object, by hand, and saving a place's target distance; trying one arm operation on the arm Jetson |
| **Arm** | The arm Jetson of [ARM_JETSON.md](ARM_JETSON.md), from the cable to the policy: ping, ROS link both ways, clock difference, each arm and wrist camera, the head camera at both ends, the policy of each operation, the stow pose; and the head picture it gets |
| **Jetson** | The arm Jetson itself ([ARM_JETSON.md](ARM_JETSON.md), "The Jetson page"): board and power mode, CPU per core, GPU, memory and swap, temperatures, power rails, fan, disk, the cable's speed and traffic, the clock offset, its busiest processes, and the models on its GPU |
| **Debug** | One module at a time (base, odometry, heading, OAK-D, RTAB-Map, navigation, voice, detection, arm Jetson link, safety stop, Task Manager), found in the ROS graph from its nodes: which of them run; each topic they publish or listen to, with who is at the other end, its rate, kB/s and, on a click, its latest message (pictures and point clouds are only listened to while their row is open); their services and actions, parameters and log; the module's checks and its camera. For the arm Jetson link, everything this Jetson sends it. `#debug/<module>` opens one directly, e.g. `#debug/arm_link` |
| **System** | Problems first, each with its hint; hardware (serial ports, mouse, OAK-D, microphone) and software modules with live topic rates; module switches; the settings of the robot service (`~/HCR_ws/robot.env`), with a restart where `sudo -n systemctl restart mlkdrg-robot` is allowed; the calibration tools (`direction_calibrate`, `mouse_distance_test`, `mouse_rotation_calibrate`) started from the page with their output; the log, with a problems-only filter and a search. Green: fine. Yellow: present but with a problem. Red: missing or stalled. Grey: not started |

The page before this one is still at <http://127.0.0.1:8090/classic>
(`app:=false` makes it the main page again). The page's files are in
`mlkdrg_control/console_app/`; there is no build step.

**From another computer.** Start with `--lan` (or `console_host:=0.0.0.0`)
and open the `http://<robot IP>:8090` address the terminal prints. Several
browsers may be open at once. The page has no password: anyone on the
network can drive the robot, so use trusted networks only. If the page does
not load, check that both machines are on the same subnet and that the
firewall allows the port (`sudo ufw allow 8090/tcp`).

**Keyboard drive.** Switch it on, then hold `W`/`S` (forward, back), `A`/`D`
(slide left, right), `Q`/`E` (turn left, right); several keys combine. The
on-screen keys work with mouse or touch.

- Speed limits: 0.25 m/s and 1.6 rad/s.
- The switch is off after every page load. The base stops within 0.4 s when
  the page loses focus, closes or disconnects.
- With navigation running the keys override Nav2 while held. Without it they
  write `/cmd_vel` directly: do not drive while a task is turning the base.

**Navigation panel.** Shows `/map`, the robot (black arrow) and the six
waypoints. Drag to pan, scroll to zoom.

| Control | Effect |
|---|---|
| **Place** | Press on the map where the robot should stand and drag towards where it should face. A click without a drag keeps the heading. Esc cancels |
| **Here** | Save the robot's current pose as this waypoint (more accurate than clicking) |
| **Go** / **Stop** | Drive there through the MoveTo server, as a task would. Disabled while a task runs |
| **Clear** | Delete the waypoint |
| **Costmap** | Overlay the global costmap in RViz colours |
| **Map set** + **Load** | Switch to another map with its own waypoints. RTAB-Map reloads at once if running; the robot must then find itself in the new map |

Placing only saves a pose; it never moves the robot. The `user_delivery`
pose must have the robot's **front** facing the user: the task's 180° turn
then presents the tray. Map sets and waypoint files are explained in
[NAVIGATION.md](NAVIGATION.md).

**Module switches** start and stop a module from the page. Currently: the
phone compass, with the address to enter in the phone app and whether its
data is used. A module started by a launch file is shown but locked.

## 4. Debug step by step

Every step has a name. A breakpoint pauses the run in `PAUSED` **after**
that step: the robot stands still and no timeout runs.

| Task | Steps |
|---|---|
| Before every task | `turn_to_user`, `listen` |
| `FETCH_BOX`, `FETCH_TABLE` | `go_to_source`, `pick`, `go_to_user`, `wait_take`, `return_home` |
| `THROW_TRASH` | `go_to_user`, `wait_load`, `go_to_bin`, `drop`, `return_home` |
| `TURN_OFF_LIGHT` | `go_to_switch`, `switch_off`, `return_home` |

In the console:

- In **Tasks**, click the dot left of a step to toggle its breakpoint. The
  dot on the `listen` row pauses once the task is known, before its first
  step. Breakpoints can change during a run.
- In LLM mode the task's steps are not shown before the run. To set
  breakpoints on them, put one on `understand`, then set the others while
  paused; or use Single step. Breakpoints set in Choose here mode stay.
- **Single step** pauses after every step.
- **Start here** (Choose here mode) skips the earlier steps of the task.
  The robot must already be where that step expects; nothing checks it.
- While `PAUSED`: **Continue** or **Cancel**.
- "Not ready: ..." under a step names modules it needs that are not running;
  the run will fail there.

From a terminal:

```bash
ros2 param set /task_manager debug_pause_after "['go_to_source', 'pick']"
ros2 param set /task_manager debug_pause_after "['all']"    # single step
ros2 param set /task_manager debug_pause_after "['']"       # clear
ros2 param set /task_manager debug_start_at pick            # "''" clears
ros2 service call /task/control xlerobot_interfaces/srv/TaskControl "{operation: CONTINUE}"
```

Suggested order for bringing the robot up:

| Stage | Start with | Check |
|---|---|---|
| 1. Direction and turn | `nomap --hw --voice`, breakpoint `turn_to_user` | The robot faces the speaker. If not, calibrate the direction |
| 2. Understanding | `sim --voice`, LLM mode, breakpoint on `understand` | The task shown matches what was said |
| 3. Each drive | `full arm:=sim`, single step | Position and heading at every waypoint |
| 4. Hand-over | same, breakpoint `go_to_user` | The tray is within the user's reach on arrival |
| 5. Arm | `nav:=sim`, Start here at `pick`, `drop` or `switch_off` | Place the robot by hand; only the arm works |
| 6. Whole task | no breakpoints | Runs through |

## 5. Without the console or the microphone

Service calls stand in for the voice node. Source ROS and the workspace
first, and watch `ros2 topic echo /task/status`.

```bash
T=xlerobot_interfaces/srv
# Start a run (not needed with wait_for_start:=false)
ros2 service call /task/control $T/TaskControl "{operation: ARM}"
# Wake word from 30 degrees to the left: the robot must turn LEFT
ros2 service call /interaction/wake $T/Wake "{has_direction: true, yaw_degrees: 30.0}"
# The command
ros2 service call /task/submit $T/SubmitTask "{task_type: THROW_TRASH}"
ros2 service call /task/submit $T/SubmitTask "{task_type: FETCH_TABLE, object_name: pen}"
# The user's "done" at a hand-over (WAIT_LOAD / WAIT_TAKE)
ros2 service call /task/control $T/TaskControl "{operation: CONFIRM}"
# Stop; and reset after a failure
ros2 service call /task/control $T/TaskControl "{operation: CANCEL}"
ros2 service call /task/control $T/TaskControl "{operation: RESET}"
```

A turn alone, without the Task Manager's state machine:

```bash
ros2 action send_goal /navigation/move_to xlerobot_interfaces/action/MoveTo \
  "{target_type: TURN, yaw_degrees: 180.0}"
```

If a positive angle turns the robot right, stop and fix the base's angular
velocity sign before anything else.

## 6. Logs and troubleshooting

| Log | Location |
|---|---|
| Task Manager, one JSON-lines file per run | `~/.ros/mlkdrg_task_logs/` |
| Voice node, per interaction | `~/.ros/mlkdrg_voice_logs/` |
| Every spoken command and what it became | `~/.ros/mlkdrg_voice_logs/commands.log` |
| Navigation in `full` mode without a desktop | `~/HCR_ws/log/navigation_<time>.log` |

| Symptom | Cause |
|---|---|
| Wake word ignored, `NOT_STARTED` | Start was not pressed (or send `ARM`) |
| Start: "voice node is not running" | Launch with `--voice` / `voice:=true` |
| `BUSY` | A run is in progress |
| `FAILED_NEEDS_RESET` | The last task failed: Reset |
| `UNKNOWN_WAYPOINT` | The waypoint is not set in the active map set |
| `NOT_LOCALIZED` | RTAB-Map has not recognised the place: face an area seen while mapping |
| `NAV_SERVER_UNAVAILABLE`, `ARM_SERVER_UNAVAILABLE` | That action server is not running |
| `NO_ODOMETRY` on a turn | No `/wheel/odom`: the base is not running |
| Turns clearly off | Magnetic disturbance on the compass: compare with `use_compass:=false` |
| No turn after the wake word | Direction unreliable, or less than 10° off straight ahead |
| `WAIT_LOAD_TIMEOUT`, `WAIT_TAKE_TIMEOUT` | No confirmation within 120 s |
| `UNKNOWN_START_STEP` | `debug_start_at` is not a step of that task |
| `CONTINUE` answers `NOT_PAUSED` | The run is not at a breakpoint |
| "the Task Manager is already running" | Stop the old launch: `pkill -INT -f 'ros2 launch mlkdrg_control'` |
