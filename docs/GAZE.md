# Gaze: which table the user means

When the user says "bring me that", the robot looks at where their eyes point.
The gaze program in [`gaze/`](../gaze/README.md) (oakd-gaze, brought in with
`git subtree`) measures head pose and eye gaze with the OAK-D and decides which
table of a field model (`gaze/field.json`) the user is looking at. The ROS side
joins that answer with the spoken command.

## How a command with gaze goes

The robot has one OAK-D, and navigation owns it. Gaze needs it to itself: it
crops the eyes out of the full 4056x3040 sensor image on the camera, which the
driver's topics cannot give. While the robot listens it stands still facing the
user and needs neither the map nor obstacle detection, so the camera is lent
to gaze for that time:

```text
wake word ─► turn to the user ─► LISTENING ──────────────────────────► task drives
                                  │ gaze_node:                          ▲
                                  │  /oak/stop_camera (driver lets go)  │
                                  │  gaze.py session opens, robot       │
                                  │  heading from TF                    │
                                  │ voice_node, once the words are in:  │
                                  │  /gaze/decide  (the time they were  │
                                  │                 said, +-1 s)        │
                                  │  understand: words + gaze           │
                                  │  /gaze/release ─ session closes,    │
                                  │    /oak/start_camera, wait for the  │
                                  │    first image ─────────────────────┤
                                  │  /task/submit (with location) ──────┘
```

If listening ends without a task (nothing heard, "stop"), `gaze_node` gives
the camera back by itself. A command that is not understood keeps the session
running for the second try.

### Words and gaze together (`mlkdrg_control/gaze_fusion.py`)

| Said | Gaze | Task |
|---|---|---|
| "the cup on the **left table**" | anything | `FETCH_TABLE`, location `left`: the words win |
| "the cup from the table" | right | `FETCH_TABLE`, location `right` |
| "bring me **that**" | left | `FETCH_TABLE` at `left` (otherwise: not understood, the robot asks) |
| "the cup from the box", "turn off the light", ... | anything | unchanged |

The LLM is also told where the user looked, so it can take "that one" for
`FETCH_TABLE`. Keyword rules never see that text.

The answer is the table looked at in most frames while the user spoke
(`share` at least 40 %, at least 3 frames; `gaze_wait_s` more for a clear one).
A ray towards the middle table crosses the robot (`via_robot`): looking at the
robot and at the middle table look the same.

### Location to waypoint

`SubmitTask.location` (FETCH_TABLE only) is mapped by the Task Manager's
`table_waypoints` parameter, default:

| Location (table id in `field.json`) | Waypoint | Fine positioning slot |
|---|---|---|
| `left` | `table_left` | `table_left` |
| `middle` | `table` (the usual one) | `table` |
| `right` | `table_right` | `table_right` |

## Setup

1. **Python.** Gaze runs as a child process of `gaze_node` with `gaze_python`
   (default: the workspace venv, which already has `depthai==3.11.0`):

   ```bash
   cd ~/HCR_ws
   venv/bin/python -m pip install mediapipe==1.1.1
   venv/bin/python src/HCR2026_MilkDragon/gaze/download_models.py
   venv/bin/python -c "import depthai, mediapipe, cv2; print('gaze imports OK')"
   ```

   MediaPipe can pull in a second OpenCV package; if `cv2` breaks, keep one
   (`pip uninstall opencv-contrib-python`). A separate environment works too:
   `gaze_python:=/path/to/python`.

2. **Field model.** Measure `gaze/field.json` with the robot at its `home`
   waypoint and home heading: tables, robot centre, camera position and
   `camera.facing_deg` (see "Which table" in the [gaze README](../gaze/README.md)).
   `gaze_node` takes the robot's heading from TF (`map`, else `odom`) relative
   to the `home` waypoint's yaw, so the field turns with the robot when it
   turns to the user. Check with `python gaze/field.py`.

3. **Waypoints.** Save `table_left` and `table_right` in the map set (Map
   workspace of the console), and a fine positioning distance for each slot.

4. **Start.**

   ```bash
   ~/HCR_ws/start.sh --gaze              # whole robot with gaze
   ~/HCR_ws/start.sh nomap --voice --gaze  # no navigation: the camera is free
   ```

   The gaze page is at <http://127.0.0.1:8091>. It says "Camera closed" except
   while the robot listens.

   Or from the console: System page, *Modules you can switch here*, **Gaze**.
   Switching it on starts `gaze_node` (with the workspace venv and the active
   map set's waypoints) and sets the voice node's `use_gaze`; switching it off
   does both the other way. Started with `--gaze`, the switch shows as locked.

## In the console

- **Map page**: `table_left` and `table_right` (Left / Right table) can be
  marked like the other waypoints.
- **Run page, the four tasks**: with gaze on, *Fetch from table* is only
  ready when all three tables are marked and each has its alignment
  distance saved.
- **Run page, This run**: *Looked at* (the `/gaze/decide` answer) and *Goes
  to* (which table, and whether the words, the gaze or the default chose it:
  the voice node's `Table: <location> | words/gaze/default` line).
- **Run page, Gaze card** (only while gaze runs): whether the camera is lent
  to gaze, the table looked at right now, and a link to the gaze page.
- **System page**: a *Gaze* row in Software; an error with the fix when
  `gaze.py` exits (usually MediaPipe or the models not installed).

## Interfaces

| Name | Type | Purpose |
|---|---|---|
| `/gaze/decide` | `xlerobot_interfaces/GazeDecision` | table looked at most in a time window |
| `/gaze/release` | `std_srvs/Trigger` | close the session, restart the driver, answer once its images arrive |
| `/gaze/state` | `std_msgs/String` (JSON) | session, current table, person and robot facing (10 Hz) |
| `/oak/stop_camera`, `/oak/start_camera` | `std_srvs/Trigger` | the DepthAI ROS driver's own services, called by `gaze_node` |

`gaze_node` parameters: `gaze_python`, `port` (8091), `faces` (2), `fps` (30),
`field_file`, `camera_stop_service`, `camera_start_service`,
`camera_ready_topic`, `camera_ready_timeout_s` (20), `session_states`
(`['LISTENING']`), `heading_frames` (`['map', 'odom']`), `home_yaw_deg` (NaN:
the `home` waypoint's). `voice_node`: `use_gaze`, `gaze_before_s` (0.5),
`gaze_after_s` (1.0), `gaze_wait_s` (1.5).

`gaze.py --on-demand` (what `gaze_node` starts) loads its models once and opens
the camera only between `POST /session {"active": true, "facing_deg": d}` and
`{"active": false}`. `/pose` reports `session` (`idle` / `starting` /
`running` / `error`) and `time` (unix seconds). Without `--on-demand` it runs
as before.

## Check on the robot

Tested off the robot only: unit tests, and `gaze_node` / `voice_node` against
fakes of the camera driver, the gaze program and the Task Manager. Before
relying on it:

- [ ] `/oak/stop_camera` really frees the USB device: with the robot stack up,
      `ros2 service call /oak/stop_camera std_srvs/srv/Trigger`, then
      `venv/bin/python gaze/gaze.py` must open the camera.
- [ ] After `/oak/start_camera`, RTAB-Map localizes again before the first
      drive (the console's "Localized" chip), and the EKF does not jump while
      the OAK-D IMU was off (`odom:=` modes that fuse `/oak/imu/data_filtered`).
- [ ] Time from `LISTENING` to "Gaze is watching" in the log. The user should
      still be looking while they speak; if the camera takes too long, the
      start of the command is missed.
- [ ] Turn the robot to a user at 30 deg and check the gaze page's field
      view: the robot and person must be drawn where they are.
- [ ] CPU on the Jetson: MediaPipe at 30 fps alongside speech-to-text
      (`gaze_node` `fps:=15` if needed).
