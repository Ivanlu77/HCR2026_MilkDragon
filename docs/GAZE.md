# Gaze: which table the user means

When the user says "bring me that", the robot looks at where their eyes point.
The gaze program in [`gaze/`](../gaze/README.md) (oakd-gaze, brought in with
`git subtree`) measures head pose and eye gaze with the OAK-D and decides which
table of a field model (`gaze/field.json`) the user is looking at. The ROS side
joins that answer with the spoken command.

## How a command with gaze goes

Gaze needs an OAK-D to itself: it crops the eyes out of the full 4056x3040
sensor image on the camera, which the driver's topics cannot give. The robot
has two OAK-Ds, told apart by serial number in `mlkdrg_control/oak_devices.py`:

| Camera | Plugged in | Used by |
|---|---|---|
| `NAV_OAK` | behind the USB hub | the DepthAI ROS driver (`config/oakd_slam.yaml`, `driver.i_device_id`), `oakd_pointcloud`, the arm's head camera (`so101_bridge`) |
| `GAZE_OAK` | directly | `gaze.py --device`, started by `gaze_node` |

Each program opens its camera by serial: "the first free one" would be the
other camera whenever its own is busy. `gaze_node` runs in one of three modes
(`mode` in `/gaze/state`, shown on the console):

- **on_demand** (the default: `start.sh` without `--gaze`, `keep_open:=false`): gaze starts on any
  wake word, while the base turns to the user, and stops once the command is
  decided (`/gaze/release`, before the task drives) or the robot stops
  listening. `open_on_request:=true`: start only for "Hey Nailong".
  `warm_camera` (default true) keeps the camera open and only starts and
  stops tracking: about 0.1 s to start instead of 3-7 s, for about 15 % of a
  core between commands. Turned off on a USB 2 link. Also the fallback of
  `always` when a camera links at USB 2.
- **always** (`keep_open:=true`; `start.sh --gaze`, `gaze_always:=true`): both cameras on USB 3, so both run at once;
  the gaze session stays open and `/gaze/decide` takes the frames since the
  robot began to listen. `/gaze/release` answers at once: nothing was taken.
  Costs about one CPU core all the time on the Jetson.
- **lent**: one camera for both (`device:=''` or the same as `nav_device`).
  Navigation owns it; while the robot listens it stands still facing the user
  and needs neither the map nor obstacle detection, so the camera is lent to
  gaze for that time:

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

### Two wake words: words or a look

The wake word says what the robot waits for. The gaze camera opens for
both (during the turn) and closes before the task drives; "Hey Nailong"
skips speech-to-text:

| Wake word | Waits for | Gaze camera | Speech-to-text |
|---|---|---|---|
| "Milk Dragon" | a spoken command (+ where the user looked) | opens | yes |
| "Hey Nailong" | a look at a table | opens | no (`look_only`) |

After "Hey Nailong" the left table held for 2 s without a break is
`TURN_OFF_LIGHT`, the right table `THROW_TRASH`. Without gaze running
(`use_gaze` false) "Hey Nailong" falls back to words. Settings: `voice_node`
`gaze_wake_words` (`['hey_nailong']`, the openWakeWord model names),
`look_only` (true; false also listens to words and joins them with the look).

```text
wake word ─► turn to the user ──► LISTENING (beep) ───────────────► task drives
              gaze_node opens       gaze_node: left/right held 2 s
              the camera            ─► /gaze/dwell {"table": "left"}
                                    voice_node: stops listening,
                                      /gaze/release (camera closes),
                                      /task/submit TURN_OFF_LIGHT
```

- Only frames after the turn (from LISTENING on) count. Looking at another
  table restarts the 2 s; a blink or a lost face shorter than 0.5 s (or 2.5
  frames, when gaze runs slower than 5 fps) does not.
- Nothing is transcribed while waiting for a look; the wake word and "stop"
  are still heard.
- No look within `gaze_hold_s` (15 s) from when the gaze camera is watching
  (it takes 3-9 s to open), or within `gaze_max_s` (28 s) of the beep, ends
  the listening and closes the camera.
- With no turn toward the user since the wake word, a robot heading more than
  `max_unturned_offset_deg` (30) from home is taken as odometry drift: gaze
  uses the home facing and logs a warning.
- Settings: `gaze_node` `dwell_tables` (`[left, right]`), `dwell_s` (2.0);
  `voice_node` `gaze_tasks` (`['left:TURN_OFF_LIGHT', 'right:THROW_TRASH']`),
  `gaze_hold_s`, `gaze_max_s`; `gaze_node` `max_unturned_offset_deg`.
- Console, Run page: *Heard* "no words; looked at the left table", *Looked
  at* "left (held 2.0 s)", *Understood as* the task "[by gaze ...]".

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
- **Run page, camera card**: the camera in use. While the robot listens and
  gaze watches: the gaze picture (or the room from above), where the eyes
  point, the table, and the task the command was understood as. Otherwise the
  navigation camera, switched to the detections while lining up and picking.
- **Run page, Gaze card** (only while gaze runs): state, mode and USB link,
  the table looked at right now, and a link to the gaze page.
- **System page**: a *Gaze* row in Software; an error with the fix when
  `gaze.py` exits (usually MediaPipe or the models not installed).

## Interfaces

| Name | Type | Purpose |
|---|---|---|
| `/gaze/decide` | `xlerobot_interfaces/GazeDecision` | table looked at most in a time window |
| `/gaze/release` | `std_srvs/Trigger` | lent: close the session, restart the driver, answer once its images arrive; own camera: answer at once |
| `/gaze/dwell` | `std_msgs/String` (JSON) | a table of `dwell_tables` looked at for `dwell_s` while listening (once per listening) |
| `/gaze/state` | `std_msgs/String` (JSON) | session, current table, person and robot facing (10 Hz) |
| `/oak/stop_camera`, `/oak/start_camera` | `std_srvs/Trigger` | the DepthAI ROS driver's own services, called by `gaze_node` |

`gaze_node` parameters: `device` / `nav_device` (the serials in `oak_devices.py`), `keep_open` (false), `warm_camera` (true), `open_on_request` (false), `dwell_tables`, `dwell_s`, `gaze_python`, `port` (8091), `faces` (2), `fps` (10; gaze.py caps it at 15),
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
- [ ] CPU on the Jetson: MediaPipe at 10 fps alongside speech-to-text
      (`gaze_node` `fps` up to 15 if tracking lags; gaze.py clamps anything higher to 15).
