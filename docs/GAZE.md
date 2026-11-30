# Gaze: which task the user means

The user can pick a task by looking at where it happens. The gaze program in
[`gaze/`](../gaze/README.md) (oakd-gaze, brought in with `git subtree`)
measures head pose and eye gaze with the OAK-D and decides which region of a
field model (`gaze/field.json`) the user is looking at. The ROS side turns
that region into a task, or joins it with the spoken command. Gaze only ever
chooses the task: where the robot drives is that task's own waypoint.

## Layout

Four regions around the robot, the person at 6 o'clock. Left and right are
from the person's view (9 o'clock, -x, is the person's left). The ids are
the contract between `field.json`, `gaze_node` and `voice_node`:

| Id | Name | Where (cm) | Task |
|---|---|---|---|
| `left` | Light switch | 9 o'clock, x -159..-83, y -77.5..77.5, side | `TURN_OFF_LIGHT` |
| `table` | Pick-from table | 12 o'clock, left half: x -83..0, y 77.5..152.5 | `FETCH_TABLE` |
| `box` | Pick-from box | 12 o'clock, right half: x 0..83, y 77.5..152.5 | `FETCH_BOX` |
| `right` | Rubbish bin | 3 o'clock, x 83..159, y -77.5..77.5, side | `THROW_TRASH` |

The split of the 12 o'clock table at x = 0 is an assumption until it is
measured on site. The two side regions carry `"side": true`: a face lost
while turned to one side holds `left` or `right`, never `table` or `box`.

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
                                  │  /task/submit ──────────────────────┘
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
| "Hey Nailong" | a look at one of the four regions | opens | no (`look_only`) |

After "Hey Nailong" a region held for 2 s without a break submits its task
(see [Layout](#layout)): `left` `TURN_OFF_LIGHT`, `right` `THROW_TRASH`,
`table` `FETCH_TABLE`, `box` `FETCH_BOX`. A fetch needs an object or a
description, so a fetch chosen by a look alone is sent with object `''` and
description `chosen by gaze`, and the robot says "Fetching it from the
table." or "Fetching it from the box." Without gaze running
(`use_gaze` false) "Hey Nailong" falls back to words. Settings: `voice_node`
`gaze_wake_words` (`['hey_nailong']`, the openWakeWord model names),
`look_only` (true; false also listens to words and joins them with the look).

```text
wake word ─► turn to the user ──► LISTENING (beep) ───────────────► task drives
              gaze_node opens       gaze_node: a region held 2 s
              the camera            ─► /gaze/dwell {"table": "left"}
                                    voice_node: stops listening,
                                      /gaze/release (camera closes),
                                      /task/submit TURN_OFF_LIGHT
```

- Only frames after the turn (from LISTENING on) count. Looking at another
  region restarts the 2 s; a blink or a lost face shorter than 0.5 s (or 2.5
  frames, when gaze runs slower than 5 fps) does not.
- Nothing is transcribed while waiting for a look; the wake word and "stop"
  are still heard.
- No look within `gaze_hold_s` (15 s) from when the gaze camera is watching
  (it takes 3-9 s to open), or within `gaze_max_s` (28 s) of the beep, ends
  the listening and closes the camera.
- With no turn toward the user since the wake word, a robot heading more than
  `max_unturned_offset_deg` (30) from home is taken as odometry drift: gaze
  uses the home facing and logs a warning.
- Settings: `gaze_node` `dwell_tables` (`['left', 'right', 'table', 'box']`),
  `dwell_s` (2.0); `voice_node` `gaze_tasks` (`['left:TURN_OFF_LIGHT',
  'right:THROW_TRASH', 'table:FETCH_TABLE', 'box:FETCH_BOX']`),
  `gaze_hold_s`, `gaze_max_s`; `gaze_node` `max_unturned_offset_deg`.
- Console, Run page: *Heard* "no words; looked at ...", *Looked at* "left
  (held 2.0 s)", *Understood as* the task "[by gaze ...]".

### Words and gaze together (`mlkdrg_control/gaze_fusion.py`)

Gaze chooses the task, never a place, and the words win:

| Said | Gaze | Task |
|---|---|---|
| "the cup from the **table**" | anything | `FETCH_TABLE`, as said (eyes on `box` are noted in the log) |
| "the cup from the **box**" | anything | `FETCH_BOX`, as said (eyes on `table` are noted in the log) |
| "give **that** to me", "I want **that one**", "can I have that" | `table` | `FETCH_TABLE`, described by the words |
| the same | `box` | `FETCH_BOX` |
| "**the red one** over there", "the bottle next to the cup" (LLM on) | `table` / `box` | that fetch, with the object or features the LLM heard |
| a request like the above | `left`, `right` or nothing | not understood: the robot asks |
| "not that one", "I don't need that", "never mind", "I need a minute" | anything | not a fetch |
| "turn off the light", "throw this away", ... | anything | unchanged |

A look at `left` or `right` never changes a spoken command. Two ways use the
look:

- **The LLM** (when on) gets a line after the words saying which of `table` and
  `box` the user looked at (`gaze_fusion.hinted_ask`). It then picks that fetch
  for a request that does not say where. With no real object named (or a
  stand-in such as "object"), the spoken words become the description. If the
  words name no place, the console shows *by gaze*.
- **Keyword rules** (no LLM, or it failed or did not understand): a request with
  a fetch verb (`FETCH_VERBS`: bring, get, fetch, grab, ...) or asking words
  (`WANT_WORDS`: want that, can I have it, I'd like this, that one, the red
  one, ...) takes the look. This also backs up an LLM that did not understand.
  Refusals (not, don't, never mind, ...), other tasks (light, bin, ...) and
  named places never take the look, and a refusal is sent to the LLM without
  the hint.

The answer is the region looked at in most frames while the user spoke
(`share` at least 40 %, at least 3 frames; `gaze_wait_s` more for a clear one).
A ray towards the 12 o'clock table crosses the robot (`via_robot`): looking at
the robot and at `table` or `box` look the same.

### No location

Every task drives to its own waypoint: `light_switch`, `rubbish_bin`,
`table` or `box`. The voice node always sends `SubmitTask.location` `''`;
the Task Manager's `table_waypoints` is empty by default, so any other value
is refused with `INVALID_LOCATION`.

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
   waypoint and home heading: the four regions (including where the 12
   o'clock table splits into `table` and `box`), robot centre, camera
   position and `camera.facing_deg` (see "Which table" in the [gaze README](../gaze/README.md)).
   `gaze_node` takes the robot's heading from TF (`map`, else `odom`) relative
   to the `home` waypoint's yaw, so the field turns with the robot when it
   turns to the user. Check with `python gaze/field.py`.

3. **Waypoints.** Gaze needs no waypoints of its own: the tasks use
   `light_switch`, `rubbish_bin`, `table` and `box` from the map set (Map
   workspace of the console), as without gaze.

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

- **Run page, This run**: *Looked at* (the `/gaze/decide` answer) and, for
  a fetch, *Fetch from* (pick-from table or box, and whether the words, the gaze
  or the default chose it: the voice node's `Table: <region> |
  words/gaze/default` line, region `table` or `box`).
- **Run page, camera card**: the camera in use. While the robot listens and
  gaze watches: the gaze picture (or the room from above), where the eyes
  point, the region, and the task the command was understood as. Otherwise the
  navigation camera, switched to the detections while lining up and picking.
- **Run page, Gaze card** (only while gaze runs): state, mode and USB link,
  the region looked at right now, and a link to the gaze page.
- **System page**: a *Gaze* row in Software; an error with the fix when
  `gaze.py` exits (usually MediaPipe or the models not installed).

## Interfaces

| Name | Type | Purpose |
|---|---|---|
| `/gaze/decide` | `xlerobot_interfaces/GazeDecision` | region looked at most in a time window |
| `/gaze/release` | `std_srvs/Trigger` | lent: close the session, restart the driver, answer once its images arrive; own camera: answer at once |
| `/gaze/dwell` | `std_msgs/String` (JSON) | a region of `dwell_tables` looked at for `dwell_s` while listening (once per listening) |
| `/gaze/state` | `std_msgs/String` (JSON) | session, current region, person and robot facing (10 Hz) |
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
