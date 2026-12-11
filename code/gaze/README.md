# oakd-gaze

Real-time head pose and eye gaze tracking with a Luxonis OAK-D, viewed in a browser.

For each person in front of the camera it gives a 3D head coordinate frame, the head's metric position from stereo
depth, which way the head points, and, for the nearest face, where the eyes look. Results stream to a web page
and to a JSON endpoint. A built-in recorder captures labelled fixations ("looking at the lens", "looking at the
cup") so you can measure accuracy or train a per-person classifier of what someone is looking at.

## How it works

- **Head pose.** MediaPipe Face Landmarker finds 478 face landmarks in a 640x480 RGB stream. About 60 landmarks on
  rigid parts of the face (forehead, eye corners, nose, cheekbones) are matched to MediaPipe's canonical 3D face
  with PnP, using the OAK-D's factory calibration.
- **Metric position.** PnP alone assumes an average-sized face. Stereo depth aligned to the RGB image gives the real
  distance, which also tells us this person's face size.
- **Eye gaze.** The camera crops both eyes from the full 4056x3040 sensor image on the device, so only a few hundred
  kB per frame cross USB. Each eye is a sphere fixed in the head frame; the iris centre, back-projected onto it,
  gives the eye's direction. The iris's horizontal position is refined to subpixel precision from the iris/sclera
  edges in the full-resolution crop. Its vertical position comes from MediaPipe, because the eyelids usually hide
  the top and bottom of the iris.
- **Calibration.** Looking into the lens for one second removes each eye's fixed offset (the ~5 degree angle between
  the eye's optical axis and line of sight, plus differences in eye placement between people).

## Status and limitations

This is a research prototype.

- Real-world gaze accuracy has **not been measured yet**; use the recorder and `analyze.py` to measure it.
- On synthetic eye images, iris refinement is accurate to about 0.05 px horizontally. Real images are worse
  (lighting, glasses, reflections).
- Vertical eye angle is much less precise than horizontal, for the eyelid reason above.
- Eye gaze follows one face: the one nearest `person.position` in `field.json`. Run with `--faces 2` when
  someone else, such as whoever runs the test, is also in view.
- Faces turned more than about 60 degrees away from the camera are not detected.

## Hardware

Luxonis OAK-D (developed on board BW1098OBC) on a USB 3 port. Runs at about 31 fps.

## Setup

```bash
conda create -n oakd python=3.11
conda activate oakd
pip install -r requirements.txt
python download_models.py
```

### Linux

Allow non-root access to the camera, then replug it:

```bash
echo 'SUBSYSTEM=="usb", ATTRS{idVendor}=="03e7", MODE="0666"' | sudo tee /etc/udev/rules.d/80-movidius.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
```

### WSL2

WSL reaches USB devices through [usbipd-win](https://github.com/dorssel/usbipd-win). The OAK-D re-enumerates
after DepthAI loads its firmware (`03e7:2485` becomes `03e7:f63b`, on a different bus ID), so both must be forwarded.

1. In an administrator PowerShell, share the camera once and allow the booted device to be shared automatically:

   ```powershell
   usbipd list
   usbipd bind --busid <BUSID>
   usbipd policy add --effect Allow --operation AutoBind --hardware-id 03e7:f63b
   ```

2. Keep an auto-attach running for each bus ID, in its own terminal. Find the second one in `usbipd list` while
   DepthAI is booting the camera.

   ```bash
   "/mnt/c/Program Files/usbipd-win/usbipd.exe" attach --wsl --busid <BUSID> --auto-attach
   ```

3. Re-attaching takes several seconds, longer than DepthAI waits by default. Raise its timeouts:

   ```bash
   conda env config vars set -n oakd DEPTHAI_SEARCH_TIMEOUT=60000 DEPTHAI_CONNECT_TIMEOUT=60000 \
       DEPTHAI_BOOTUP_TIMEOUT=60000 DEPTHAI_WATCHDOG_INITIAL_DELAY=60000
   ```

## Usage

```bash
python gaze.py              # then open http://localhost:8080
python gaze.py --faces 2    # track up to two people
```

| Option | Default | |
|---|---|---|
| `--faces N` | 1 | how many people to track |
| `--no-mirror` | off | show the views unmirrored (they are mirrored like a selfie by default) |
| `--port` | 8080 | web page port; the server listens on localhost only |
| `--fps` | 30 | camera frame rate |
| `--host` | 127.0.0.1 | address the web server listens on |
| `--on-demand` | off | keep the camera closed until `POST /session {"active": true}`; see below |

On the MilkDragon robot the OAK-D also serves navigation, so `gaze_node` starts `gaze.py --on-demand`: the models load
once, and the camera is opened only between `POST /session {"active": true, "facing_deg": d}` and
`{"active": false}` (while the robot listens to someone). `/pose` then reports `session` (`idle`, `starting`,
`running`, `error`) and `time` in unix seconds. See [code/gaze/README.md#ros-integration](README.md#ros-integration).

The page shows the camera image with the head axes and gaze ray, the full-resolution eye crop, the field from above
with the region being looked at, where the head and eyes point as angles seen from the person's eyes (with each
region's span), a top-down view, live jitter for head and eye gaze, and the numbers.

### Coordinate frames

- **Head frame** (right-handed): origin on the nose bridge between the eyes; +X toward the person's left ear, +Y
  toward the top of the head, +Z out of the face, the direction the head points.
- **Camera frame** (OpenCV): +x image right, +y image down, +z out of the lens.
- **Angles**: yaw/pitch are 0 when facing the camera; positive yaw is toward the person's left, positive pitch is
  up, positive roll tilts the head toward the left shoulder.

### JSON

`GET /pose` returns the latest frame: per face, the head position (cm), distance, yaw/pitch/roll and head axes, and
for the eye-tracked face a `gaze` object with direction, angles and per-eye angles. It also reports the region being
looked at (`target`), camera tilt, fps, jitter and calibration and recording state.

## Measuring accuracy and recording training data

1. Sit about 60 cm from the camera with light on your face, and click **Look at the lens, then click to
   calibrate** while looking into the lens.
2. Put markers at known positions, for example 20 cm left/right and 15 cm above/below the lens.
3. In the **Record** card, type a label, click **Start**, and look at that marker. Record each marker at least
   twice.
   Recordings go to `data/<timestamp>.jsonl` and are not committed: they contain people's face and eye data.
4. Analyse:

   ```bash
   python analyze.py              # every recording in data/; or name the files
   ```

   For each target it prints where the head and eyes pointed and how steadily, then how well a nearest-centre
   classifier tells the targets apart on recordings it wasn't trained on, using the head alone, head + eyes from
   the 640x480 image, and head + eyes from the full-resolution crop.

## Which region is the person looking at

`field.json` models the test field: tables at 9, 12 and 3 o'clock around a free floor area, the robot in the
middle with the camera facing the person, who stands at 6 o'clock. Its `tables` list holds four gaze regions; the
ids are the contract with the robot, which maps each to a task:

| id | where | task |
|---|---|---|
| `left` | 9 o'clock table (light switch), `"side": true` | `TURN_OFF_LIGHT` |
| `table` | left half of the 12 o'clock table | `FETCH_TABLE` |
| `box` | right half of the 12 o'clock table | `FETCH_BOX` |
| `right` | 3 o'clock table (rubbish bin), `"side": true` | `THROW_TRASH` |

Left and right are from the person's view. The split between `table` and `box` at x = 0 is assumed until
measured on site.

Every frame a ray is moved into the field frame. The regions lie in different directions around the person, so
the answer is the region whose horizontal span, seen from the person's eyes, contains the ray's horizontal
direction, or the nearest one within `max_angle_deg`. Up and down only rule out the floor right in front and the ceiling (`min_pitch_deg`,
`max_pitch_deg`). The answer is in `/pose` as `target`, and the page shows it on a top-down view of the field and on
an angle chart from the person's eyes.

- **Which ray.** Eye gaze, unless the head is turned more than `eyes_max_head_yaw_deg` or the two eyes disagree by
  more than `eyes_max_disagree_deg`. Then the head's direction, with its sideways angle scaled by `head_yaw_gain`,
  because people turn the head only part of the way and the eyes do the rest. Once on the eyes, both limits are
  `eyes_hysteresis_deg` looser, so the ray doesn't flick between the two. Calibrating the eyes removes a few
  degrees of bias.
- **Steady answers.** With the camera below the face, the eyes' up/down reading barely changes between targets, so
  by default (`use_eye_pitch: false`) the eye ray takes its pitch from the head. The full-resolution iris is found in
  only some frames; frames without it use MediaPipe's iris corrected by the running difference between the two,
  and a 5-frame median removes single misreads. The current region is kept until the ray is `hysteresis_deg` past
  its edge, and a new answer must hold for `dwell_frames` frames.
- **Camera tilt and robot heading.** The OAK-D's IMU (fused gyro + accelerometer, no compass) gives the camera's
  tilt and how far the robot has turned. The robot turns in place about `robot.center`, carrying the camera, and
  must start at its home heading (`camera.facing_deg`, where `camera.position` was measured); the IMU drifts under
  0.05 degrees a minute at rest. To re-anchor, turn the robot back home and press the reset button on the page, or
  have the robot `POST /robot {"facing_deg": d}` with its own heading. `/pose` reports the heading under
  `robot`, and under `person` the bearing of the person from the robot and how far it must turn to face them
  (`turn_to_face_deg`, positive clockwise seen from above). Check the direction once: turn the robot clockwise;
  if the page says counter-clockwise, set `camera.turn_sign` to -1.
- **Exposure.** Metered on the face, so bright ceiling lights or windows behind the person don't leave the eyes too
  dark to read.
- **The robot.** It stands between the person and the 12 o'clock table. A ray that crosses the robot first still
  reports `table` or `box` behind it, flagged `via_robot`: looking at the robot and looking past it at the table
  can't be told apart. Set `robot_blocks` to report nothing instead.
- **Where the person stands.** Measured by stereo depth, anywhere in `person.region_cm` (between the side tables,
  out past the open 6 o'clock edge); faces outside it, like an operator off to the side, are ignored. Once found,
  the person is followed; with several people in the region, the followed one wins, then the one nearest the
  middle of the view. The page shows how far the person is from the robot, its camera and each table: check it
  against a tape measure once.
- **Lost face.** Looking at a side table often means turning the head more than 60 degrees, where the face is lost.
  A brief dropout keeps the current answer; a loss while turned toward a side keeps that side's region (only
  regions marked `"side": true`, so never `table` or `box`). Meanwhile
  depth around where the head was still finds a head turned away: when it shows nobody there any more, the
  answer is cleared. Where depth has no data (dark hair often gives stereo nothing to match), it is not taken as
  absence.

Field frame, in cm: origin at the centre of the free area, +x toward 3 o'clock, +y toward 12 o'clock, z up from the
floor. Angles from the camera are positive toward the person's left (9 o'clock), as elsewhere in this project.

```bash
python field.py        # where each table lies as seen from the person, distances, and how much the robot hides
```

Before use, fill in what `field.json` lists under `_unmeasured`. Tilt the camera so the person's face is near the
middle of the image: at the bottom edge it is seen from below, gets cut off for shorter people, and the eyes are
hard to read. Then check on site:

1. Stand on a marked spot and measure its distance to the robot. The page shows the measured distance and where it
   sees the person in the field.
2. Wrong sideways position: the robot's heading is off. A person on the centre line shown at x cm, d cm from the
   camera, means `camera.facing_deg` should grow by about atan(x / d) (10 cm at 57 cm is 10 degrees).
3. Wrong distance or head height: fix `camera.position` or `camera.pitch_deg`.

To measure accuracy, calibrate the eyes, then record with the region ids as labels (`left`, `table`,
`box`, `right`) and run `analyze.py` (old recordings labelled `middle` cannot be scored: it covered both `table`
and `box`). It scores the field model, which needs no training, next to the learned classifier, suggests a
`head_yaw_gain` for this person, and replays the live decision frame by frame before and after the anti-jitter changes, counting how often the reported region jumped during each recording.

## Project layout

| File | |
|---|---|
| `gaze.py` | main program: camera pipeline, tracking loop, web server |
| `head_pose.py` | head pose from landmarks, depth-corrected position, smoothing |
| `eyes.py` | eye model, full-resolution iris refinement, calibration |
| `views.py` | drawing of the page's panels |
| `page.html` | web page |
| `field.py`, `field.json` | test field model and which-region classifier |
| `analyze.py` | analysis of recorded sessions |
| `download_models.py` | fetches the MediaPipe model files into `models/` |

## Third-party components

| Component | Licence | Used for |
|---|---|---|
| [MediaPipe](https://github.com/google-ai-edge/mediapipe) Face Landmarker model and canonical face model | Apache-2.0 | face landmarks and the 3D face model (downloaded, not included) |
| [DepthAI](https://github.com/luxonis/depthai-core) | MIT | camera control, stereo depth, on-device cropping |
| [OpenCV](https://opencv.org) | Apache-2.0 | PnP solver, image processing |
| [NumPy](https://numpy.org) | BSD-3-Clause | numerics |

## License

MIT, see [LICENSE](LICENSE).

## ROS integration

The robot's gaze pipeline uses a dedicated OAK-D, selected by the serial mapping
in `mlkdrg_control/oak_devices.py`; the navigation/head camera is separate.
`gaze_node` normally opens an interaction session on a wake word, and
`gaze_fusion.py` combines the region with the spoken command. Region choices
select tasks, not navigation coordinates; each task uses its own waypoint.

| Region ID | Task |
|---|---|
| `left` | `TURN_OFF_LIGHT` |
| `table` | `FETCH_TABLE` |
| `box` | `FETCH_BOX` |
| `right` | `THROW_TRASH` |

The field geometry is in `field.json` and must be measured for the real layout.
The table/box split at x=0 was an assumption in the original notes. Main ROS
interfaces are `/gaze/open`, `/gaze/decide`, `/gaze/release` and `/gaze/state`.
Use the console to inspect live region decisions; calibrate on the actual user
before evaluating accuracy. General setup is in the [root README](../../README.md#setup-and-run).
