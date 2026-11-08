# oakd-gaze

Real-time head pose and eye gaze tracking with a Luxonis OAK-D, viewed in a browser.

For each person in front of the camera it gives a 3D head coordinate frame, the head's metric position from stereo
depth, which way the head points, and, for the nearest face, where the eyes look. Results stream to a web page
and to a JSON endpoint. A built-in recorder captures labelled fixations ("looking at the lens", "looking at the
cup") so you can measure accuracy or train a per-person classifier of what someone is looking at.

## How it works

- **Head pose.** MediaPipe Face Landmarker finds 478 face landmarks in a 640x360 RGB stream. About 60 landmarks on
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
- Eye gaze follows one face: the biggest in the image.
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

The page shows the camera image with the head axes and gaze ray, the full-resolution eye crop, where the head and
eyes point on the vertical plane through the camera, a top-down view, live jitter for head and eye gaze, and the
numbers.

### Coordinate frames

- **Head frame** (right-handed): origin on the nose bridge between the eyes; +X toward the person's left ear, +Y
  toward the top of the head, +Z out of the face, the direction the head points.
- **Camera frame** (OpenCV): +x image right, +y image down, +z out of the lens.
- **Angles**: yaw/pitch are 0 when facing the camera; positive yaw is toward the person's left, positive pitch is
  up, positive roll tilts the head toward the left shoulder.

### JSON

`GET /pose` returns the latest frame: per face, the head position (cm), distance, yaw/pitch/roll, head axes, where
the head's ray meets the camera plane, and for the eye-tracked face a `gaze` object with direction, angles, hit
point and per-eye angles. It also reports fps, jitter and calibration and recording state.

## Measuring accuracy and recording training data

The page's labels are in Chinese; the button and card names below are as they appear there.

1. Sit about 60 cm from the camera with light on your face, and click **Look at the lens, then click to calibrate** while
   looking into the lens.
2. Put markers at known positions, for example 20 cm left/right and 15 cm above/below the lens.
3. In the **Record** card, type a label, click **Start**, and look at that marker. Record each marker
   at least twice.
   Recordings go to `data/<timestamp>.jsonl` and are not committed: they contain people's face and eye data.
4. Analyse:

   ```bash
   python analyze.py data/*.jsonl
   ```

   For each target it prints where the head and eyes pointed and how steadily, then how well a nearest-centre
   classifier tells the targets apart on recordings it wasn't trained on, using the head alone, head + eyes from
   the 640x360 image, and head + eyes from the full-resolution crop.

## Tests

```bash
python test_head_pose.py
python test_eyes.py
```

These check the geometry and iris refinement against synthetic data and need no camera.

## Project layout

| File | |
|---|---|
| `gaze.py` | main program: camera pipeline, tracking loop, web server |
| `head_pose.py` | head pose from landmarks, depth-corrected position, smoothing |
| `eyes.py` | eye model, full-resolution iris refinement, calibration |
| `views.py` | drawing of the page's panels |
| `page.html` | web page |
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
