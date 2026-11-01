# oakd-gaze

Real-time head pose tracking with a Luxonis OAK-D, viewed in a browser.

For each person in front of the camera it gives a 3D head coordinate frame, the head's metric position from stereo
depth, and which way the head points. Results stream to a web page and to a JSON endpoint.

## How it works

- **Head pose.** MediaPipe Face Landmarker finds 478 face landmarks in a 640x360 RGB stream. About 60 landmarks on
  rigid parts of the face (forehead, eye corners, nose, cheekbones) are matched to MediaPipe's canonical 3D face
  with PnP, using the OAK-D's factory calibration.
- **Metric position.** PnP alone assumes an average-sized face. Stereo depth aligned to the RGB image gives the real
  distance, which also tells us this person's face size.
- **Where the head points.** A ray from between the eyes along the face direction is intersected with the vertical
  plane through the camera.

## Status and limitations

This is a research prototype.

- Head angles have not been checked against a ground-truth reference (for example a protractor or motion capture).
- Faces turned more than about 60 degrees away from the camera are not detected.

## Hardware

Luxonis OAK-D (developed on board BW1098OBC) on a USB 3 port. Runs at about 30 fps.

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

The page shows the camera image with the head axes, where each head points on the vertical plane through the
camera, a top-down view, and the numbers.

### Coordinate frames

- **Head frame** (right-handed): origin on the nose bridge between the eyes; +X toward the person's left ear, +Y
  toward the top of the head, +Z out of the face, the direction the head points.
- **Camera frame** (OpenCV): +x image right, +y image down, +z out of the lens.
- **Angles**: yaw/pitch are 0 when facing the camera; positive yaw is toward the person's left, positive pitch is
  up, positive roll tilts the head toward the left shoulder.

### JSON

`GET /pose` returns the latest frame: per face, the head position (cm), distance, yaw/pitch/roll, head axes, where
the head's ray meets the camera plane, and whether the distance came from stereo depth. It also reports the frame
rate.

## Tests

```bash
python test_head_pose.py
```

These check the geometry against synthetic data and need no camera.

## Project layout

| File | |
|---|---|
| `gaze.py` | main program: camera pipeline, tracking loop, web server |
| `head_pose.py` | head pose from landmarks, depth-corrected position, smoothing |
| `views.py` | drawing of the page's panels |
| `page.html` | web page |
| `download_models.py` | fetches the MediaPipe model files into `models/` |

## Third-party components

| Component | Licence | Used for |
|---|---|---|
| [MediaPipe](https://github.com/google-ai-edge/mediapipe) Face Landmarker model and canonical face model | Apache-2.0 | face landmarks and the 3D face model (downloaded, not included) |
| [DepthAI](https://github.com/luxonis/depthai-core) | MIT | camera control, stereo depth |
| [OpenCV](https://opencv.org) | Apache-2.0 | PnP solver, image processing |
| [NumPy](https://numpy.org) | BSD-3-Clause | numerics |

## License

MIT, see [LICENSE](LICENSE).
