# object_locator: find an object with the OAK-D and say where it is

On a service call, this node takes one colour + depth frame from the OAK-D,
detects objects in it, and returns each matching object's position relative
to the camera in metres.

- Detection runs **on the camera** (YOLOv6-nano, the 80 COCO classes, e.g.
  `person`, `bottle`, `cup`, `chair`, `laptop`, `cell phone`).
- Depth comes from the stereo pair, aligned to the colour image. The node
  takes the median depth of the middle half of each bounding box.
- It talks to the camera directly through DepthAI (like `oakd_pointcloud`),
  not through the DepthAI ROS driver.

Two packages, side by side in this repository's `identification/` folder (see [../README.md](../README.md) for setup):

| Package | Contents |
| --- | --- |
| `object_locator_interfaces` | `srv/LocateObject.srv`, `msg/DetectedObject.msg` |
| `object_locator` | `object_locator_node` (camera + service), `locate_object` (command-line client) |

## Build

With the venv **deactivated**:

~~~bash
cd ~/HCR_ws
source /opt/ros/jazzy/setup.bash
colcon build --base-paths src --symlink-install \
  --packages-select object_locator_interfaces object_locator
source install/setup.bash
~~~

The node needs DepthAI and OpenCV from `~/HCR_ws/venv`; the launch file
runs it with the venv Python automatically.

## Run

Terminal 1, start the node (only one program can use the OAK-D at a time):

~~~bash
source /opt/ros/jazzy/setup.bash
source ~/HCR_ws/install/setup.bash
ros2 launch object_locator object_locator.launch.py
~~~

The first start downloads the model from the Luxonis model zoo (internet
needed once); it is cached in `~/.cache/object_locator/models`. Wait for
`Ready: call /object_locator/locate`.

Terminal 2, ask for an object:

~~~bash
source /opt/ros/jazzy/setup.bash
source ~/HCR_ws/install/setup.bash
ros2 run object_locator locate_object bottle   # only bottles
ros2 run object_locator locate_object          # anything it recognises
ros2 run object_locator locate_object cup -c 0.3   # accept lower confidence
~~~

Or call the service directly:

~~~bash
ros2 service call /object_locator/locate \
  object_locator_interfaces/srv/LocateObject "{target: 'bottle'}"
~~~

## The answer

Each object in the response has:

| Field | Meaning |
| --- | --- |
| `label`, `confidence` | What it is and how sure the model is (0 to 1) |
| `position` | Metres from the camera: **+x forward, +y left, +z up** |
| `position_optical` | The same point as **+x right, +y down, +z forward** |
| `distance` | Straight-line distance, metres |
| `x_min` … `y_max` | Bounding box in the annotated image, pixels |

Objects are sorted nearest first. `success` is false when nothing matched;
`message` then says why (for example, an object seen but with no valid
depth). Unknown class names are rejected with the list of valid ones.

Positions are relative to the colour camera, not the robot. To get them in
`base_link`, add the camera mount transform (see the main README's SLAM
section for this robot's mount).

## Images

Each call publishes the frames it used:

- `/object_locator/annotated_image` (`bgr8`): colour with boxes and coordinates
- `/object_locator/depth_image` (`16UC1`): depth in millimetres, 0 = no data

View them with `ros2 run rqt_image_view rqt_image_view`.

Every call that **finds** something is also saved, one folder per object,
in `~/photos/detections/<label>/`, e.g. `~/photos/detections/pill_bottle/`:

| File | Contents |
| --- | --- |
| `pill_bottle_<time>.png` | Colour image with boxes and coordinates |
| `pill_bottle_<time>_raw.png` | The same image without drawings |
| `pill_bottle_<time>_depth_mm.png` | Depth, 16-bit millimetres |
| `pill_bottle_<time>.json` | Every object found: label, confidence, x/y/z, distance, box |

Change the folder with `detections_dir:=/some/path`, or turn it off with
`detections_dir:=''`. The training tools ignore any `detections` folder. To also save them
as PNG files on every call:

~~~bash
ros2 launch object_locator object_locator.launch.py save_dir:=$HOME/object_shots
~~~

## Parameters

| Launch argument | Default | Meaning |
| --- | --- | --- |
| `model` | `yolov6-nano` | Luxonis model zoo name |
| `fps` | `10.0` | Detector frame rate |
| `min_confidence` | `0.5` | Default threshold when a call passes 0 |
| `save_dir` | empty | Save images from each call here |
| `frame_id` | `oak` | `header.frame_id` of the response |

The node also has `depth_min_mm` (100), `depth_max_mm` (10000) and `timeout`
(3.0 s) parameters. Stereo depth on the OAK-D is unreliable closer than
about 35 cm and on plain, untextured surfaces.

## Real-time detection

The detector runs continuously, and every frame's results are published:

| Topic | Contents |
| --- | --- |
| `/object_locator/live_detections` (`/compressed`) | Video with boxes, label, confidence and x/y/z drawn on |
| `/object_locator/detections` | `DetectedObjectArray`: every object in the frame, nearest first (empty when none) |

The easiest way to watch is the node's built-in web page: open
**http://localhost:8080** in a browser on the same computer. It shows the
video with boxes and a table of coordinates that updates five times a
second (no rqt needed). `http://localhost:8080/objects.json` gives the same
numbers as JSON. Change the port with `web_port:=8081`, or turn it off with
`web_port:=0`. The page is only reachable from this computer.

~~~bash
ros2 run object_locator watch_objects pill_bottle  # live coordinates in the terminal
ros2 run rqt_image_view rqt_image_view             # or: /object_locator/live_detections
~~~

`watch_objects` refreshes one line, e.g.
`pill_bottle (0.83): x  1.10  y +0.10  z -0.05 m | 1.11 m away, 0.10 m left,
0.05 m below`; add `--log` for one line per update. Use
`live_target:=pill_bottle` at launch to show only that class, and `fps:=15.0`
for a faster detector (the default is 10). The video is only drawn while
someone watches it.

## Live view

While the node runs it streams the camera on
`/object_locator/live_image` (640 px wide, 10 fps) and as JPEG on
`/object_locator/live_image/compressed`. It only does the work while
something is watching:

~~~bash
ros2 run rqt_image_view rqt_image_view /object_locator/live_image/compressed
~~~

The compressed topic is much lighter and smoother in the VM. Change the
rate with `live_fps:=5.0`, or turn it off with `live_fps:=0.0`.

## Take photos

`/object_locator/capture` (`object_locator_interfaces/srv/CapturePhoto`)
saves the next colour frame as a 1280x720 PNG into the folder you give:

~~~bash
ros2 run object_locator take_photo ~/photos/mug              # one photo
ros2 run object_locator take_photo ~/photos/mug -p mug -n 50 -i 1.0
ros2 run object_locator take_photo ~/photos/mug --depth      # + depth PNGs
~~~

`-n 50 -i 1.0` takes 50 photos one second apart: move the object or the
camera between shots to build a training set, then zip the folder. With no
folder, photos go to the `photo_dir` launch argument
(`~/object_locator_photos` by default). The service directly:

~~~bash
ros2 service call /object_locator/capture \
  object_locator_interfaces/srv/CapturePhoto \
  "{folder: '~/photos/mug', prefix: 'mug', include_depth: false}"
~~~

Folders must be absolute or start with `~`; missing ones are created. The
prefix may only use letters, digits, `-` and `_`.

## Train it to find your own object

The default model only knows the 80 COCO classes. To teach it your own
objects (one or several), collect photos and train in Google Colab (free
GPU). The trained model knows **only** the objects it was trained on; to
add another object later, train again with every object's photos.

1. **Collect 100-500 photos per object**, one folder per object named like
   the object, e.g. `~/photos/pill_bottle` and `~/photos/cardboard_box`:

   ~~~bash
   ros2 run object_locator take_photo ~/photos/pill_bottle -p pill_bottle -n 100 -i 2
   ~~~

   Vary the angle, distance (0.5-3 m), lighting and background; keep other
   similar-looking objects out of shot.
2. **Preview the automatic boxes on the VM (optional, recommended):**

   ~~~bash
   cd ~/HCR_ws/label_venv
   ./bin/python ../src/hcr_identification/identification/object_locator/training/preview_labels.py ~/photos \
     --object pill_bottle="white plastic bottle" \
     --object cardboard_box="cardboard box"
   eog ~/photos/label_preview/
   ~~~

   It writes numbered sheets of 20 photos and lists skipped photos. Delete
   bad photos, or try another description, before training.
   (`~/HCR_ws/label_venv` is a separate venv with `ultralytics`.)
3. **Zip the photo folders** (without the previews):

   ~~~bash
   cd ~/photos && zip -r photos.zip pill_bottle cardboard_box -x '*/label_preview/*'
   ~~~

4. **Open the notebook in Colab:** go to
   [colab.research.google.com](https://colab.research.google.com),
   **File → Upload notebook**, and choose
   `~/HCR_ws/src/hcr_identification/identification/object_locator/training/train_custom_object.ipynb`.
   Set **Runtime → Change runtime type → T4 GPU**.
5. **Edit `OBJECTS` in the settings cell**, using the same names and
   descriptions as the preview:

   ~~~python
   OBJECTS = {
       'pill_bottle': 'white plastic bottle',
       'cardboard_box': 'cardboard box',
   }
   ~~~

   Then **Runtime → Run all** and upload the zip. Every photo is searched
   for every object; a photo in an object's folder is used only if that
   object is found in it.
6. Training (YOLOv8n) and conversion take about 20-40 minutes, plus
   roughly 10-20 minutes per extra 100 photos; the browser then downloads
   `<names>_oak.tar.xz`.
7. **Install it on the VM** and restart the node:

~~~bash
ros2 run object_locator install_model ~/Downloads/pill_bottle-cardboard_box_oak.tar.xz
ros2 launch object_locator object_locator.launch.py
ros2 run object_locator locate_object pill_bottle
~~~

The node's `model` setting defaults to `auto`: the installed model if there
is one, otherwise `yolov6-nano`. A custom model only knows its own object.
Manage installed models with:

~~~bash
ros2 run object_locator install_model --list
ros2 run object_locator install_model --use pill_bottle-cardboard_box_oak.tar.xz
ros2 run object_locator install_model --default    # back to the 80 classes
~~~

Models are stored in this repository's [`identification/models/`](../models/)
folder, next to this package, and committed with the code. The default is
[`../models/pill_bottle-cardboard_box_oak.tar.xz`](../models/pill_bottle-cardboard_box_oak.tar.xz)
(`pill_bottle` and `cardboard_box`); see the trained-models table in
[../README.md](../README.md). `models/current` (a symlink) names the one
the node loads. This needs a
`colcon build --symlink-install` (the build command above). Set
`OBJECT_LOCATOR_MODELS_DIR` to use another folder; if neither exists, the
node falls back to `~/.local/share/object_locator/models/`.

## Tests

~~~bash
cd ~/HCR_ws/src/hcr_identification/identification/object_locator && python3 -m pytest -q test
~~~
