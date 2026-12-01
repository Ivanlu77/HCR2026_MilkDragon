# Object identification with the OAK-D (ROS 2)

Find objects with a Luxonis **OAK-D** camera and report where they are
relative to the camera, in metres. A YOLO detector runs on the camera
itself; stereo depth gives the distance.

- **Live view in a web browser:** video with boxes and coordinates, plus a
  table that updates continuously (`http://localhost:8080`).
- **On request:** a ROS 2 service returns the objects in the next frame and
  saves that frame to `~/photos/detections/<object>/`.
- **Continuous topic** for robot code: every object in every frame.
- **Photo capture** service for collecting training photos.
- **Custom objects:** label photos automatically and train your own detector
  in Google Colab (free GPU), then install it with one command.

Coordinates are **metres from the camera: x forward, y left (+) / right (-),
z up (+) / down (-)**.

| Folder | ROS 2 package |
| --- | --- |
| [`object_locator/`](object_locator/) | Camera node, command-line tools, training tools, full reference [README](object_locator/README.md) |
| [`object_locator_interfaces/`](object_locator_interfaces/) | Messages and services (`DetectedObject`, `DetectedObjectArray`, `LocateObject`, `CapturePhoto`) |

These packages are independent of the rest of this repository and of the
`mlkdrg_control` package on other branches.

## Requirements

- A Luxonis OAK-D on a **USB 3** port (developed with the OAK-D BW1098OBC).
  Only one program can use the camera at a time.
- **Ubuntu 24.04** with **ROS 2 Jazzy** and **Python 3.12**. A VirtualBox
  VM works: pass the camera through with **Devices → USB**, use the USB 3.0
  (xHCI) controller, and give the VM several CPU cores.
- Internet the first time the node starts (it downloads the default model
  from the Luxonis model zoo and caches it).

## 1. Install system packages

Install ROS 2 Jazzy first, following the
[official guide](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html)
(`ros-jazzy-desktop` or `ros-jazzy-ros-base`). Then:

~~~bash
sudo apt update
sudo apt install -y git python3.12-venv python3-colcon-common-extensions \
  python3-pytest eog zip
~~~

Let normal users open the OAK-D (needed once per computer), then unplug and
replug the camera:

~~~bash
echo 'SUBSYSTEM=="usb", ATTRS{idVendor}=="03e7", MODE="0666"' | \
  sudo tee /etc/udev/rules.d/80-movidius.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
~~~

## 2. Get the code

The packages live on the `identification` branch. Clone it into a colcon
workspace's `src/` folder (`~/HCR_ws` is used throughout):

~~~bash
mkdir -p ~/HCR_ws/src
git clone --branch identification --single-branch \
  git@github.com:Ivanlu77/HCR2026_MilkDragon.git ~/HCR_ws/src/hcr_identification
~~~

Use the HTTPS URL (`https://github.com/Ivanlu77/HCR2026_MilkDragon.git`)
if GitHub SSH keys are not set up. Other packages may share the same
`~/HCR_ws/src`; colcon finds these two inside `identification/`.

## 3. Create the Python environment

The camera node runs with a virtual environment at **`~/HCR_ws/venv`** that
holds DepthAI and OpenCV. If that venv already exists (for example from the
MilkDragon ROS setup), just run the `pip install` line inside it.

~~~bash
cd ~/HCR_ws
python3.12 -m venv venv
touch venv/COLCON_IGNORE
venv/bin/pip install --upgrade pip
venv/bin/pip install depthai==3.11.0 opencv-python-headless==4.13.0.92 numpy==2.2.6
~~~

These are the versions this was developed with. If the venv is somewhere
else, start the node with `venv_python:=/path/to/venv/bin/python`.

## 4. Build

Build with ROS's system Python, **not** the venv (run `deactivate` first if
a venv is active):

~~~bash
cd ~/HCR_ws
source /opt/ros/jazzy/setup.bash
colcon build --base-paths src --symlink-install \
  --packages-select object_locator_interfaces object_locator
source install/setup.bash
~~~

Check it:

~~~bash
ros2 pkg executables object_locator
python3 -m pytest -q src/hcr_identification/identification/object_locator/test
~~~

The first should list `install_model`, `locate_object`, `object_locator_node`,
`take_photo` and `watch_objects`; the tests should all pass.

Run these two lines in **every new terminal** used below:

~~~bash
source /opt/ros/jazzy/setup.bash
source ~/HCR_ws/install/setup.bash
~~~

## 5. Use it

### Start the camera node

~~~bash
ros2 launch object_locator object_locator.launch.py
~~~

Wait for `Ready: /object_locator/locate ...` and
`Live view in a web browser: http://localhost:8080/`. The first start
downloads the model. Useful options:

~~~bash
ros2 launch object_locator object_locator.launch.py \
  live_target:=bottle fps:=15.0 web_port:=8080 min_confidence:=0.5
~~~

`live_target` shows one class only; `fps` is the detector rate (default 10).

### Watch live

Open **http://localhost:8080** in a browser on the same computer: video with
boxes on the left, a live coordinate table on the right. Or in a terminal:

~~~bash
ros2 run object_locator watch_objects bottle
# bottle (0.83): x  1.10  y +0.10  z -0.05 m | 1.11 m away, 0.10 m left, 0.05 m below
~~~

### Ask for an object

~~~bash
ros2 run object_locator locate_object bottle     # or no name for anything
~~~

It prints each matching object with x/y/z and distance, and saves that frame
in `~/photos/detections/<object>/` (annotated image, raw image, depth in
millimetres, and a `.json` with the numbers). From code, call the
`/object_locator/locate` service:

~~~bash
ros2 service call /object_locator/locate \
  object_locator_interfaces/srv/LocateObject "{target: 'bottle'}"
~~~

### Take photos

~~~bash
ros2 run object_locator take_photo ~/photos/my_object -p my_object -n 100 -i 2
~~~

That saves 100 colour photos (1280x720), one every 2 seconds. Add `--depth`
for depth images too.

### Topics and services

| Name | Type | What |
| --- | --- | --- |
| `/object_locator/detections` | `object_locator_interfaces/msg/DetectedObjectArray` | Objects in every frame, nearest first |
| `/object_locator/locate` | `object_locator_interfaces/srv/LocateObject` | Objects in the next frame (+ saved) |
| `/object_locator/capture` | `object_locator_interfaces/srv/CapturePhoto` | Save a photo to a folder |
| `/object_locator/live_detections` | `sensor_msgs/Image` (+`/compressed`) | Annotated live video |
| `/object_locator/live_image` | `sensor_msgs/Image` (+`/compressed`) | Plain live video |

Each `DetectedObject` has `label`, `confidence`, `position` (x forward,
y left, z up), `position_optical` (x right, y down, z forward), `distance`
and a pixel bounding box. Positions are relative to the **camera**; add the
camera's mounting offset to get them relative to the robot.

## 6. Teach it your own objects

The default model knows 80 everyday classes (person, bottle, cup, chair,
cell phone, ...). For a specific object:

**On the robot, the quick way (steps 1-4 on the laptop):** with
`start.sh` running and the object in front of the OAK-D,

~~~bash
ros2 run mlkdrg_control auto_photo trash_bin        # --dry-run: list the views, nothing moves
~~~

drives slowly around it (an arc of ±30°, three distances, the camera
turned ±10° off it) and saves one photo per view to
`~/HCR_ws/photos/trash_bin/`; between rounds it asks you to turn the
object. Do it for every object (`pill_bottle`, `cardboard_box`,
`dragon_drawing`, `trash_bin`), then label and train on the laptop:

~~~bash
~/HCR_ws/venv/bin/python object_locator/training/finetune.py --label-only   # check the previews
~/HCR_ws/venv/bin/python object_locator/training/finetune.py --install
~~~

The current model labels the objects it knows, YOLO-World the others;
training starts from the current model and saves `<names>_best.pt` to
`~/HCR_ws/models/`; `--install` names it in `config/align_slots.yaml`.

**1. Take 100+ photos per object**, each object in its own folder named
like the object (`~/photos/pill_bottle`, `~/photos/cardboard_box`, ...), using
`take_photo` above. Vary angle, distance (0.5-3 m), lighting and background,
and keep similar-looking objects out of shot.

**2. Preview the automatic labels (optional, recommended).** Photos are
boxed automatically by YOLO-World from a text description. Check the boxes
on your own computer first, with a separate venv (a few GB download):

~~~bash
cd ~/HCR_ws
python3.12 -m venv label_venv && touch label_venv/COLCON_IGNORE
label_venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
label_venv/bin/pip install ultralytics git+https://github.com/ultralytics/CLIP.git

cd ~/HCR_ws/label_venv
./bin/python ../src/hcr_identification/identification/object_locator/training/preview_labels.py \
  ~/photos --object pill_bottle="white plastic bottle" \
           --object cardboard_box="cardboard box"
eog ~/photos/label_preview/
~~~

Add one `--object name="description"` per object. It writes numbered sheets
of 20 photos and lists skipped photos. Describe what the object **looks
like** (colour, material): for a white pill bottle, `"white plastic bottle"`
boxed 95 of 100 photos where `"pill bottle"` found far fewer; `"cardboard
box"` worked as is. Delete photos with wrong boxes: move them out of
`~/photos` (e.g. to `~/photos_discarded/`) so the zip leaves them out.

**3. Zip the photo folders**, without the previews:

~~~bash
cd ~/photos && zip -r photos.zip pill_bottle cardboard_box -x '*/label_preview/*'
~~~

**4. Train in Google Colab.** Open
[colab.research.google.com](https://colab.research.google.com) (Chrome
works best), **File → Upload notebook**, and choose
`object_locator/training/train_custom_object.ipynb`. Set
**Runtime → Change runtime type → T4 GPU**. In the settings cell list the
objects with the same names and descriptions:

~~~python
OBJECTS = {
    'pill_bottle': 'white plastic bottle',
    'cardboard_box': 'cardboard box',
}
~~~

Then **Runtime → Run all** and upload the zip when asked. It auto-labels,
shows the boxes, trains YOLOv8n (about 20-40 minutes) and downloads
`<name>_best.pt` (the trained model) and, if conversion works,
`<name>_oak.tar.xz` (the camera model).

If the conversion step fails (Luxonis's converter does not always install
on Colab), convert `<name>_best.pt` at **[tools.luxonis.com](https://tools.luxonis.com)**:
YOLO version **YOLOv8**, input size **416**, platform **RVC2**. It gives a
`result.zip`. The browser may save it as `result (1).zip` if an older
one is there: rename it after the model, e.g.
`pill_bottle-cardboard_box_result.zip`.

**5. Install the model** (either file works) and restart the node:

~~~bash
ros2 run object_locator install_model ~/Downloads/pill_bottle-cardboard_box_result.zip   # or <name>_oak.tar.xz
ros2 launch object_locator object_locator.launch.py
ros2 run object_locator locate_object cardboard_box
~~~

`install_model` copies the model into [`models/`](models/) in this folder
and makes it current. Commit it there so everyone gets it with the code:

~~~bash
git add models/ && git commit -m "Add <name> model" && git push
~~~

### Trained models

| Model | Objects | Photos | Camera file | PyTorch weights |
| --- | --- | --- | --- | --- |
| **Current default** | `pill_bottle`, `cardboard_box` | 91 + 74 | [`pill_bottle-cardboard_box_oak.tar.xz`](models/pill_bottle-cardboard_box_oak.tar.xz) | [`pill_bottle-cardboard_box_best.pt`](models/pill_bottle-cardboard_box_best.pt) |

It is a YOLOv8n at 416x416, converted for the OAK-D (RVC2).
`models/current` points at the default, so a fresh checkout finds pill
bottles and cardboard boxes with no install step. The `.pt` file is not
used by the camera: it is what `mlkdrg_control`'s `object_depth` runs on
the PC while navigating (`config/align_slots.yaml`), and what to convert
again at tools.luxonis.com or to start more training from. To add a model, commit both files here
and add a row to this table.

A custom model knows **only** the objects it was trained on. To add an
object later, train again with all objects' photo folders in the zip.
Switch models with:

~~~bash
ros2 run object_locator install_model --list
ros2 run object_locator install_model --use pill_bottle-cardboard_box_oak.tar.xz
ros2 run object_locator install_model --default    # back to the 80 classes
~~~

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| Node fails to open the camera | Close other programs using the OAK-D (only one at a time); check the udev rule; replug. In a VM, pass the device through again after it re-enumerates. |
| `DepthAI is not importable` | The venv is missing or elsewhere: see step 3, or pass `venv_python:=...`. |
| `Web view off: cannot use port 8080` | Another node is running, or the port is taken: `web_port:=8081`. |
| No objects found | Keep the object 0.5-3 m away (stereo depth fails closer than ~35 cm); try `locate_object <name> -c 0.25`. |
| `rqt_image_view` shows nothing or EGL/MESA warnings | Use the web page at `http://localhost:8080` instead. The warnings mean no GPU in the VM and are harmless. |
| Colab stays on "Connecting" (`CloseEvent`) | The browser or network blocks Colab's WebSocket: use Chrome, disable tracking protection/ad blockers for Colab, or try another network. |
| Colab conversion error (`mmcv`, `tools: command not found`) | Convert `<name>_best.pt` at tools.luxonis.com as in step 4. |
| `install_model` rejects a file | It accepts an NN Archive (`.tar.xz`), a zip containing one, or a tools.luxonis.com `result.zip` (anchor-free YOLO only, e.g. YOLOv8). |

The full reference (every parameter, file formats, more detail) is in
[`object_locator/README.md`](object_locator/README.md).
