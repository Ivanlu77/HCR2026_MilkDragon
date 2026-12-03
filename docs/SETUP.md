# Setup on a new computer

One-time installation for Ubuntu 24.04, ROS 2 Jazzy and Python 3.12. Use a
graphical desktop: RViz, the keyboard window and the console need one.

Workspace layout when done:

```text
~/HCR_ws/
├── src/HCR2026_MilkDragon/   this repository
├── venv/                     Python venv: motor SDK, speech models, LeRobot
├── .env                      optional API keys
├── start.sh                  link to src/HCR2026_MilkDragon/scripts/start.sh
└── build/ install/ log/      created by colcon
```

The venv must be `~/HCR_ws/venv`: the launch files look for it there.

## In one go: `setup.sh`

After installing ROS 2 Jazzy (step 1) and cloning (step 2), `setup.sh` at
the root of this repository does the rest of this page:

```bash
~/HCR_ws/src/HCR2026_MilkDragon/setup.sh           # links, folders, report
~/HCR_ws/src/HCR2026_MilkDragon/setup.sh --all     # everything below
```

| Option | Does | Steps here |
|---|---|---|
| (none) | checks that the repository is in `<workspace>/src/`; links `start.sh`, `start_arm.sh` and `set_ros_domain_10.bash` into the workspace; creates `map_sets/` and `models/`; reports what is missing | 2 |
| `--deps` | apt packages and rosdep (sudo) | 1, 4 |
| `--python` | the venv, the wheel servo SDK, voice, gaze, PyTorch, YOLO and their models | 3 |
| `--link` | `scripts/setup_link.sh`: the Ethernet cable to the arm Jetson, the clock, the udev rules, the groups (sudo) | 5 |
| `--build` | `start.sh --build-only` | 4 |

It is safe to run again: it only does what is missing. On the arm Jetson,
`setup.sh arm` sets up `~/venvs/lerobot` with the team's LeRobot fork
instead ([ARM_JETSON.md](ARM_JETSON.md)); a Jetson is `arm` by default.
Not in git, so copied by hand: the maps (`~/HCR_ws/map_sets/<name>/`), the
arm models (`checkpoints/`, on the arm Jetson) and `.env`.

The links are links, not copies: `start.sh` finds the repository from its
real path, and a `git pull` updates it.

## 1. System packages

Step by step for both computers: [README.md](../README.md#install-step-by-step). Install ROS 2 Jazzy with the
[official guide](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html),
then:

```bash
sudo apt update
sudo apt install -y git python3.12-venv python3-pip python3-colcon-common-extensions \
  python3-rosdep python3-numpy python3-opencv python3-pil gnome-terminal ffmpeg \
  libportaudio2 \
  ros-jazzy-depthai-ros-v3 ros-jazzy-rtabmap-ros \
  ros-jazzy-imu-filter-madgwick ros-jazzy-robot-localization \
  ros-jazzy-navigation2 ros-jazzy-nav2-bringup ros-jazzy-twist-mux \
  ros-jazzy-robot-state-publisher ros-jazzy-xacro \
  ros-jazzy-teleop-twist-keyboard ros-jazzy-cv-bridge ros-jazzy-rviz2
```

Jazzy uses `depthai_ros_driver_v3`; do not substitute the v2 driver.

## 2. Clone

```bash
mkdir -p ~/HCR_ws/src
git clone -b feature/arm-jetson-split git@github.com:Ivanlu77/HCR2026_MilkDragon.git \
    ~/HCR_ws/src/HCR2026_MilkDragon
~/HCR_ws/src/HCR2026_MilkDragon/setup.sh       # links start.sh, start_arm.sh into ~/HCR_ws
```

Use the branch your team is working on (`feature/arm-jetson-split` at the
time of writing).

## 3. Python environment

The nodes run on the system Python, except the ones that need extra
packages: the launch files start those with `~/HCR_ws/venv/bin/python`.

```bash
cd ~/HCR_ws
/usr/bin/python3.12 -m venv --system-site-packages venv
touch venv/COLCON_IGNORE
venv/bin/python -m pip install --upgrade pip
```

`--system-site-packages` lets the venv use Ubuntu's NumPy and the other
apt-installed Python packages. Use `/usr/bin/python3.12` explicitly: a uv or
pyenv Python earlier in `PATH` may not see them.

Install what the machine needs:

| For | Install |
|---|---|
| Wheels (always) | `venv/bin/python -m pip install ftservo-python-sdk==2.0.1` |
| Voice (`voice:=true`) | `venv/bin/python -m pip install -r src/HCR2026_MilkDragon/voice/requirements.txt`, then `venv/bin/python src/HCR2026_MilkDragon/voice/download_models.py` |
| Gaze (`--gaze`) | `venv/bin/python -m pip install mediapipe==1.1.1`, then `venv/bin/python src/HCR2026_MilkDragon/gaze/download_models.py`; see [GAZE.md](GAZE.md) |
| Object detection (YOLO) | PyTorch and ultralytics, below |

**PyTorch and YOLO.** The arm and LeRobot are not on this Jetson any more:
they are on the arm Jetson ([ARM_JETSON.md](ARM_JETSON.md)).

```bash
cd ~/HCR_ws
venv/bin/python -m pip install torch==2.11.0 torchvision==0.26.0 \
  --index-url https://download.pytorch.org/whl/cu128
# --no-deps: ultralytics would otherwise add a second OpenCV (both are cv2).
venv/bin/python -m pip install --no-deps ultralytics ultralytics-thop
venv/bin/python -m pip install matplotlib polars psutil
mkdir -p models && (cd models && ../venv/bin/python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')")
```

PyTorch is the CUDA build on every machine: it runs on the GPU where there
is one and falls back to the CPU elsewhere.


## 4. Build

Build with the system Python, not inside an activated venv:

```bash
cd ~/HCR_ws
source /opt/ros/jazzy/setup.bash
sudo rosdep init 2>/dev/null; rosdep update
rosdep install --from-paths src/HCR2026_MilkDragon \
  src/HCR2026_MilkDragon/xlerobot_interfaces \
  src/HCR2026_MilkDragon/identification \
  src/HCR2026_MilkDragon/arm_station --ignore-src --rosdistro jazzy -y
colcon build --symlink-install \
  --base-paths src src/HCR2026_MilkDragon/xlerobot_interfaces \
    src/HCR2026_MilkDragon/identification \
  --packages-select xlerobot_interfaces object_locator_interfaces \
    object_locator mlkdrg_control \
  --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3
```

`start.sh` runs this build by itself whenever the interfaces, launch files,
configuration or `setup.py` changed. Python sources are symlinked: editing a
node needs no rebuild, only a restart.

## 5. Hardware access

```bash
sudo usermod -aG dialout,plugdev "$USER"
cd ~/HCR_ws/src/HCR2026_MilkDragon
sudo cp config/80-mlkdrg-oak.rules config/99-mlkdrg-odom-mouse.rules \
  config/99-mlkdrg-respeaker.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules && sudo udevadm trigger
```

Sign out and back in for the groups, then unplug and replug the OAK-D, the
servo boards, the floor mouse and the microphone. Check:

```bash
groups                                # dialout and plugdev are listed
ls -l /dev/serial/by-id/              # wheel and arm servo boards
ls -l /dev/input/by-path/*event-mouse # floor mice, by USB port
lsusb                                 # OAK-D (03e7:...), reSpeaker (2886:001a)
```

- The wheel board is expected at
  `/dev/serial/by-id/usb-1a86_USB_Single_Serial_58CD176774-if00` with servo
  IDs 7, 8 and 9. Another board: pass `port:=...` and `wheel_ids:=[...]`.
- The arm boards are on the arm Jetson ([ARM_JETSON.md](ARM_JETSON.md)).
  The two boards look alike: do not swap the serial numbers.
- The mouse rule matches the HP USB Optical Mouse (`03f0:094a`). For another
  mouse, change the IDs in the rule before installing it. It must be the
  floor sensor, not the desktop mouse: the node grabs it exclusively.
- The OAK-D needs a USB 3 data cable and enough power.
- Only one process may own the camera, the microphone or a servo bus.

## 6. API key for understanding commands (optional)

Put the key in `~/HCR_ws/.env`; `start.sh` loads it:

```bash
GEMINI_API_KEY=...
```

| `llm:=` | Key |
|---|---|
| `gemini` (default) | `GEMINI_API_KEY` |
| `deepseek` | `DEEPSEEK_API_KEY` |
| `openai` | `OPENAI_API_KEY` |

Without a key, commands are understood by keyword rules only.

## 7. Verify

```bash
source /opt/ros/jazzy/setup.bash
source ~/HCR_ws/install/setup.bash
ros2 pkg executables mlkdrg_control
~/HCR_ws/venv/bin/python -c 'import rclpy, scservo_sdk; print("motor imports OK")'
~/HCR_ws/start.sh sim            # nothing moves; the console opens
```

`start.sh` sources everything itself. For `ros2` commands in another
terminal, source the two setup files above first, and use the same
`ROS_DOMAIN_ID` everywhere (unset means domain 0).

Next:

1. Calibrate the microphone direction: [voice/README.md](../voice/README.md).
2. Calibrate odometry, build a map and set the waypoints:
   [NAVIGATION.md](NAVIGATION.md).
3. Run: [LAUNCH_INSTRUCTIONS.md](LAUNCH_INSTRUCTIONS.md).
