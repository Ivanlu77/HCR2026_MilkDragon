# HCR2026 MilkDragon (ROS 2)

This repository provides the mlkdrg_control ROS 2 package: a three-wheel
omnidirectional drive node, a keyboard-drive launch file, and a camera
subscriber. These instructions reproduce the workspace layout currently used
on Ubuntu 24.04, ROS 2 Jazzy, and Python 3.12.

The workspace layout is:

~~~text
~/HCR_ws/
├── src/
│   └── HCR2026_MilkDragon/   # this repository, ros2 branch
├── lerobot/                  # separate LeRobot source checkout
├── venv/                     # Python 3.12 virtual environment
├── build/                    # created by colcon
└── install/                  # created by colcon
~~~

Keep LeRobot and the venv at the workspace root, outside src. The launch file
expects the virtual environment to be named venv at that location.

## 1. Install system prerequisites

Install ROS 2 Jazzy on Ubuntu 24.04 first, following the
[official ROS installation guide](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html).
Then install the tools and ROS packages used by this repository:

~~~bash
sudo apt update
sudo apt install -y \
  git python3.12-venv python3-pip python3-colcon-common-extensions \
  python3-rosdep python3-opencv gnome-terminal ffmpeg \
  ros-jazzy-teleop-twist-keyboard ros-jazzy-cv-bridge ros-jazzy-sensor-msgs
~~~

The keyboard launch opens GNOME Terminal, so run it from a graphical desktop.
The camera node uses the ROS system Python, OpenCV, and cv_bridge packages.

## 2. Create the workspace and clone this repository

~~~bash
mkdir -p "$HOME/HCR_ws/src"
cd "$HOME/HCR_ws/src"
git clone --branch ros2 \
  git@github.com:Ivanlu77/HCR2026_MilkDragon.git
~~~

The clone command uses the repository's SSH remote. If GitHub SSH access is
not configured, substitute the HTTPS URL for the same repository.

## 3. Create the venv and install LeRobot

Create a Python 3.12 venv at the workspace root:

~~~bash
cd "$HOME/HCR_ws"
python3.12 -m venv venv
~~~

Clone LeRobot alongside src. The checkout below pins the revision used for
this setup (its pyproject version is 0.6.2), so its dependency extras stay
reproducible:

~~~bash
cd "$HOME/HCR_ws"
git clone https://github.com/huggingface/lerobot.git
git -C lerobot checkout dd5313e305ff7aaa5b6c7b4769d1b26650ce250b
touch lerobot/COLCON_IGNORE
source venv/bin/activate
python -m pip install --upgrade pip
~~~

This workstation uses CPU PyTorch. Install the matching CPU wheels before
LeRobot so the editable install keeps that variant:

~~~bash
python -m pip install torch==2.11.0 torchvision==0.26.0 \
  --index-url https://download.pytorch.org/whl/cpu
~~~

Install LeRobot's hardware and LeKiwi dependencies, then the separate
Feetech Python SDK required by this repository's omni_drive node:

~~~bash
cd "$HOME/HCR_ws/lerobot"
python -m pip install -e ".[hardware,lekiwi]"
python -m pip install ftservo-python-sdk==2.0.1
python -m pip check
~~~

LeRobot's Feetech extra uses rustypot; omni_drive imports scservo_sdk from
ftservo-python-sdk. Both installations are needed for this setup. For
LeRobot's recording, replay, and calibration CLI dependencies, install
the additional core_scripts extra from the same checkout:

~~~bash
python -m pip install -e ".[core_scripts,lekiwi]"
~~~

The core_scripts step is optional for the ROS keyboard drive. Training
dependencies are separate; see the
[LeRobot installation guide](https://huggingface.co/docs/lerobot/main/en/installation).

## 4. Install ROS dependencies and build the package

Build the ROS package with the system ROS Python. Leave the venv first:

~~~bash
deactivate
cd "$HOME/HCR_ws"
source /opt/ros/jazzy/setup.bash
~~~

Initialize rosdep if this machine has not done so yet, then update it:

~~~bash
if [ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]; then
  sudo rosdep init
fi
rosdep update
~~~
Install dependencies declared by the ROS package, then build only packages
under src:

~~~bash
cd "$HOME/HCR_ws"
rosdep install --from-paths src --ignore-src --rosdistro jazzy -y
colcon build --base-paths src --symlink-install \
  --packages-select mlkdrg_control
source install/setup.bash
~~~

Re-source install/setup.bash after every rebuild, including in a terminal
that was already open. A stale Python path can make the installed omni_drive
wrapper fail with PackageNotFoundError for mlkdrg-control.

## 5. Set up each new terminal and verify

Run these commands in each terminal used for ROS or LeRobot:

~~~bash
source /opt/ros/jazzy/setup.bash
source "$HOME/HCR_ws/install/setup.bash"
source "$HOME/HCR_ws/venv/bin/activate"
~~~

Check the Python dependencies and installed ROS entry points:

~~~bash
python -m pip check
python -c 'import lerobot, rclpy, scservo_sdk; print("imports OK")'
ros2 pkg executables mlkdrg_control
~~~

The venv is used for LeRobot and the motor node. The camera node's installed
ROS entry point continues to use system Python for cv_bridge compatibility.

## 6. Launch the keyboard drive

The default launch starts the keyboard and drive nodes with motor writes
disabled. Use it to check the ROS connection:

~~~bash
ros2 launch mlkdrg_control keyboard_drive.launch.py
~~~

For real wheels, identify the controller's persistent serial path and ensure
your user belongs to the dialout group:

~~~bash
ls -l /dev/serial/by-id/
groups
~~~

If dialout is absent, add your user and then sign out and back in:

~~~bash
sudo usermod -aG dialout "$USER"
~~~

On the workstation used for this README, the three wheel servos responded as
IDs 7, 8, and 9 on the path below. Both the drive node and launch file now
default to this serial path. Replace the path and IDs if your hardware
differs:

~~~bash
ros2 launch mlkdrg_control keyboard_drive.launch.py \
  enable_hardware:=true \
  port:=/dev/serial/by-id/usb-1a86_USB_Single_Serial_58CD176774-if00 \
  'wheel_ids:=[7,8,9]'
~~~

The keyboard opens in a new GNOME Terminal window. Keep that window focused
to drive, and use Ctrl+C in the launch terminal to stop. The current launch
defaults are max_raw_speed 2500 (the drive code's software cap),
linear_speed 0.25 m/s, angular_speed 1.6 rad/s, and control_rate_hz 50.0.
Override them in the launch command when needed, for example
control_rate_hz:=100.0. The keyboard publishes on key presses; the drive
updates and republishes /wheel_speeds at the configured control rate.

Useful checks in another sourced terminal:

~~~bash
ros2 node list
ros2 topic list
ros2 topic hz /wheel_speeds
ros2 topic echo /wheel_speeds
~~~

## 7. Camera subscriber

If an OAK camera is already publishing /oak/rgb/image_raw, start the
subscriber in a separate sourced terminal:

~~~bash
ros2 run mlkdrg_control camera_subscriber
~~~

It republishes processed images on /mlkdrg_control/camera/image. The OAK
camera publisher is external to this ROS package.

For a V4L2 webcam, install the optional ROS driver, start its publisher in
one terminal, and point the subscriber at /image_raw in another:

~~~bash
sudo apt install ros-jazzy-v4l2-camera v4l-utils
v4l2-ctl --list-devices
ros2 run v4l2_camera v4l2_camera_node --ros-args \
  -p video_device:=/dev/video0 -p pixel_format:=YUYV \
  -p 'image_size:=[640,480]'
~~~

~~~bash
ros2 run mlkdrg_control camera_subscriber --ros-args \
  -p input_topic:=/image_raw
~~~

Replace /dev/video0 with the actual camera device if needed.
