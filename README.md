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

## 8. OAK-D point cloud

The `oakd_pointcloud` node opens the OAK-D stereo cameras directly with
[DepthAI v3](https://docs.luxonis.com/software-v3/depthai/examples/pointcloud/point_cloud).
Install DepthAI 3.6 or newer in the Python environment that runs the node:

~~~bash
source "$HOME/HCR_ws/venv/bin/activate"
python -m pip install 'depthai>=3.6,<4'
~~~

After building and sourcing the ROS workspace, use `ros2 run --prefix` to
run the node with the venv's Python:

~~~bash
source /opt/ros/jazzy/setup.bash
source "$HOME/HCR_ws/install/setup.bash"
ros2 run --prefix "$HOME/HCR_ws/venv/bin/python" \
  mlkdrg_control oakd_pointcloud
~~~

The node publishes `sensor_msgs/PointCloud2` on
`/mlkdrg_control/oakd/points` with finite XYZ coordinates in metres. It
filters invalid depth points and labels the cloud
`oak_left_camera_optical_frame` (the OAK-D left camera optical frame).
The OAK-D IMU supplies the up direction for a camera-centred frame named
`oak_world`. Its +X axis is the camera's forward direction projected onto
the horizontal plane, +Y points left, and +Z points up. The node
broadcasts the changing `oak_world` to `oak_left_camera_optical_frame`
transform on `/tf`, with zero translation. It uses the camera's IMU
calibration to align accelerometer measurements with the point cloud.
For older OAK-D BW1098OBC boards with a BNO086 IMU and no stored IMU
extrinsics, it uses the [Luxonis board-design rotation](https://github.com/luxonis/depthai-boards/blob/main/boards/OAK-D.json)
plus the device's camera-to-camera calibration.
The nominal downward mounting angle is about 20 degrees; the transform
uses the measured tilt instead of a fixed angle. Accelerometer readings
can briefly shift during robot acceleration, and this frame does not
provide a global position or compass heading.

The topic, optical frame, and gravity frame can be changed with ROS
parameters, for example:

~~~bash
ros2 run --prefix "$HOME/HCR_ws/venv/bin/python" \
  mlkdrg_control oakd_pointcloud --ros-args \
  -p output_topic:=/oak/points \
  -p frame_id:=oak_left_camera_optical_frame -p world_frame:=oak_world
~~~

Check the stream in another sourced terminal:

~~~bash
ros2 topic hz /mlkdrg_control/oakd/points
ros2 topic info /mlkdrg_control/oakd/points
~~~

In RViz, add a PointCloud2 display for the selected topic. Expand its
**Topic** settings and set **Reliability Policy** to **Best Effort** to
match the node's sensor-data QoS. Set **Fixed Frame** to
`oak_world` to see the cloud with gravity pointing upward.

Stop other applications using the OAK-D before starting this node. The
`--prefix` option selects the venv Python without activating the venv.

## 9. Build a 3D map and localize in it

This workflow uses the OAK-D RGB image, aligned stereo depth, and IMU with
[DepthAI ROS v3](https://docs.luxonis.com/software-v3/depthai/ros/driver) and
[RTAB-Map](https://github.com/introlab/rtabmap_ros). The driver publishes the
live RGB-D point cloud; RTAB-Map supplies visual odometry, map building,
loop closure, and localization. Run only this launch for the camera: stop
`oakd_pointcloud` and any other program that has the OAK-D open first.

### Step 1: Install and build

In a terminal, leave the venv and install the Jazzy packages:

~~~bash
if declare -F deactivate >/dev/null; then deactivate; fi
sudo apt update
sudo apt install ros-jazzy-depthai-ros-v3 ros-jazzy-rtabmap-ros
cd "$HOME/HCR_ws"
source /opt/ros/jazzy/setup.bash
colcon build --base-paths src --symlink-install --packages-select mlkdrg_control
source install/setup.bash
~~~

The launch file uses ROS's system Python; the LeRobot venv is not needed for
this workflow. Open a new terminal for each check below and source
`/opt/ros/jazzy/setup.bash` and `$HOME/HCR_ws/install/setup.bash` there too.

### Step 2: Check the mount and camera streams

The launch defaults to the camera center at `(x, y, z) = (0, 0, 1.0)` metres
relative to `base_link`. It points the camera down by 0.5323 radians
(30.5 degrees), based on the earlier stationary IMU measurement. The mount
is fixed; the live IMU still measures motion and supplies gravity to visual
odometry. This old BW1098OBC OAK-D needs its measured IMU axis correction
and a Madgwick gravity filter. Change the launch arguments if the physical
mount differs:

~~~bash
ros2 launch mlkdrg_control oakd_slam.launch.py rtabmap_viz:=false \
  cam_pos_x:=0.0 cam_pos_y:=0.0 cam_pos_z:=1.0 cam_pitch:=0.5323
~~~

In another terminal, check that the RGB, depth, IMU, point cloud, and
odometry are updating, and that the frame tree connects:

~~~bash
ros2 topic hz /oak/rgb/image_raw
ros2 topic hz /oak/stereo/image_raw
ros2 topic hz /oak/imu/data_filtered
ros2 topic hz /oak/rgbd/points
ros2 topic hz /rtabmap/odom
ros2 run tf2_ros tf2_echo base_link oak
ros2 run tf2_ros tf2_echo base_link oak_imu_corrected
ros2 run tf2_ros tf2_echo odom base_link
~~~

Run each `topic hz` command for a few seconds, then press Ctrl+C before the
next. With the robot stationary on level ground, `odom -> base_link` should
have roll and pitch near zero. If it is strongly tilted, or RTAB-Map reports
missing transforms or no odometry, save the launch log and the output of
`ros2 topic list` before mapping.

### Step 3: Make the map

Restart the launch with its default visualizer:

~~~bash
ros2 launch mlkdrg_control oakd_slam.launch.py
~~~

Keep the camera rigidly mounted on the robot. Slowly move the robot through
the area, with textured objects visible and adequate light. Pause at turns,
observe the growing map in RTAB-Map, then return through a previously seen
area so it can close a loop. Keep the camera's view away from featureless
walls and close moving objects. Stop with Ctrl+C and wait for RTAB-Map to
finish writing `$HOME/.ros/mlkdrg_oakd_map.db`.

Use `database_path:=/absolute/path/to/another_map.db` when starting a new
map, so an existing one remains available. RTAB-Map resumes mapping when
launched with an existing database in mapping mode.

### Step 4: Localize in the saved map

After a map exists, launch with the same database and localization mode:

~~~bash
ros2 launch mlkdrg_control oakd_slam.launch.py localization:=true
~~~

Start where the camera sees parts of the mapped area. Move slowly until
RTAB-Map matches the live images to the database. Check the estimated robot
pose and the complete frame chain:

~~~bash
ros2 run tf2_ros tf2_echo map base_link
ros2 topic echo /rtabmap/odom --once
~~~

The map frame is persistent through the database. `odom` follows visual
odometry and can drift; RTAB-Map corrects `map -> odom` when it recognizes a
place. The live point cloud is `/oak/rgbd/points`; in RViz, set its PointCloud2
display reliability to **Best Effort** if the display reports a QoS mismatch.
There is no measured wheel odometry in this package yet, so tracking can be
lost during fast motion, poor lighting, or when the camera sees few features.
