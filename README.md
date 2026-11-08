# HCR2026 MilkDragon (ROS 2)

This repository provides the mlkdrg_control ROS 2 package: a three-wheel
omnidirectional drive node, a keyboard-drive launch file, a camera
subscriber, an OAK-D point-cloud node, and an RGB-D/IMU mapping and
localization launch. These instructions reproduce the workspace layout
currently used on Ubuntu 24.04, ROS 2 Jazzy, and Python 3.12.

**New device, mapping first:** follow [the complete mapping setup guide](docs/MAPPING_SETUP.md)
from clone and dependencies through USB permissions, mouse calibration,
phone compass, a no-motor check, RViz and map export. That path does not
require LeRobot or PyTorch. Sections 1–6 below also support the optional
arm/LeRobot workflows; Section 9 is camera-only visual SLAM, and Section 11
describes the fused-odometry robot mapping and navigation stack.

The workspace layout is:

~~~text
~/HCR_ws/
├── src/
│   └── HCR2026_MilkDragon/   # this repository, ros2_inference branch
├── lerobot/                  # optional LeRobot source checkout
├── venv/                     # Python 3.12 virtual environment
├── build/                    # created by colcon
└── install/                  # created by colcon
~~~

Keep LeRobot (if used) and the venv at the workspace root, outside src. The launch file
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
git clone --branch ros2_inference \
  git@github.com:Ivanlu77/HCR2026_MilkDragon.git
~~~

The clone command uses the repository's SSH remote. If GitHub SSH access is
not configured, substitute the HTTPS URL for the same repository.

## 3. Create the venv and install LeRobot

For mapping without the arm, use the minimal venv in the
[mapping guide](docs/MAPPING_SETUP.md) instead of this section. The steps
below install the larger environment for LeRobot/arm workflows.

Create a Python 3.12 venv at the workspace root:

~~~bash
cd "$HOME/HCR_ws"
/usr/bin/python3.12 -m venv venv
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

The `oakd_slam.launch.py` launch file turns the OAK-D into an RGB-D and IMU
sensor for [RTAB-Map](https://github.com/introlab/rtabmap_ros). It can build
a 3D map, save it to a database, then estimate `base_link` inside that map
on a later run. This is separate from Section 8's `oakd_pointcloud` node:
that node publishes a live cloud in a camera-centred gravity frame, while
this workflow estimates the camera's changing position in a persistent map.

### What the launch file starts

| Component | Input | Output and job |
| --- | --- | --- |
| [DepthAI ROS v3](https://docs.luxonis.com/software-v3/depthai/ros/driver) | OAK-D RGB sensor, stereo cameras, IMU, and device calibration | Publishes RGB, registered depth, a live point cloud, raw IMU, and calibrated camera transforms. |
| `oakd_imu_relay` | `/oak/imu/data` | Preserves the measured acceleration and angular velocity, labels them with the corrected IMU frame, and marks the old orientation as unavailable. |
| Madgwick IMU filter | `/oak/imu/corrected_raw` | Publishes `/oak/imu/data_filtered` with a gravity-aligned orientation. It does not use the magnetometer. |
| RTAB-Map RGB-D odometry | RGB, depth, filtered IMU | Publishes `/odom` and the `odom -> base_link` transform. This tracks short-term motion. |
| RTAB-Map SLAM | RGB, depth, odometry | Builds and saves the map, publishes `map -> odom`, and matches live views to saved places in localization mode. |

The project files that implement this are `launch/oakd_slam.launch.py`
(starts and connects the nodes), `config/oakd_slam.yaml` (sets the camera's
RGB-D and raw IMU pipeline), and `mlkdrg_control/oakd_imu_relay.py` (republishes
raw IMU samples in the corrected frame). `setup.py` installs the launch and
configuration files with the ROS package; `package.xml` declares the ROS
runtime dependencies.

The main data flow is:

~~~text
OAK-D RGB + registered depth ──> RGB-D odometry ──> /odom ──> RTAB-Map
            │                                           │
            └──> /oak/rgbd/points (live cloud)           └──> saved map database
OAK-D raw IMU ──> corrected IMU frame ──> Madgwick ──> odometry + RTAB-Map
~~~

The frame tree connects these estimates to the robot and camera:

~~~text
map ──> odom ──> base_link ──> oak ──> oak_rgb_camera_optical_frame
                                └────> oak_imu_corrected
~~~

`map` is the persistent map coordinate system. `odom` is locally smooth but
can drift; RTAB-Map corrects `map -> odom` when it recognizes a saved place.
The DepthAI driver publishes the fixed camera transforms under `base_link`.
The live `/oak/rgbd/points` topic shows the current view; the accumulated
3D map and its RGB-D observations are stored in the RTAB-Map database.

On this robot, `base_link` uses +X forward, +Y left, and +Z up. The measured
camera centre is `(0, 0, 1.0)` metres relative to it. The fixed camera mount
is pitched down about 30.5 degrees, so the launch uses a positive ROS pitch
of `0.5323` radians. This mounting transform stays fixed as the robot moves;
the IMU reports its changing attitude. Its gyro senses rotation, and its
accelerometer senses gravity plus linear acceleration. Neither can measure
the camera's one-metre height or provide an absolute position.
The map's origin and heading are relative to the mapping run, not geographic
coordinates or magnetic north.

This older OAK-D BW1098OBC has a BNO086 IMU but no usable IMU extrinsics in
its EEPROM. In a live test, the driver's generic IMU transform made a level
robot appear strongly tilted. The launch therefore keeps the driver's camera
calibration, adds the measured `oak -> oak_imu_corrected` axis rotation, and
uses `oakd_imu_relay` plus Madgwick to calculate a new orientation from raw
gyro and accelerometer samples. The corrected static transform uses the
quaternion `(x, y, z, w) = (0.5, 0.5, 0.5, 0.5)`; the relay changes the IMU
message's frame label but leaves the measured vectors intact, so TF applies
that axis rotation. With the camera stationary, the resulting
`odom -> base_link` roll and pitch were about 0.1 and 0.3 degrees. The
driver's original `oak_imu_frame` may still appear in TF; RTAB-Map subscribes
to the corrected `/oak/imu/data_filtered` stream.

Only one process can own the OAK-D. Stop `oakd_pointcloud`, other DepthAI
programs, and any other camera driver using this device before launching
`oakd_slam.launch.py`. An existing RViz display of `/oak/points` belongs to
the Section 8 node; use `/oak/rgbd/points` with this launch instead.

### Step 1: Install and build

In a terminal, leave the venv and install the Jazzy packages:

~~~bash
if declare -F deactivate >/dev/null; then deactivate; fi
sudo apt update
sudo apt install \
  ros-jazzy-depthai-ros-v3 \
  ros-jazzy-rtabmap-ros \
  ros-jazzy-imu-filter-madgwick
cd "$HOME/HCR_ws"
source /opt/ros/jazzy/setup.bash
colcon build --base-paths src --symlink-install --packages-select mlkdrg_control
source install/setup.bash
~~~

The launch uses ROS's system Python; the LeRobot venv used by the separate
motor node is not needed. Rebuild after changing the launch or IMU relay.
In every new terminal used below, run:

~~~bash
source /opt/ros/jazzy/setup.bash
source "$HOME/HCR_ws/install/setup.bash"
~~~

### Step 2: Check the mount and camera streams

The launch defaults to the measured camera centre at `(x, y, z) =
(0, 0, 1.0)` metres relative to `base_link` and a downward pitch of 0.5323
radians. These are *fixed mounting measurements*, not a live IMU estimate.
Set them to your actual mount values if the camera is moved to another robot:

~~~bash
ros2 launch mlkdrg_control oakd_slam.launch.py rtabmap_viz:=false \
  cam_pos_x:=0.0 cam_pos_y:=0.0 cam_pos_z:=1.0 cam_pitch:=0.5323 \
  database_path:=/tmp/oakd_camera_check.db
~~~

Start with the camera aimed at well-lit, textured objects roughly 1–3 metres
away. Keep it still for several seconds so exposure and visual odometry can
settle. In another sourced terminal, check that RGB, registered depth, the
filtered IMU, live point cloud, and odometry are updating:

~~~bash
ros2 topic hz /oak/rgb/image_raw
ros2 topic hz /oak/stereo/image_raw
ros2 topic hz /oak/imu/data_filtered
ros2 topic hz /oak/rgbd/points
ros2 topic hz /odom
ros2 topic echo /odom_info --field lost --once
ros2 topic echo /odom_info --field inliers --once
ros2 run tf2_ros tf2_echo base_link oak
ros2 run tf2_ros tf2_echo base_link oak_imu_corrected
ros2 run tf2_ros tf2_echo odom base_link
~~~

Run each `topic hz` or `tf2_echo` command for a few seconds, then press
Ctrl+C before the next. `lost` should be `false`; `inliers` should normally
be above RTAB-Map's 20-feature minimum. With the robot stationary on level
ground, `odom -> base_link` roll and pitch should be near zero, and
`base_link -> oak` should show a 1.0 m Z offset and about 30.5 degrees of
downward pitch. If those transforms are missing or strongly tilted, check
the mount values and save the launch log before mapping.

Visual odometry needs an initial view with enough visible texture and valid
depth. In the live test, the first view under a smooth desk did not initialize
tracking. A better view worked after resetting odometry in another sourced
terminal:

~~~bash
ros2 service call /rgbd_odometry/reset_odom std_srvs/srv/Empty '{}'
~~~

Do this only after aiming the camera at a suitable stationary scene. A new
launch from that view also initialized normally without a reset. Stop the
camera-check launch with Ctrl+C before starting the mapping launch below.

### Step 3: Make or extend the map

To create or continue the default map, start the launch with its RTAB-Map
visualizer:

~~~bash
ros2 launch mlkdrg_control oakd_slam.launch.py
~~~

This uses `$HOME/.ros/mlkdrg_oakd_map.db`. If that file already exists, the
launch **continues its map**. To start an independent map without touching
the old one, pass a different absolute path, such as
`database_path:=$HOME/.ros/another_room.db`. Use that same path later for
localization. The map database is local runtime data and is not committed to
Git.

Wait until `/odom_info` reports `lost: false` and the RTAB-Map view shows
live camera data. Keep the camera rigidly mounted on the robot. Move slowly
through the area, keeping textured, nonreflective objects in view. Move
through several distinct viewpoints rather than rotating in one spot;
pause at turns to avoid motion blur. Return through a previously seen area
so RTAB-Map has a chance to connect the route with a loop closure. Watch
`/odom_info` or the visualizer: if tracking is lost, stop moving, find a
well-lit textured view, and let odometry recover before continuing. Avoid
close moving people, blank walls, and glossy or very dark surfaces as the
main view.

Before stopping, save a backup from another sourced terminal:

~~~bash
ros2 service call /rtabmap/backup std_srvs/srv/Empty '{}'
~~~

Wait for the service response, then stop the launch with Ctrl+C and wait for
RTAB-Map to finish writing `$HOME/.ros/mlkdrg_oakd_map.db`. The backup is
`$HOME/.ros/mlkdrg_oakd_map.db.back`. To extend a saved map, launch in
mapping mode again with the same database and survey more of the area.

Check that the map and backup exist before moving on:

~~~bash
ls -lh "$HOME/.ros/mlkdrg_oakd_map.db" \
  "$HOME/.ros/mlkdrg_oakd_map.db.back"
~~~

If you used a custom `database_path`, check that path and its `.back` copy
instead. The database holds RGB and depth observations, camera poses, visual
features, and map links; the live `/oak/rgbd/points` topic is not the saved
map by itself.

### Step 4: Localize in the saved map

After a map exists, launch with the **same** `database_path` and localization
mode. For the default database:

~~~bash
ros2 launch mlkdrg_control oakd_slam.launch.py localization:=true
~~~

Localization loads the saved map and stops adding new map nodes. The launch
also lets RTAB-Map compare live images while the robot is stationary; a
small motion is not required before its first match attempt. Start where
the camera can see an area that was actually surveyed, ideally with a
similar viewpoint. Hold still for a few seconds, then move slowly through
the mapped scene if needed. Check the estimated robot pose:

~~~bash
ros2 run tf2_ros tf2_echo map base_link
ros2 topic echo /info --field proximity_detection_id
~~~

Watch `proximity_detection_id` for several updates and press Ctrl+C to stop
the echo. A nonzero value means a live RGB-D view was geometrically matched
to that saved map node. `loop_closure_id` can also be nonzero for a global
appearance match, but it may stay zero when proximity matching succeeds.
The `map -> base_link` transform alone is not proof of a new match: on
startup it can use the last map correction saved in the database. `/odom`
continues to report local visual odometry, which may drift between map
matches. If both match IDs remain zero, return to a well-lit mapped view;
new places cannot be recognized until they are added in mapping mode.

For a custom database, add the same path to both commands:

~~~bash
ros2 launch mlkdrg_control oakd_slam.launch.py \
  database_path:="$HOME/.ros/another_room.db"
ros2 launch mlkdrg_control oakd_slam.launch.py \
  localization:=true database_path:="$HOME/.ros/another_room.db"
~~~

Run these two commands at different times; they both open the OAK-D.

### Visualization and common checks

The launch opens `rtabmap_viz` by default. Pass `rtabmap_viz:=false` for a
headless or low-overhead run. In RViz, set **Fixed Frame** to `map`, add a
PointCloud2 display for `/oak/rgbd/points`, and set its **Reliability Policy**
to **Best Effort** if RViz reports a QoS mismatch. This point cloud shows the
current camera view in the map frame once the transforms are connected.

| Symptom | Check or action |
| --- | --- |
| The camera cannot open | Stop `oakd_pointcloud` and other programs using the OAK-D; then retry this launch. |
| `/odom` is absent or `/odom_info` says `lost: true` | Aim at a well-lit textured scene with valid depth. Once still, call `/rgbd_odometry/reset_odom` as shown in Step 2. Do not map while tracking is lost. |
| The robot appears tilted on level ground | Check `base_link -> oak`, `base_link -> oak_imu_corrected`, and the mount arguments. This launch's IMU correction is specific to the tested BW1098OBC+BNO086 board. |
| `map -> base_link` exists but no place match is reported | Watch `/info` for a nonzero `proximity_detection_id` or `loop_closure_id`. Revisit a mapped view; the transform can initially use the last saved correction. |
| The robot enters a new place and localization fails | Continue the map in mapping mode, survey that place, back up the database, then relaunch localization. |

By default this launch uses camera visual odometry and the IMU, which is
what the camera checks above assume. Fast turns, poor light, motion blur,
or few visible features can interrupt tracking. Madgwick runs without
magnetometer data, so yaw is relative and may drift until visual map
matches correct it.

For navigation, use `odom_source:=wheel` instead, which is what
`mapping.launch.py` and `navigation.launch.py` pass. Odometry then comes
from the wheel encoders fused with the IMU, and RTAB-Map only supplies
`map -> odom`. See Section 11.

This launch also constrains RTAB-Map to the floor plane
(`Reg/Force3DoF`, `Optimizer/Slam2D`) and tunes its occupancy grid so the
`/map` topic is usable as Nav2's static map. The grid height thresholds
are derived from the `base_height` argument, which must match the real
height of `base_link` above the floor.

### What was verified on the test robot

On the connected OAK-D, RGB, registered depth, filtered IMU, live point
cloud, `/odom`, and the complete `map -> base_link -> oak` transform chain
were observed. A survey saved a roughly 36 MB database with 108 RGB-D
observations. The surveyed horizontal area was about 0.74 by 0.73 metres;
the database does not cover places outside that area. In localization mode,
RTAB-Map repeatedly matched saved node 87 through proximity detection with
about 77–91 geometric inliers. A database backup and a subsequent restart
loaded cleanly, without the earlier missing-visual-word warning. These are
results for that local test map, not a guarantee that every new scene will
have enough visual features.

## 10. Run Pi0.5 inference with a Windows PC

For first-time Linux setup, complete Sections 1–5 above (ROS 2 Jazzy, this
package, the workspace virtual environment, LeRobot, and the build).
For a detailed Chinese explanation of the two-computer data flow, see
[SO101_PI05_SYSTEM_ZH.md](SO101_PI05_SYSTEM_ZH.md).

The `so101_bridge` node runs on the Linux robot computer. In arm mode it owns
the SO-101 follower serial port and both cameras, and publishes two JPEG
images and six **LeRobot calibrated `.pos` values** to ROS 2. In no-arm mode it
opens only the cameras and publishes a clearly marked simulated joint state.
The Pi0.5 program on the `Local_Inference_Windows` branch subscribes to
those observations and publishes timed target chunks. This is ROS 2 DDS traffic
over Ethernet; there is no separate TCP server address in the bridge.
The `so101_bridge.launch.py` launch file uses the arm by default with motor
writes disabled. Set `use_arm:=false` to use both cameras and a marked simulated
joint state without opening an arm. In that mode received trajectories are
printed to the launch terminal and never executed.

**Current model (`models/Pi05_rtc`):** a Pi0.5 fine-tune with 12-dim
state/action (six joints plus six zero-padding slots), `chunk_size=40`, and
training-time RTC (`rtc_training_max_delay=15`). With RTC (the default on both
sides) no point-count or timeout overrides are needed on Linux; the
`trajectory_points` argument only applies to legacy `--no-rtc` chunks. The
complete two-computer setup is in
[Set up RTC inference step by step](#set-up-rtc-inference-step-by-step).

| Direction | Topic | ROS type |
| --- | --- | --- |
| Linux to Windows | `/so101/head/image/compressed` | `sensor_msgs/msg/CompressedImage` |
| Linux to Windows | `/so101/wrist/image/compressed` | `sensor_msgs/msg/CompressedImage` |
| Linux to Windows | `/so101/joint_states` | `sensor_msgs/msg/JointState` |
| Linux to Windows | `/so101/policy_cursor` | `sensor_msgs/msg/TimeReference` |
| Windows to Linux | `/so101/policy_trajectory` | `trajectory_msgs/msg/JointTrajectory` |
| Local safety input | `/so101/estop` | `std_msgs/msg/Bool` |

The six joint names are `shoulder_pan.pos`, `shoulder_lift.pos`,
`elbow_flex.pos`, `wrist_flex.pos`, `wrist_roll.pos`, and `gripper.pos`.
The three observation messages from one read share a timestamp. Keep the
training image orientation and resolution: `head` is OAK-D CAM_A and `wrist`
is a 640×480 RGB image. The bridge converts both to JPEG for transport.

### Real-time chunking (RTC) with the Windows server

The `models/Pi05_rtc` checkpoint was trained with `rtc_training_max_delay=15`
(training-time RTC). The Windows server in the `Local_Inference_Windows`
branch runs it in LeRobot's `trained` RTC mode: while the model computes the
next chunk, the arm keeps executing the current one, and those in-flight
actions are hard-inpainted as the first `delay` actions of the new chunk. The
new chunk therefore continues exactly where the arm is when it arrives.

Neither computer needs a synchronized clock. All times are Jetson ROS times:

* With every observation the bridge publishes `/so101/policy_cursor`.
  `header.stamp` equals the observation stamp; `time_ref` is the stamp of the
  RTC chunk being played at that moment (zero when idle or holding).
* An RTC trajectory has `header.frame_id = policy_action_rtc:<delay>:<source>`
  and `header.stamp` = the observation time it is aligned to. Point `i` is due
  at `stamp + time_from_start[i]` on the Jetson clock, so points that elapsed
  in transit are skipped. `<source>` is the stamp of the chunk whose unexecuted
  actions formed the prefix (`0` = a fresh, unconditioned chunk).
* The bridge accepts a conditioned chunk only if `<source>` is the chunk it
  is still playing and the chunk arrived no more than `<delay>` points late.
  It also requires the observation age at arrival to be at most
  `rtc_max_latency_s` (default 0.6 s). Rejected chunks leave the current
  chunk playing. `trajectory_timeout_s` (0.6 s) still counts from the last
  accepted arrival, so the arm holds if the server stops.
* RTC chunks may carry 2–50 points (the server sends the checkpoint's 40);
  `trajectory_points` applies only to legacy `policy_action` chunks, whose
  stamp is still zero and which still play from reception.

Run the bridge unchanged (`ros2 launch mlkdrg_control so101_bridge.launch.py`,
`ROS_DOMAIN_ID=10`). On Windows, start the server with the same domain ID;
RTC is the default and `--no-rtc` selects the legacy contract.

### Connect the computers

Connect the Linux computer and Windows PC by Ethernet cable (or a switch).
For a direct link, assign, for example, `192.168.50.1/24` to Linux and
`192.168.50.2/24` to Windows; no gateway is needed on this interface.
Confirm they can ping each other. Install compatible ROS 2 versions and use
the same `ROS_DOMAIN_ID` and RMW implementation on both computers. Permit DDS
discovery and traffic through the Windows firewall. If either computer has
Wi-Fi or a VPN, check that DDS uses the Ethernet interface. Verify ROS 2
discovery with a talker/listener before starting the arm.

#### Test the ROS 2 link without the arm

The standalone `scripts/ros2_link_test.py` needs only ROS 2 Python and
`std_msgs`; it does not open the follower or either camera. Use your actual
Windows Ethernet IP in place of the example below. The IP belongs to the
network interface, not a ROS node parameter. First check basic reachability
from Linux:

~~~bash
ping -c 4 192.168.50.2
~~~

Set the **same** `ROS_DOMAIN_ID` on both computers. On Windows, in a
PowerShell with ROS 2 loaded, start the receiver first:

~~~powershell
$env:ROS_DOMAIN_ID = '10'
ros2 topic echo /so101/link_test std_msgs/msg/String
~~~

Then on Linux, from this repository's root:

~~~bash
cd "$HOME/HCR_ws/src/HCR2026_MilkDragon"
source /opt/ros/jazzy/setup.bash
source ./set_ros_domain_10.bash
python3 scripts/ros2_link_test.py publish --label linux
~~~

Leave the Linux publisher running while checking from another terminal.
Without `--count`, it publishes once per second until Ctrl+C. On the same
Linux computer, source ROS 2 and set `ROS_DOMAIN_ID=10` in **each** terminal;
`ros2 topic list` should show `/so101/link_test` while the publisher is
alive. Windows should display `so101-link-test` messages with increasing
`seq` values. To check the reverse direction, start the Linux listener:

~~~bash
cd "$HOME/HCR_ws/src/HCR2026_MilkDragon"
source /opt/ros/jazzy/setup.bash
source ./set_ros_domain_10.bash
python3 scripts/ros2_link_test.py listen --topic /so101/link_test_reply
~~~

In Windows PowerShell publish continuously, then stop with Ctrl+C:

~~~powershell
ros2 topic pub -r 1 /so101/link_test_reply std_msgs/msg/String "{data: windows-to-linux}"
~~~

The Linux listener should print the Windows messages. If ping works but the
topics are invisible, check ROS domain, compatible DDS/RMW, Windows firewall,
and which Ethernet interface DDS selected. The test confirms ROS 2 transport;
the Pi0.5 model and arm control are separate checks.

### Prepare the Linux arm computer

Use a LeRobot environment with the follower calibration for `my_follower`,
the same `.pos` convention used for recording, OpenCV, and DepthAI v3. The
workspace venv described above has these libraries. The Windows inference
branch's `commands/record.sh` uses a different LeRobot revision (`d3793b7e`)
from the older workspace instructions above; use the revision and calibration
that produced the checkpoint when collecting data, and check the numeric
joint values before enabling motion. The bridge defaults to that script's
follower serial path and follower ID. It first tries the wrist link
`/dev/v4l/by-path/pci-0000:04:00.3-usb-0:2.2:1.0-video-index0` and falls back
to `/dev/video2` if the link is absent. For the head it first tries an OAK-D
through DepthAI and falls back to `/dev/video0` if no OAK-D is detected.
Check the selected devices in the startup log; video indices may refer to
different cameras after reconnecting USB devices. The selection happens when
the bridge starts, so restart it after changing cameras. The fallback images
may not match the camera views used during training; verify the actual images
before enabling motor writes. Only this bridge may open the follower serial
port and cameras; stop `lerobot-record`, `lerobot-teleoperate`, `oakd_pointcloud`,
`oakd_slam`, and other camera or arm processes first. Stop an already running
`so101_bridge` with Ctrl+C before launching another copy.

~~~bash
cd "$HOME/HCR_ws"
source /opt/ros/jazzy/setup.bash
colcon build --base-paths src --symlink-install --packages-select mlkdrg_control
source install/setup.bash
source src/HCR2026_MilkDragon/set_ros_domain_10.bash
~~~

Build once after source changes. In each new Linux ROS terminal, source the
ROS setup, workspace setup, and domain script again. The launch file uses the
workspace virtual environment automatically; you do not need to activate it
for `ros2 launch`.

For a camera and network test **without an arm**, run the launch file from the
workspace after building. `use_arm:=false` does not open the serial bus or
start the motor control loop. It publishes the two images and a `JointState`
whose `header.frame_id` is `simulated_no_arm`. The six mock positions default
to zero and can be changed with `mock_joint_positions`; they are test inputs,
not measurements. Every incoming `/so101/policy_trajectory` is printed in
full, even if it would fail motor safety checks.

~~~bash
cd "$HOME/HCR_ws"
source /opt/ros/jazzy/setup.bash
source install/setup.bash
source src/HCR2026_MilkDragon/set_ros_domain_10.bash
ros2 launch mlkdrg_control so101_bridge.launch.py use_arm:=false
~~~

The launch defaults to `use_arm:=true` and `enable_hardware:=false`. With
`use_arm:=true`, the arm must be connected even though motor writes are
disabled. Set `enable_hardware:=true` only after checking calibrated joint
limits and model outputs. It is rejected when `use_arm:=false`.

While the no-arm launch is running, use another sourced Linux terminal to
verify that both JPEG streams and the simulated state arrive:

~~~bash
source /opt/ros/jazzy/setup.bash
source "$HOME/HCR_ws/install/setup.bash"
source "$HOME/HCR_ws/src/HCR2026_MilkDragon/set_ros_domain_10.bash"
ros2 topic echo --qos-reliability best_effort --once \
  /so101/head/image/compressed sensor_msgs/msg/CompressedImage --field format
ros2 topic echo --qos-reliability best_effort --once \
  /so101/wrist/image/compressed sensor_msgs/msg/CompressedImage --field format
ros2 topic echo --qos-reliability best_effort --once \
  /so101/joint_states sensor_msgs/msg/JointState
~~~

Each image command should print `jpeg`; the state should show
`frame_id: simulated_no_arm`. To test only the receiving callback without
Windows, publish a one-point sample from another sourced Linux terminal.
The no-arm launch prints it under `NO ARM`; **do not** use this sample to test
arm execution, which requires a valid chunk with the six joint names.

~~~bash
ros2 topic pub --once /so101/policy_trajectory \
  trajectory_msgs/msg/JointTrajectory \
  '{joint_names: [shoulder_pan.pos], points: [{positions: [1.0]}]}'
~~~

With the arm connected, start the same launch in observation and action
dry-run mode. It reads the real arm and cameras and logs the first and last
targets of each accepted chunk without sending motor goals:

~~~bash
ros2 launch mlkdrg_control so101_bridge.launch.py \
  use_arm:=true enable_hardware:=false
~~~

Motor commands are **disabled by default**. In this mode the bridge disables
follower torque and reads calibrated positions, so support the arm before
starting it. It requires an existing LeRobot calibration file for the chosen
`robot_id` and will not enter interactive calibration. Check the three
streams from Windows or another ROS 2 terminal. The images and joint states
use sensor-data QoS; the Windows trajectory publisher uses reliable QoS with
depth 1.

~~~bash
ros2 topic hz /so101/joint_states
ros2 topic echo --qos-reliability best_effort --once /so101/joint_states
ros2 topic hz /so101/head/image/compressed
ros2 topic hz /so101/wrist/image/compressed
~~~

Run each `topic hz` separately and stop it with Ctrl+C. The bridge publishes
observations at 30 Hz by default to match the recording setup. For an initial
network test, add `observation_hz:=10.0` to the launch command; raise it to
30 Hz before Pi0.5 inference. JPEG quality defaults to 90. Measure the
received rate on Windows.
The independent control loop runs at 30 Hz even when image encoding takes
longer than one cycle; it serializes follower bus access with observation
reads.

### Set up RTC inference step by step

Run these steps once, in order. Linux is the Jetson/robot computer
(`/home/jay/HCR_ws`), Windows is the GPU inference PC. Both use
`ROS_DOMAIN_ID=10` and ROS 2 Jazzy's default RMW (`rmw_fastrtps_cpp`); do not
set `RMW_IMPLEMENTATION` differently on either side.

**1. Linux: build and environment.** Complete Sections 1–5 of this README, then
check the bridge tests pass and load the environment used for every terminal
below (it sets `ROS_DOMAIN_ID=10`):

~~~bash
source /home/jay/HCR_ws/use_lerobot_ros.bash
cd /home/jay/HCR_ws && colcon build --symlink-install --packages-select mlkdrg_control
~~~

**2. Network.** Connect the two computers by Ethernet and give the link static
addresses, e.g. Linux `192.168.50.1/24` and Windows `192.168.50.2/24` (no
gateway). On Windows, mark the Ethernet network *Private* and allow the ROS 2
Python executable (or UDP ports 7400–7600) through Windows Defender Firewall.
Confirm `ping` works in both directions, then run the link test in
[Test the ROS 2 link without the arm](#test-the-ros-2-link-without-the-arm).
Disable Wi-Fi/VPN on the Windows PC during the first test if discovery fails.

**3. Windows: ROS 2 Jazzy and Python.** Install ROS 2 Jazzy for Windows
(pixi-based binary install, e.g. under `D:\Programs\ros2\jazzy`). In every
Windows PowerShell used below, load it like this (also in
`local_inference_windows/ros2_env.txt` on the Windows branch):

~~~powershell
cd D:\Programs\ros2\jazzy
pixi shell
. D:\Programs\ros2\jazzy\local_setup.ps1
$env:ROS_DOMAIN_ID = "10"
~~~

The **same Python** must import ROS 2, CUDA PyTorch and LeRobot, so install the
Python packages from inside that shell (LeRobot needs Python ≥ 3.12; check with
`python --version`). Use a CUDA build of PyTorch that supports your GPU
(RTX 50-series needs CUDA 12.8 wheels or newer):

~~~powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
git clone https://github.com/huggingface/lerobot.git D:\src\lerobot
cd D:\src\lerobot
git checkout dd5313e305ff7aaa5b6c7b4769d1b26650ce250b
python -m pip install -e ".[pi]"
~~~

This is the same upstream LeRobot commit as `/home/jay/HCR_ws/lerobot`. It is
required: older commits (such as `d3793b7e`) cannot load `rtc_training_max_delay`
or run `RTCConfig(mode="trained")`. The Linux checkout's local edits only touch
the SO-101 follower driver and are not needed on Windows.

**4. Windows: inference code.** Clone the Windows branch and run its tests:

~~~powershell
git clone --branch Local_Inference_Windows `
  https://github.com/Ivanlu77/HCR2026_MilkDragon.git D:\src\HCR2026_MilkDragon_Inference
cd D:\src\HCR2026_MilkDragon_Inference
python -c "import torch, lerobot, rclpy, sensor_msgs, trajectory_msgs; print(torch.cuda.is_available())"
python -m unittest discover -s local_inference_windows/tests -v
~~~

The import check must print `True`.

**5. Copy the model.** Copy the whole `models/Pi05_rtc` folder (about 9.4 GB)
to Windows, e.g. `D:\models\Pi05_rtc`. It must keep the `tokenizer/`
subfolder next to `policy_preprocessor.json`; the server refuses to start
without it. From Linux, for example (requires OpenSSH Server on Windows; a USB
drive works too):

~~~bash
scp -r /home/jay/HCR_ws/src/HCR2026_MilkDragon/models/Pi05_rtc \
  <windows-user>@192.168.50.2:D:/models/
~~~

The `--task` text must be exactly a task string from the training dataset
(`meta/tasks.parquet` of `Lerobot_1028_12_dim`; that dataset has two tasks).

**6. Linux: start the bridge in dry run.** Motor writes stay disabled:

~~~bash
source /home/jay/HCR_ws/use_lerobot_ros.bash
ros2 launch mlkdrg_control so101_bridge.launch.py use_arm:=true enable_hardware:=false
~~~

Use `use_arm:=false` instead to test with cameras only (simulated zero joint
state; trajectories are only printed).

**7. Windows: check the observations, then start the server.** In the loaded
ROS 2 shell, each rate should be about 30 Hz (stop each with Ctrl+C):

~~~powershell
ros2 topic hz /so101/head/image/compressed
ros2 topic hz /so101/wrist/image/compressed
ros2 topic hz /so101/joint_states
ros2 topic hz /so101/policy_cursor
~~~

~~~powershell
cd D:\src\HCR2026_MilkDragon_Inference
python -m local_inference_windows.server `
  --checkpoint D:\models\Pi05_rtc `
  --task "<exact training task text>" `
  --device cuda --infer-hz 3 --control-hz 30
~~~

Startup loads the model, runs three warm-up inferences and logs their times,
then prints `Ready: trained RTC, max delay 15, 40 points at 30.0 Hz`. If it
warns that inference is longer than the trained RTC delay, chunks will be
rejected: inference plus network must stay under about 500 ms (15 steps).
If loading needs Hugging Face access for PaliGemma files, run
`hf auth login` with an account that has accepted the PaliGemma license.
Never put the token in code. Once the files are cached you can set
`$env:HF_HUB_OFFLINE = "1"`; incomplete caches then fail with a clear error.

**8. Linux: verify the chunks.** In dry run the bridge logs each accepted
chunk, e.g. `DRY RUN: received 40 points (rtc delay=11, starting at 10)`.
The first chunk is `rtc delay=0` (fresh); later ones should all show a
non-zero delay. Warnings starting `Rejected RTC trajectory` mean chunks are
arriving too late or out of sequence. To inspect one message:

~~~bash
ros2 topic echo /so101/policy_trajectory trajectory_msgs/msg/JointTrajectory --once
~~~

Its `frame_id` is `policy_action_rtc:<delay>:<source>`, its stamp is a Jetson
observation time, and it has 40 points of six positions each.

**9. Enable motion** only after checking the targets in dry run, as described
in the next section, with the default RTC settings:

~~~bash
ros2 launch mlkdrg_control so101_bridge.launch.py \
  use_arm:=true enable_hardware:=true max_step:=2.0 max_speed:=60.0
~~~

Start order is always bridge first, then server. Stopping the server makes the
arm hold within `trajectory_timeout_s` (0.6 s). To use the old
unconditioned contract instead, add `--no-rtc --chunk-steps 15` on Windows
(legacy chunks have `frame_id=policy_action`, a zero stamp, and must have
exactly `trajectory_points` points).

### Enable motion after checking limits

The bridge reads `joint_min` and `joint_max` from the follower calibration
file when both launch arguments are omitted. Confirm the recorded range and
the dataset match your arm before turning on writes.
For the default `robot_id:=my_follower`, the calibration file at
`$HOME/.cache/huggingface/lerobot/calibration/robots/so_follower/my_follower.json`
gives these limits in the bridge's joint order:

| Joint | Minimum | Maximum | Unit |
| --- | ---: | ---: | --- |
| `shoulder_pan.pos` | -113.58 | 113.58 | degrees |
| `shoulder_lift.pos` | -108.00 | 108.00 | degrees |
| `elbow_flex.pos` | -95.69 | 95.69 | degrees |
| `wrist_flex.pos` | -102.81 | 102.81 | degrees |
| `wrist_roll.pos` | -180.00 | 180.00 | degrees |
| `gripper.pos` | 0 | 100 | normalized units |

LeRobot centers each arm joint's calibrated raw range at 0 degrees. For the
STS3215's 4096-position resolution, each angular limit is half the raw range
width multiplied by `360 / 4095`; the values above are rounded to two decimal
places. The gripper is normalized to 0–100 rather than degrees. These are
calibration limits for this follower, not verified collision-free limits.
With the arm in a safe pose, restart the bridge; it uses the cached limits
for the selected `robot_id` automatically:

~~~bash
ros2 launch mlkdrg_control so101_bridge.launch.py \
  use_arm:=true enable_hardware:=true \
  max_step:=2.0 max_speed:=60.0 max_gripper_torque:=300
~~~

`max_gripper_torque` sets the SO-101 gripper servo's maximum output torque
when the bridge connects with hardware enabled. It accepts an integer from
`0` to `1000` in 0.1% units: `300` is approximately 30% of the servo's
maximum, and the default `500` preserves the previous 50% setting. It changes
only the gripper; the other five motors keep their existing torque settings.
Restart the bridge after changing the launch argument. The gripper's separate
current and overload protection settings are unchanged. `max_step` and
`max_speed` limit position commands, not output torque.

Pass both `joint_min` and `joint_max` only if you need a narrower operating
range than the calibration file provides. The bridge still stops at startup
if the saved calibration differs from the values stored in the servos; using
its limits automatically does not resolve that mismatch. Add `port`,
`robot_id`, or `wrist_camera` overrides as needed. The receiver's code
accepts RTC chunks of 2–50 points; legacy chunks must have exactly
`trajectory_points` (default 15). Keep Windows `--control-hz 30` matched with
Linux `control_hz:=30.0`. For legacy chunks, `trajectory_timeout_s` must be
greater than `(trajectory_points - 1) / control_hz`. It rejects
chunks with the wrong frame ID or joint order, a nonzero header timestamp
on a legacy chunk (or a zero one on an RTC chunk), wrong point count, offsets that do not match the configured control rate,
non-finite values, or targets
outside configured limits. It accepts position targets only. A valid new
chunk replaces the unplayed tail of the old one. At each control tick, the
bridge uses the latest point due by its **local monotonic clock**; late points
are skipped, never replayed in a burst. Each command is capped by `max_step`
from the latest measured pose and by `max_speed` calibrated units per second
from the prior command.

After the last point, after the configured trajectory timeout without a new
chunk, or when observations are older than 0.15 seconds, the bridge discards
the chunk and sends one measured-pose hold command. It does not repeatedly
resend the last
policy target. Read and write errors stop the node and disconnect the arm.
These are software safeguards, not a substitute for calibrated limits and a
physical emergency stop. Check the first and last targets in dry run before
enabling motor writes.

To latch an emergency hold, publish `true` locally:

~~~bash
ros2 topic pub --once /so101/estop std_msgs/msg/Bool '{data: true}'
~~~

The latch rejects later policy trajectories and holds the measured pose on
the next control tick. Restart the bridge to clear it. ROS commands and software
timeouts are not a physical emergency stop; keep a hardware power cutoff
available for supervised tests. If the arm could fall when torque is removed,
support it before stopping the node.

## 11. Navigate to a point in the map

Sections 8 and 9 give the robot a map and a pose inside it. This section
adds the rest: measured wheel odometry, an EKF that fuses it with the
IMU, live obstacle detection, Nav2, and a command that sends the robot to
a named point.

### What is new

| File | Job |
| --- | --- |
| `mlkdrg_control/omni_kinematics.py` | Shared three-wheel kinematics. The drive's inverse kinematics and the odometry's forward kinematics are the same matrix, so they cannot drift apart. Pose integration uses the closed-form SE(2) exponential, which is exact for a constant twist instead of accumulating a turn-rate error like a Euler step. |
| `mlkdrg_control/omni_drive.py` | Now reads the three encoders with one sync-read per control cycle, integrates the measured body velocity, and publishes `nav_msgs/Odometry` on `/wheel/odom`. |
| `config/ekf.yaml` | `robot_localization` EKF. Owns `odom -> base_link`. |
| `urdf/mlkdrg.urdf.xacro` | Robot description: `base_link`, `base_footprint`, wheels, camera mast. |
| `config/nav2.yaml` | Nav2 tuned for a holonomic base with a forward-only camera. |
| `config/nav_mapping.rviz` | RViz layout: 2D and 3D map, camera, robot model, Nav2 plan and costmaps, goal tool. |
| `config/waypoints.yaml` | Named goals in the `map` frame. |
| `mlkdrg_control/nav_goal.py` | Sends one goal and waits for the result. |
| `launch/base.launch.py` | Description + drive + EKF, optionally teleop. |
| `launch/mapping.launch.py` | Base + SLAM in mapping mode + teleop. |
| `launch/navigation.launch.py` | Base + SLAM localization + obstacles + Nav2 + RViz. |

The frame tree and data flow:

~~~text
map ──> odom ──> base_link ──> base_footprint
                     ├────────> oak ──> oak_rgb_camera_optical_frame
                     └────────> wheels, camera mast

RTAB-Map  ──> /map (OccupancyGrid) and map -> odom
encoders  ──> /wheel/odom ─┬──> EKF ──> /odometry/filtered, odom -> base_link
mouse     ──> /mouse/odom ─┤
phone     ──> /phone/imu ──┤
OAK gyro  ─────────────────┘
/oak/rgbd/points ──> obstacles_detection ──> /obstacles ──> Nav2 costmaps
Nav2 ──> cmd_vel_nav ──> velocity_smoother ──> cmd_vel_smoothed
     ──> collision_monitor ──> /cmd_vel ──> omni_drive
~~~

Exactly one node publishes each transform: `robot_state_publisher` the
fixed links, the EKF `odom -> base_link`, RTAB-Map `map -> odom`, and the
DepthAI driver the camera frames. Nav2 runs through
`navigation_launch.py`, not `bringup_launch.py`, because AMCL and
`map_server` would duplicate what RTAB-Map already provides.

### Step 0: Complete device setup

Follow the [new-device mapping guide](docs/MAPPING_SETUP.md) first. It covers
the motor SDK, OAK-D/mouse permissions and phone app/network setup; these
are not supplied by `colcon build`. Use matching ROS apt package versions.
A previous workstation installation mixed `diagnostic_updater` versions,
causing `robot_localization` and `twist_mux` to abort with:

~~~text
undefined symbol: _ZN18diagnostic_updater7UpdaterC1E...
~~~

If this occurs, update/reinstall matching ROS packages as described in
the guide. It is not an expected prerequisite on a consistent fresh
installation. To check whether the EKF starts independently:

~~~bash
source /opt/ros/jazzy/setup.bash
ros2 run robot_localization ekf_node --ros-args \
  --params-file "$HOME/HCR_ws/install/mlkdrg_control/share/mlkdrg_control/config/ekf.yaml"
~~~

It should stay running instead of exiting with code 127. Press Ctrl+C.

### Step 1: Build

~~~bash
if declare -F deactivate >/dev/null; then deactivate; fi
cd "$HOME/HCR_ws"
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths src --ignore-src --rosdistro jazzy -y
colcon build --base-paths src --symlink-install --packages-select mlkdrg_control
source install/setup.bash
~~~

### Step 2: Measure the robot

The launch defaults include this chassis's measured wheel/base radii.
Re-measure for a different robot; these values determine distance and yaw:

| Value | Default | What it is |
| --- | --- | --- |
| `wheel_radius` | 0.0483 | Wheel radius in metres, loaded. |
| `base_radius` | 0.12781 | Centre of the base to each wheel contact. |
| `base_height` | 0.05 | Height of `base_link` above the floor. |
| Mapping `robot_radius` | 0.20 | In `config/mapping_costmap.yaml`, plus 0.01 m footprint padding. Include attached equipment when measuring. |
| Navigation `robot_radius` | 0.09 | Existing close-approach setting in `config/nav2.yaml`; it intentionally understates the chassis. Reconfigure before navigation on a new robot. |
| `wheel_ids` | `[7, 8, 9]` | Servo IDs, left, back, right. |

The drive scales wheel commands together when `max_raw_speed` is reached.
Keep commanded speeds within the calibrated base capability. Mouse CPI,
mount offsets and phone orientation are configured in
`config/odometry_sensors.yaml`; see the mapping guide for calibration.

### Step 3: Check the drive and odometry on blocks

Put the robot on blocks so the wheels spin free. Start the base with
teleop and motor writes enabled:

~~~bash
ros2 launch mlkdrg_control base.launch.py \
  enable_hardware:=true 'wheel_ids:=[7,8,9]' teleop:=true
~~~

In another sourced terminal:

~~~bash
ros2 topic echo /wheel/odom --field twist.twist
ros2 run tf2_ros tf2_echo odom base_link
~~~

Press `i` to drive forward. Each wheel must turn the direction that moves
the robot forward; flip any that do not with `wheel_signs`. Then check
the sign of the **measurement**: driving forward must make
`twist.twist.linear.x` positive, not negative. If a wheel reads
backwards, flip its entry in `encoder_signs`, which defaults to following
`wheel_signs`:

~~~bash
ros2 launch mlkdrg_control base.launch.py \
  enable_hardware:=true 'wheel_ids:=[7,8,9]' \
  'wheel_signs:=[1,-1,1]' 'encoder_signs:=[1,-1,1]' teleop:=true
~~~

Now put the robot on the floor and calibrate against a tape measure.
Drive straight for a marked 1.0 m and compare `tf2_echo odom base_link`;
if odometry reads 1.08 m over a true 1.00 m, scale `wheel_radius` by
1.00/1.08. Then spin exactly one full turn and check the yaw returns to
its starting value; a consistent error there is `base_radius`. Repeat
until both are within a few percent. **Everything downstream depends on
this step.**

### Step 4: Build a navigation map

Mapping now runs on wheel odometry, so tracking survives the moments the
camera sees nothing useful:

~~~bash
ros2 launch mlkdrg_control mapping.launch.py \
  enable_hardware:=true 'wheel_ids:=[7,8,9]'
~~~

A keyboard window opens. Drive slowly through the whole area the robot
will need to navigate, keeping textured surfaces in view and returning
through places you have already seen so RTAB-Map can close loops. Watch
the `/map` topic fill in:

~~~bash
ros2 topic echo /map --field info --once
ros2 topic hz /odometry/filtered
~~~

The mapping RViz layout shows the RGB-D scene with the RTAB-Map `MapCloud`
plugin on `/mapData`, alongside the white/free and black/occupied `/map`.
`Collision costs (obstacles and inflation)` overlays a real Nav2 costmap
on `/mapping_costmap/costmap` using RViz's `costmap` colour scheme. This
adds coloured obstacle and inflation bands; `Robot collision footprint`
draws the robot outline in red. Toggle the 3D RGB map display to inspect
the 2D collision costs without the scene obscuring them.

This mapping-only costmap starts no navigation controllers. Its parameters
are in `config/mapping_costmap.yaml`: 0.20 m chassis radius, 0.01 m footprint
padding, and 0.30 m inflation radius. These describe the chassis; adjust
the footprint if attached equipment extends beyond it. The saved `/map`
remains an occupancy grid; the costmap is calculated from it and live
camera obstacles. Disable the extra computation with
`mapping_costmap:=false` if only the original occupancy map is needed.

The map must cover everywhere you want to drive. The planner is
configured with `allow_unknown: false`, so the robot will refuse to plan
through space that was never surveyed. Back up the database before
stopping:

~~~bash
ros2 service call /rtabmap/backup std_srvs/srv/Empty '{}'
~~~

Then Ctrl+C and wait for RTAB-Map to finish writing the database.

### Step 5: Bring up navigation with the wheels off

Always do this first. Motor writes are disabled by default:

~~~bash
ros2 launch mlkdrg_control navigation.launch.py
~~~

RViz opens with the map, costmaps, plans, and the obstacle cloud. Check
each piece in another sourced terminal:

~~~bash
ros2 topic hz /obstacles
ros2 topic echo /map --field info --once
ros2 run tf2_ros tf2_echo map base_link
ros2 topic echo /rtabmap/info --field proximity_detection_id
ros2 lifecycle get /controller_server
~~~

`proximity_detection_id` must become nonzero: that is a live camera view
matched against a saved map node, and it is the only real proof the robot
knows where it is. `lifecycle get` should report `active` for the Nav2
servers. If the costmaps are empty, check that `/obstacles` is publishing
and that `/map` arrived.

Now click **2D Goal Pose** in RViz. A green global plan and a magenta
local plan should appear, and `/cmd_vel` should carry sensible values
while the wheels stay still:

~~~bash
ros2 topic echo /cmd_vel
~~~

Confirm the magnitudes are below the limits in Step 2 and that the
direction makes sense before enabling the motors.

### Step 6: Navigate for real

~~~bash
ros2 launch mlkdrg_control navigation.launch.py \
  enable_hardware:=true 'wheel_ids:=[7,8,9]'
~~~

Stand by with a hand on the power switch for the first run. Send a goal
either from RViz, or by pose:

~~~bash
ros2 run mlkdrg_control nav_goal --ros-args -p 'pose:=[1.0, 0.0, 0.0]'
~~~

`pose` is `[x, y, yaw_degrees]` in the `map` frame. The node waits for
RTAB-Map to confirm localization before sending anything, prints the
remaining distance as it drives, cancels the goal on Ctrl+C rather than
leaving the robot moving, and exits nonzero if the goal is not reached.

To record a reusable point, drive there and read the pose:

~~~bash
ros2 run tf2_ros tf2_echo map base_link
~~~

Add it to `config/waypoints.yaml`, rebuild, and go there by name:

~~~bash
ros2 run mlkdrg_control nav_goal --ros-args -p waypoint:=bench
~~~

### Blind spots: what this robot cannot see

The OAK-D is the only sensor. It looks forward through roughly a 70
degree wedge, and mounted a metre up and pitched 30 degrees down it
cannot see the floor immediately in front of the base. It sees **nothing
to the sides or behind.**

The configuration compensates in four ways, none of which is a
substitute for watching the robot:

- The local costmap keeps the surveyed static map, so mapped walls stay
  in the costmap after they leave the camera's view.
- `PreferForwardCritic` is weighted heavily and `vy_max` is half
  `vx_max`, so the robot drives forward rather than strafing blind.
- `nav2_collision_monitor` projects the commanded twist forward against
  `/obstacles` and stops the robot before contact.
- The planner refuses unknown space.

A person stepping in from the side, a low obstacle below the camera's
near edge, or anything behind the robot will not be detected. Add
bumpers or short-range sensors before unsupervised operation.

### Troubleshooting

| Symptom | Check |
| --- | --- |
| `ekf_node` exits with code 127 | Stale packages; see Step 0. |
| `/odometry/filtered` is silent | Is `/wheel/odom` publishing? With `enable_hardware:=false` the drive falls back to dead-reckoning the commanded velocity and logs a warning. |
| Odometry drifts badly when turning | `base_radius` is wrong, or an `encoder_signs` entry is flipped. Redo Step 3. |
| The robot reports moving but stands still | Wheels slipping, or `max_raw_speed` saturating. Compare `/wheel_speeds` against `/cmd_vel`. |
| Planner says the goal is unreachable | The goal is in unknown space. Extend the map with `mapping.launch.py`. |
| `/map` is empty or full of false obstacles | `base_height` does not match the real height of `base_link`; the grid height thresholds are derived from it. |
| Nav2 never activates | `ros2 lifecycle get` each server. A missing parameter section in `config/nav2.yaml` blocks the whole lifecycle manager. |
| Robot stops and will not move | `ros2 topic echo /collision_monitor_state`. Something is inside the stop polygon. |
| Nothing moves but plans look right | Is `enable_hardware:=true` set, and does `/cmd_vel` have a subscriber? |

### What was and was not verified

On the development workstation, live wheel/mouse/phone streams and the
EKF-to-RTAB-Map subscription chain have been observed. The mapping costmap
was also tested in an isolated ROS domain with static/live obstacles,
inflation, a published robot footprint, and no velocity publishers.
RGB-D point clouds and coloured cost overlays were visually checked in RViz.

A separate clean-machine installation has not been performed. Geometry,
encoder directions, mouse CPI, phone magnetic interference, and camera IMU
axes must be checked on each new robot. Navigation tuning and collision
avoidance still require supervised hardware validation; a coloured costmap
display alone does not validate them.
