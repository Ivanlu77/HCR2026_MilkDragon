# Set up a new computer for manual mapping

This is the complete mapping path for Ubuntu 24.04, ROS 2 Jazzy and Python
3.12. Use a graphical desktop for RViz and the keyboard window. The robot
needs an OAK-D with IMU, a Feetech three-wheel base, a floor-facing optical
mouse, and an Android phone with magnetometer. These instructions use the
current `ros2_inference` branch. LeRobot, PyTorch and the arm are optional
and are not needed for this mapping path.

## 1. Install ROS, clone and create the motor environment

Install ROS 2 Jazzy using the [official Ubuntu instructions](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html),
including the ROS apt repository. Then run:

```bash
sudo apt update
sudo apt install -y git python3.12-venv python3-colcon-common-extensions \
  python3-rosdep python3-numpy python3-opencv python3-pil gnome-terminal \
  ros-jazzy-depthai-ros-v3 ros-jazzy-rtabmap-ros \
  ros-jazzy-imu-filter-madgwick ros-jazzy-robot-localization \
  ros-jazzy-navigation2 ros-jazzy-nav2-bringup ros-jazzy-twist-mux \
  ros-jazzy-robot-state-publisher ros-jazzy-xacro \
  ros-jazzy-cv-bridge ros-jazzy-rviz2

mkdir -p "$HOME/HCR_ws/src"
git clone --branch ros2_inference \
  https://github.com/Ivanlu77/HCR2026_MilkDragon.git \
  "$HOME/HCR_ws/src/HCR2026_MilkDragon"

cd "$HOME/HCR_ws"
/usr/bin/python3.12 -m venv --system-site-packages venv
touch venv/COLCON_IGNORE
venv/bin/python -m pip install ftservo-python-sdk==2.0.1
```

If already cloned, use that checkout instead of cloning over it. Keep the
isolated colcon layout shown here: the drive finds `venv/bin/python` relative
to `install/mlkdrg_control`. Use Ubuntu's `/usr/bin/python3.12` explicitly:
a uv/pyenv Python earlier in PATH may not see Ubuntu's apt-installed NumPy
even with `--system-site-packages`. That option lets the motor venv use
ROS's system NumPy and Python packages. The camera/SLAM ROS driver is an apt
package, separate from the optional Python DepthAI SDK in README Section 8.
Jazzy uses `depthai_ros_driver_v3`; do not substitute the v2 driver. See the
[Luxonis driver installation](https://docs.luxonis.com/software-v3/depthai/ros/driver).

## 2. Install package dependencies and build

Use system Python for colcon, not an activated LeRobot venv:

```bash
if declare -F deactivate >/dev/null; then deactivate; fi
source /opt/ros/jazzy/setup.bash
cd "$HOME/HCR_ws"
if [ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]; then
  sudo rosdep init
fi
rosdep update
rosdep install --from-paths src --ignore-src --rosdistro jazzy -y
colcon build --base-paths src --symlink-install --packages-select mlkdrg_control
source install/setup.bash
venv/bin/python -c 'import rclpy, numpy, scservo_sdk; print("motor imports OK")'
ros2 pkg executables mlkdrg_control
ros2 launch mlkdrg_control mapping.launch.py --show-args
```

The last command only lists arguments; it does not open hardware. In **every
new ROS terminal**, source `/opt/ros/jazzy/setup.bash` and
`$HOME/HCR_ws/install/setup.bash`. Use the same `ROS_DOMAIN_ID` in all
terminals; leaving it unset uses domain 0. The phone uses UDP, not DDS, so it
does not need a ROS domain setting. Rebuild and source again after editing
configuration or adding launch files.

## 3. Give the user access to hardware

```bash
sudo usermod -aG dialout,plugdev "$USER"
cd "$HOME/HCR_ws/src/HCR2026_MilkDragon"
sudo cp config/80-mlkdrg-oak.rules config/99-mlkdrg-odom-mouse.rules \
  /etc/udev/rules.d/
sudo udevadm control --reload-rules
```

Sign out and back in for group membership, then unplug/replug the OAK-D,
base controller and odometry mouse. Inspect the actual devices:

```bash
ls -l /dev/serial/by-id/
ls -l /dev/input/by-id/*event-mouse
lsusb
groups
```

The bundled mouse rule matches **HP USB Optical Mouse, USB ID 03f0:094a**.
For a different mouse, adapt that rule's vendor/product IDs from `lsusb`
before installing it. Select the floor sensor, not the desktop mouse: the
node grabs it exclusively and the rule tells the desktop to ignore it.
Use a USB 3 data connection and adequate power for the OAK-D. Only one
process may own the camera or motor serial bus. Stop standalone camera
tests, arm bridges and other drive nodes before mapping.

## 4. Set up the phone compass

Use the project's **Phone IMU** Android app, not an arbitrary compass app.
Its source is on the repository's `base-odometry` branch under
`odometry/phone_imu_app` ([source](https://github.com/Ivanlu77/HCR2026_MilkDragon/tree/base-odometry/odometry/phone_imu_app)).
An APK is not bundled in this ROS checkout. Install an existing project
`PhoneImu.apk`, or build it on Windows using the source's `build.py`:

```powershell
git clone --single-branch --branch base-odometry `
  https://github.com/Ivanlu77/HCR2026_MilkDragon.git PhoneImuSource
cd PhoneImuSource\odometry\phone_imu_app
$env:ANDROID_DEV = 'C:\android-dev'
python build.py --install
```

Before running the build, put a JDK supporting Java 11 compilation in
`C:\android-dev\jdk`, and an Android SDK in `C:\android-dev\sdk` with
`platforms\android-35`, `build-tools\35.0.0` and `platform-tools` installed.
Enable USB debugging on the phone and authorize the PC for `--install`.
The existing build script invokes Windows `.exe`/`.bat` tools; it cannot
run unchanged on Ubuntu. This app preparation is separate from setting up
the robot computer and is only needed once per phone.

Connect the phone and robot computer to the same Wi-Fi/hotspot. Find the
computer's Wi-Fi IPv4 address with `ip -4 addr`; in the app, set **SEND TO**
to that address with port **5005**, for example `192.168.43.10:5005`.
Use the computer's address, not the phone/hotspot address. Start streaming
and keep the app active. If a firewall is enabled, allow UDP 5005 from the
phone's actual IP. `phone_ip:=` is an optional sender filter, not a target.

Mount the phone flat with its top edge pointing forward; calibrate its
magnetometer away from the motors, then keep its mount fixed. The receiver
expects JSON packets with `t` (phone boot time in seconds), `yaw_rv` (ENU
yaw in radians), `mag` (three microtesla values) and `mag_acc`; the project
app also sends `t_grv`. A phone without a magnetometer cannot supply this
heading reference. A constant mounting offset can be set in
`config/odometry_sensors.yaml`.

## 5. Check geometry and sensor calibration

These defaults describe the current robot, not every device:

| Setting | Current value | How to change it |
| --- | --- | --- |
| Base serial device | `usb-1a86_USB_Single_Serial_58CD176774-if00` | `port:=/dev/serial/by-id/...` |
| Wheel IDs, left/back/right | `[7,8,9]` | `'wheel_ids:=[7,8,9]'` |
| Wheel radius / base radius | 0.0483 / 0.12781 m | `wheel_radius:=... base_radius:=...` |
| Camera centre / downward pitch | `(0,0,1.0)` m / 0.5323 rad | `cam_pos_x/y/z:=... cam_pitch:=...` |
| Mouse device | HP optical `...-event-mouse` | `mouse_device:=/dev/input/by-id/...` |
| Mouse scale / mount | 587.9 CPI, -1.21°, `(0.0034,0.0017)` m | `config/odometry_sensors.yaml` |
| Mapping collision radius / inflation | 0.20 / 0.30 m | `config/mapping_costmap.yaml` |

The camera IMU axis correction is for an OAK-D BW1098OBC with BNO086;
verify stationary roll/pitch for a different camera model before using it.
The mouse mount offset is measured forward/left from the base centre.
Calibrate its CPI using `counts / measured_metres * 0.0254`; recheck when
changing the mouse or floor clearance. README Section 11 explains wheel
direction and distance checks. Its `mouse_distance_test` tool **commands
motion**, and requires the normal `mouse_odom` reader to be stopped.

The selector sends mouse **vx, vy** to the EKF while the mouse is connected,
and switches to wheel **vx, vy** if mouse messages stop for 0.2 seconds.
Phone **yaw** and OAK-D **yaw rate** remain EKF inputs. Wheel yaw rate is
not fused. `use_mouse:=false` selects wheel translation. The diagnostic
`use_ekf:=false` mode bypasses the selector and uses wheel odometry directly;
without the phone, gyro-only heading drifts. The bundled compass settings
preserve the existing robot's permissive magnetic-quality thresholds;
they do not reject normal magnetic disturbances. For quality rejection,
set `min_mag_accuracy: 2` and `field_range_ut: [25.0, 65.0]` in the sensor
configuration after checking the mounted phone's readings.

## 6. Check the full stack before driving

Start with motor writes and keyboard disabled, and use a separate database:

```bash
source /opt/ros/jazzy/setup.bash
source "$HOME/HCR_ws/install/setup.bash"
ros2 launch mlkdrg_control mapping.launch.py \
  enable_hardware:=false teleop:=false \
  database_path:=/tmp/mlkdrg_setup_check.db
```

This still opens the OAK-D, mouse and phone receiver. With hardware disabled,
wheel odometry integrates commanded velocity rather than reading encoders;
this checks software and sensors, not motor communication or calibration.
In another sourced terminal run each rate check for a few seconds, stopping
it with Ctrl+C before the next:

```bash
ros2 topic hz /oak/rgb/image_raw
ros2 topic hz /oak/imu/data_filtered
ros2 topic hz /wheel/odom
ros2 topic hz /mouse/odom
ros2 topic hz /phone/imu
ros2 topic hz /odometry/filtered
ros2 topic echo /map --field info --once
ros2 lifecycle get /mapping_costmap/costmap
ros2 topic hz /mapping_costmap/costmap
ros2 run tf2_ros tf2_echo map base_link
```

All sensor streams should be live and the costmap should become `active`
after TF is available. `/map` and `/mapData` may update only when new
keyframes are added: lack of a steady rate while stationary is not itself
a failure. Check that RViz's `3D RGB map (RTAB-Map)` contains a scene, and
`Collision costs (obstacles and inflation)` shows coloured bands over the
white free space. The red outline is the robot footprint. Toggle the 3D
display off or use a top-down view when inspecting 2D costs. `/map` itself
is a black/white/grey occupancy grid; the colours are a separate costmap.
`mapping_costmap:=false` disables that computation, not the underlying map.

Stop the check launch with Ctrl+C and wait for the database-save message.
Only one full stack should run at a time.

## 7. Build and save the real map

After verifying encoder directions and measured distances on your robot:

```bash
mkdir -p "$HOME/.ros"
ros2 launch mlkdrg_control mapping.launch.py \
  enable_hardware:=true 'wheel_ids:=[7,8,9]' \
  port:=/dev/serial/by-id/usb-1a86_USB_Single_Serial_58CD176774-if00
```

Replace the port/IDs with those found in Step 3 and pass any geometry/mouse
overrides from Step 5. **Mapping enables hardware by default**; always make
the choice explicit on a new device. Focus the keyboard window and move
slowly (defaults: 0.12 m/s, 0.6 rad/s). Revisit previously seen places for
loop closures. The costmap/footprint are a visualization during manual
mapping, not an automatic brake for keyboard commands.

The default database is `$HOME/.ros/mlkdrg_oakd_map.db`. An existing database
is extended, not erased. For a new map pass a different absolute
`database_path` and create its parent directory first. Stop with Ctrl+C in
the launch terminal and wait for `Saving database/long-term memory...done!`.
Keep the `.db` for later localization; do not close the terminal or kill
RTAB-Map while it is saving.

To export the **default** database while mapping is running, use another
sourced terminal:

```bash
cd "$HOME/HCR_ws/src/HCR2026_MilkDragon"
bash scripts/export_map.sh lab
```

This writes the occupancy map (`.pgm`, `.yaml`, `.png`), a database copy and
colour cloud/trajectory exports under `$HOME/HCR_ws/maps`. After stopping,
`bash scripts/export_map.sh lab --offline` exports the database/cloud only;
save the 2D grid while `/map` is live. For a custom database, this helper's
default path is unsuitable: copy that `.db` after clean shutdown, and save
the live grid using `ros2 run nav2_map_server map_saver_cli -t /map -f lab`.
The saved occupancy image does not include the coloured inflation overlay.

## Troubleshooting on a new device

| Symptom | Check |
| --- | --- |
| `scservo_sdk` cannot be imported | Install the pinned SDK into `HCR_ws/venv`, check the import command in Step 2, and keep the isolated colcon layout. |
| Camera not found or permission denied | USB power/data cable, OAK rule, group login, and other camera owners. The v3 driver must be installed. |
| Mouse device missing/permission denied | Correct `event-mouse` link, matching USB IDs in the rule, and `plugdev` membership after a fresh login. |
| `/phone/imu` silent | App streaming to PC Wi-Fi IP:5005, firewall/AP isolation, phone magnetometer, and optional sender filter. Node logs report packet/accepted counts. |
| Only a flat cloud in RViz | Use the bundled `MapCloud` on `/mapData`, RGB8, not grid-derived `/cloud_map`. For an existing database, use the display's `Download map` action (namespace `rtabmap`). |
| Only black/white 2D map | Enable the collision-cost display, check `/mapping_costmap/costmap` and its `active` lifecycle state; costs appear around observed obstacles. |
| RViz shader/OpenGL error | Use the desktop's working GPU driver. No NVIDIA GPU is required; Xorg/Wayland does not select the colour scheme. For a correctly installed PRIME/NVIDIA system, optionally launch with `__NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia ros2 launch ...`; try `LIBGL_ALWAYS_SOFTWARE=1` to diagnose a driver issue. |
| `ekf_node`/`twist_mux` undefined-symbol error | Mixed apt package versions: update/reinstall matching `robot-localization`, `twist-mux` and `diagnostic-updater` packages, then retry. This was a historical workstation issue, not a mandatory fresh-install step. |
| Nodes invisible from another terminal | Same ROS domain, sourced workspace, and no stale DDS configuration. |

The README and launch files are checked on the development workstation;
an independent clean-machine installation and each new robot's geometry,
magnetic environment and camera IMU axes still need validation on that device.
