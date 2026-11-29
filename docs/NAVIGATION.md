# Mapping, localization and navigation

How the base knows where it is, how to survey a map, and how to drive to a
point in it. Install everything in [SETUP.md](SETUP.md) first. To run the
whole robot (navigation + tasks + voice) use `start.sh`, described in
[LAUNCH_INSTRUCTIONS.md](LAUNCH_INSTRUCTIONS.md); this page covers the
navigation half on its own.

Every terminal:

```bash
source /opt/ros/jazzy/setup.bash
source ~/HCR_ws/install/setup.bash
```

## 1. How it fits together

Three omni wheels (Feetech STS3215, IDs 7/8/9 = left/back/right) and one
environment sensor: an OAK-D on a mast, 1.0 m up, pitched 30.5° down.

```text
map ──> odom ──> base_link ──> base_footprint, wheels, mast
                     └───────> oak ──> camera frames, oak_imu_corrected

wheel encoders (omni_drive) ─> /wheel/odom       vx, vy ─┐
floor mouse (mouse_odom) ────> /mouse/odom       vx, vy ─┤
phone compass (phone_compass) > /phone/imu       yaw ────┼─> EKF ─> /odometry/filtered
OAK-D gyro (Madgwick) ───────> /oak/imu/data_filtered    │          odom -> base_link
                                                 yaw rate┘
OAK-D RGB-D ─┬─> RTAB-Map ─> /map, map -> odom
             └─> /oak/rgbd/points ─> obstacles_detection ─> /obstacles ─> Nav2 costmaps

Nav2 ─> velocity_smoother ─> collision_monitor ─> /cmd_vel_nav_safe ─┐
MoveTo in-place turns ─────────────────────────> /cmd_vel_turn ──────┼─> twist_mux ─> /cmd_vel ─> omni_drive
keyboard window / console keys ────────────────> /cmd_vel_teleop ────┘
```

| Transform | Published by (exactly one each) |
| --- | --- |
| `map -> odom` | RTAB-Map |
| `odom -> base_link` | `robot_localization` EKF (`config/ekf.yaml`) |
| `base_link -> oak -> ...` | DepthAI driver, from `cam_pos_x/y/z` and `cam_pitch` |
| `oak -> oak_imu_corrected` | static transform in `oakd_slam.launch.py` |
| `base_link -> base_footprint`, wheels, mast | `robot_state_publisher` (`urdf/mlkdrg.urdf.xacro`) |

`twist_mux` (`config/twist_mux.yaml`) runs only in `navigation.launch.py`.
Priorities: keyboard 100 > turn 50 > Nav2 10; a source that is silent for
0.5 s gives way. In `base.launch.py` and `mapping.launch.py` there is no
mux and the keyboard writes `/cmd_vel` directly.

| Launch file | Starts |
| --- | --- |
| `base.launch.py` | description, `omni_drive`, EKF, mouse, compass; `teleop:=true` adds the keyboard window |
| `mapping.launch.py` | base + RTAB-Map mapping + keyboard + display costmap + RViz + debug console |
| `navigation.launch.py` | base + RTAB-Map localization + obstacles + `twist_mux` + Nav2 + RViz |
| `oakd_slam.launch.py` | camera + IMU filter + RTAB-Map only (included by the two above) |

## 2. Numbers to check on your robot

Defaults describe the current robot. Pass launch arguments to any of the
three launch files; edit the YAML files for the rest.

| Setting | Default | Where |
| --- | --- | --- |
| Wheel serial port | `/dev/serial/by-id/usb-1a86_USB_Single_Serial_58CD176774-if00` | `port:=` |
| Wheel IDs (left, back, right) | `[7,8,9]` (`base.launch.py`: `[0,0,0]`, must be given) | `'wheel_ids:=[7,8,9]'` |
| Wheel / base radius | 0.0483 / 0.12781 m | `wheel_radius:=` `base_radius:=` |
| Height of `base_link` | 0.05 m | `base_height:=` (also sets RTAB-Map's grid heights) |
| Wheel / encoder direction | `[1,1,1]` / follows `wheel_signs` | `wheel_signs:=` `encoder_signs:=` |
| Camera position / pitch | `(0, 0, 1.0)` m / 0.5323 rad | `cam_pos_x/y/z:=` `cam_pitch:=` |
| Mouse device | `/dev/input/by-id/usb-PixArt_HP_USB_Optical_Mouse-event-mouse` (the one floor mouse, found by its USB name on any port; see `config/odometry_sensors.yaml`) | `mouse_device:=` |
| Mouse scale / mount | 587.9 CPI, -1.21°, (0.0034, 0.0017) m | `config/odometry_sensors.yaml` |
| Compass mount offset, declination | 0°, 0° | `config/odometry_sensors.yaml` |
| Nav2 robot radius / inflation | 0.09 / 0.14 m (see [Known limits](#9-known-limits)) | `config/nav2.yaml` |
| Nav2 speed limits (x, y, yaw) | 0.5 m/s, 0.4 m/s, 1.0 rad/s (above what the present servos reach, see below); Nav2 ends on the position only and the MoveTo server then turns to the waypoint heading | `config/nav2.yaml` (MPPI and `velocity_smoother`) |
| Mapping display radius / inflation | 0.20 / 0.30 m | `config/mapping_costmap.yaml` |

The drive saturates at `max_raw_speed`, 3000 (about 0.26 m/s forward) when
started by the navigation or base launch: the 12 V STS3215 wheel servos
turn at most 45 rpm (3072 steps/s), so `omni_drive` accepts no more. Above
it all three wheels are scaled down together, without an error. A faster
robot needs faster servos (the ST3215-HS turns at 106 rpm) or larger
wheels.

**Wheel check** (new robot, or after changing wheels or wiring). Put the
robot on blocks:

```bash
ros2 launch mlkdrg_control base.launch.py \
  enable_hardware:=true 'wheel_ids:=[7,8,9]' teleop:=true
ros2 topic echo /wheel/odom --field twist.twist      # second terminal
```

1. In the keyboard window hold `W` (keys: `W`/`S` forward/back, `A`/`D`
   slide, `Q`/`E` turn). Each wheel must turn the way that moves the robot
   forward; fix with `'wheel_signs:=[1,-1,1]'`.
2. `linear.x` must be positive while driving forward; if not, set
   `encoder_signs` for that wheel.
3. On the floor, drive a taped 1.0 m and compare
   `ros2 run tf2_ros tf2_echo odom base_link`. Scale `wheel_radius` by
   true/reported distance. Spin one full turn; a constant yaw error is
   `base_radius`.

**Mouse scale** (new mouse or floor clearance). `mouse_distance_test`
*drives the robot* and reads the mouse itself, so the base must run with
`use_mouse:=false`:

```bash
ros2 launch mlkdrg_control base.launch.py \
  enable_hardware:=true 'wheel_ids:=[7,8,9]' use_mouse:=false
ros2 run mlkdrg_control mouse_distance_test --ros-args -p counts:=10000
```

Measure the real distance: `counts_per_inch = counts / metres * 0.0254`.

## 3. Phone compass

The phone gives the EKF a heading that does not drift. Without it
(`use_compass:=false`) heading comes from the gyro alone and drifts.

1. Install the project's **Phone IMU** app (source: branch `base-odometry`,
   `odometry/phone_imu_app`; built on Windows with its `build.py`).
2. Put phone and robot computer on the same Wi-Fi. In the app set
   **SEND TO** to the computer's address, port **5005** (UDP). The debug
   console's Connections drawer shows the address to type and whether
   packets arrive.
3. Mount the phone flat, top edge pointing forward, away from the motors.
   Calibrate its magnetometer, then do not move the mount.
4. Check: `ros2 topic hz /phone/imu`.

`phone_ip:=<address>` accepts packets from that phone only. The packaged
settings accept every reading; to reject magnetically disturbed ones set
`min_mag_accuracy: 2` and `field_range_ut: [25.0, 65.0]` in
`config/odometry_sensors.yaml`.

## 4. Map sets

A map set is one surveyed map with the waypoints placed in it:

```text
~/HCR_ws/map_sets/<name>/
    map.db           RTAB-Map database
    waypoints.yaml   named poses in this map
```

The two files are all there is to a set. To use one on another computer,
copy its folder there, with nothing running on either side:

```bash
rsync -av --progress ~/HCR_ws/map_sets/1/ <user>@<jetson>:HCR_ws/map_sets/1/
```

Sets made before 2026-11-18 are in `~/.ros/mlkdrg_maps/`; move them once:
`mv ~/.ros/mlkdrg_maps ~/HCR_ws/map_sets`.

- The set used by default is `active` in `config/map_sets.yaml` (`"1"`).
  Choosing a set on the debug console's map overrides it (stored in
  `~/HCR_ws/map_sets/active`).
- `map:=<name>` on `mapping.launch.py`, `navigation.launch.py`,
  `task_manager.launch.py` or `start.sh` uses another set for that run.
  Names: letters, digits, `-`, `_`. Navigation and the Task Manager must
  use the same set; `start.sh map:=2` passes it to both.
- Each launch logs `Map set '<name>': .../map.db (existing map / no map yet)`.
- `database_path:=<file>` overrides the set's database only.

## 5. Build a map

**`mapping.launch.py` enables the motors by default.** First check the
sensors with the motors off and a throw-away database:

```bash
ros2 launch mlkdrg_control mapping.launch.py \
  enable_hardware:=false teleop:=false database_path:=/tmp/check.db
```

```bash
ros2 topic hz /oak/rgb/image_raw          # one at a time, Ctrl+C between
ros2 topic hz /oak/imu/data_filtered
ros2 topic hz /wheel/odom
ros2 topic hz /mouse/odom
ros2 topic hz /phone/imu
ros2 topic hz /odometry/filtered
ros2 lifecycle get /mapping_costmap/costmap       # active
ros2 run tf2_ros tf2_echo map base_link
```

`/map` updates only when RTAB-Map adds a keyframe, so it has no steady
rate while the robot stands still. Stop with Ctrl+C, then survey:

```bash
ros2 launch mlkdrg_control mapping.launch.py map:=2      # omit map:= for the active set
```

Or `~/HCR_ws/start_mapping.sh 2` (`scripts/start_mapping.sh`): it builds
when needed, checks for the floor mouse, the BNO08x board and the wheel
port, and runs the line above with `odom:=mouse_bno` (mouse position,
BNO08x heading). `--extend`, `--dry`, `--console`, `--no-viz`; `-h` for
the rest.

1. Every survey starts an empty map, whose origin is where the robot
   stands at that moment: that becomes the `home` waypoint. A map the set
   already had is moved to `~/HCR_ws/map_sets/.old/<name>_<date>_<time>/`
   together with its waypoints, which mean nothing in the new map; delete
   those folders when they are no longer wanted. `fresh:=false` extends
   the set's map instead.
2. Drive with the keyboard window (`W/S`, `A/D`, `Q/E`; 0.12 m/s,
   0.6 rad/s) or the debug console's keyboard drive
   (`http://127.0.0.1:8090`). Move slowly, keep textured surfaces in view,
   and come back through places already seen so RTAB-Map can close loops.
3. Cover every place the robot must drive: the planner refuses unknown
   space.
4. RViz shows the 3D scene, the grey/white/black `/map` and a coloured
   costmap with the red robot footprint. That costmap is a display only:
   nothing brakes for you while mapping.
5. Stop with Ctrl+C in the launch terminal and wait for
   `Saving database/long-term memory...done!`. Do not kill it.

Options: `teleop:=false`, `console:=true`, `mapping_rviz:=false`,
`rtabmap_viz:=false`, `mapping_costmap:=false`.

**Export** a copy (2D grid `.pgm/.yaml/.png`, database, coloured cloud,
trajectory) to `~/HCR_ws/maps/`:

```bash
scripts/export_map.sh lab                  # while mapping runs
scripts/export_map.sh lab --offline        # after Ctrl+C: no 2D grid
MAP_SET=2 scripts/export_map.sh lab2       # another set
```

## 6. Navigate

**Motors off first** (the default). Start where the camera sees a surveyed
area:

```bash
ros2 launch mlkdrg_control navigation.launch.py            # map:=<name> for another set
```

```bash
ros2 topic hz /obstacles
ros2 topic echo /info --field proximity_detection_id       # must become nonzero
ros2 lifecycle get /controller_server                       # active
ros2 topic echo /cmd_vel                                    # after a goal: sane values
```

A nonzero `proximity_detection_id` (or `loop_closure_id`) is the only
proof that the robot knows where it is. A `map -> base_link` transform is
not: at startup RTAB-Map republishes the correction saved in the database.
Click **2D Goal Pose** in RViz: a global and a local plan should appear and
`/cmd_vel` should stay under the limits in section 2 while the wheels
stand still.

**Motors on.** Keep a hand on the power switch for the first run:

```bash
ros2 launch mlkdrg_control navigation.launch.py enable_hardware:=true
```

Options: `teleop:=true` opens a keyboard window that overrides Nav2 while
a key is held (0.06 m/s, 0.3 rad/s); `mapping:=true` keeps extending the
map while navigating; `nav_rviz:=false`, `rtabmap_viz:=false`.

### Send a goal

| How | Command |
| --- | --- |
| RViz | **2D Goal Pose** |
| Pose `[x, y, yaw_degrees]` in `map` | `ros2 run mlkdrg_control nav_goal --ros-args -p 'pose:=[1.0, 0.0, 90.0]'` |
| Named waypoint | `ros2 run mlkdrg_control nav_goal --ros-args -p waypoint:=home` |
| Debug console | **Go** beside a waypoint (needs `task_manager.launch.py`, which runs the MoveTo server) |
| A task | The Task Manager sends `MoveTo` goals; see [INTERFACE_SPEC.md](INTERFACE_SPEC.md) |

`nav_goal` and the MoveTo server (`move_to_server`) both wait up to 60 s
for RTAB-Map to confirm localization before sending anything
(`require_localization:=false` skips this), and stop the robot when
cancelled. `nav_goal` prints the remaining distance and exits nonzero if
the goal is not reached.

### Waypoints

Waypoints live in the map set's `waypoints.yaml` and are read again for
every goal, so no restart is needed. Set them on the debug console's map
(**Place** or **Here**): see the console section of
[LAUNCH_INSTRUCTIONS.md](LAUNCH_INSTRUCTIONS.md). The tasks use `home`,
`user_delivery`, `box`, `table`, `light_switch` and `rubbish_bin`. To edit
by hand:

```yaml
waypoints:
  home: {x: 0.0, y: 0.0, yaw_degrees: 0.0}
```

A new set starts from `config/waypoints.yaml` (`home` at the map origin).

## 7. What the robot cannot see

The OAK-D sees a forward wedge of about 70°. It does **not** see the floor
just in front of the base, the sides, or anything behind, and the base can
strafe. The configuration compensates, but does not replace supervision:

- both costmaps keep the surveyed map, so walls stay known out of view;
- forward motion is preferred (`PreferForwardCritic`, lower `vy_max`);
- `collision_monitor` stops for `/obstacles` inside its stop polygon;
- the planner refuses unknown space (`allow_unknown: false`).

A person stepping in from the side, a low object under the camera's near
edge, or anything behind is not detected. Do not run unsupervised.

## 8. Troubleshooting

| Symptom | Check |
| --- | --- |
| Camera does not open | Another program holds the OAK-D (`oakd_pointcloud`, a second launch); USB 3 cable; udev rule ([SETUP.md](SETUP.md)) |
| `/mouse/odom` silent | Device path, udev rule, `plugdev` group after a new login |
| `/phone/imu` silent | App streaming to this PC's Wi-Fi address, port 5005; firewall; `phone_ip` filter |
| `/odometry/filtered` silent | `/wheel/odom` missing? `ekf_node` exiting with `undefined symbol ... diagnostic_updater`: mixed apt versions, run `sudo apt update && sudo apt upgrade` |
| Odometry wrong when turning | `base_radius`, or a flipped `encoder_signs` entry: redo the wheel check |
| Robot reports motion but stands still | Wheel slip or speed saturation: compare `/wheel_speeds` with `/cmd_vel` |
| `/map` empty or full of false obstacles | `base_height` does not match the real robot |
| Never localizes (`proximity_detection_id` stays 0) | Return to a well-lit, surveyed view; a new place must be mapped first; wrong map set |
| Goal rejected or unreachable | Goal in unknown space: extend the map. Waypoint not set in this map set |
| Nav2 servers not `active` | `ros2 lifecycle get <server>`; a missing section in `config/nav2.yaml` blocks them all |
| Plans look right, robot stands still | `enable_hardware:=true`? `ros2 topic echo /collision_monitor_state`: something is in the stop polygon. A keyboard key held (mux priority)? |
| RViz shows only a flat cloud | Use the `MapCloud` display on `/mapData`; for an existing database use its **Download map** |
| RViz OpenGL error | GPU driver; try `LIBGL_ALWAYS_SOFTWARE=1` to confirm |

## 9. Known limits

- Nav2's `robot_radius` (0.09 m) and inflation (0.14 m) are a deliberate
  close-approach tuning and understate the chassis (about 0.20 m). The
  robot can clip corners; re-tune before using another room or robot.
- Navigation tuning and the collision monitor have only been checked under
  supervision. No bumpers or side/rear sensors.
- The OAK-D IMU axis correction is for the BW1098OBC board with a BNO086.
  For another camera check that roll and pitch are near zero at rest.
- Compass heading is disturbed near steel, motors and batteries; the
  packaged settings do not reject such readings.

## 10. Design notes

For anyone changing the code:

- **One owner per transform.** Nav2 is started through
  `navigation_launch.py`, not `bringup_launch.py`: AMCL and `map_server`
  would publish `map -> odom` and `/map` a second time. Camera frames are
  not in the URDF because the DepthAI driver publishes them.
  `base_footprint` is a child of `base_link`, since the EKF publishes
  `odom -> base_link`.
- **Odometry lives in `omni_drive`.** Only one process can own the servo
  bus. Each cycle reads the three encoders in one sync-read, then writes
  speeds. Position deltas are integrated (not the speed register) with the
  exact SE(2) step; drive and odometry share one wheel matrix
  (`omni_kinematics.py`). With `enable_hardware:=false` it integrates the
  commanded velocity instead.
- **What the EKF fuses.** Velocities `vx, vy` from wheels and mouse, yaw
  rate from the OAK-D gyro, yaw from the phone (relative to its first
  reading). Not wheel yaw rate (slip), not IMU acceleration (the IMU is
  1 m up a mast), not the Madgwick yaw (no magnetometer).
- **The mouse goes quiet when it loses the floor**, so the EKF falls back
  to the wheels.
- **RTAB-Map** runs with `odom_source:=wheel` (it only supplies
  `map -> odom`), constrained to the floor plane (`Reg/Force3DoF`,
  `Optimizer/Slam2D`), with ray tracing so the grid can clear, and with
  grid heights derived from `base_height`. Ground is segmented by surface
  normal, not a height cut, because the camera looks 30° down. It is given
  absolute topic names because its launch file namespaces relative ones.
  Its `/info` topic is in the root namespace, not `/rtabmap/info`.
- **Nav2** uses MPPI with `motion_model: "Omni"` (the other controllers
  cannot strafe) and the static layer in the local costmap too, so mapped
  walls beside the robot do not vanish when they leave the camera's view.
- **`oakd_slam.launch.py` alone** defaults to `odom_source:=visual`
  (RTAB-Map's own visual odometry) and to the database
  `~/.ros/mlkdrg_oakd_map.db`, for testing the camera without the base.
- **`oakd_pointcloud`** is a separate test node (venv Python, DepthAI 3)
  that publishes a gravity-aligned cloud on
  `/mlkdrg_control/oakd/points`. It opens the camera itself, so it cannot
  run together with any of the launch files above.
