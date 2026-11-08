# MilkDragon navigation — working context

**Purpose of this file.** A standalone snapshot of the SLAM and
navigation work: what exists, why it was built that way, what is proven,
what is not, and what to do next. Paste it into a new session (or read it
yourself after a break) to pick up without re-deriving anything.

This covers **only the SLAM/navigation half** of the repository. The
SO-101 arm and Pi0.5 inference subsystem is unrelated and untouched; see
`README.md` Section 10 and `SO101_PI05_SYSTEM_ZH.md` for that.

| | |
| --- | --- |
| Written | 2026-11-03 |
| Branch | `ros2_inference`, on top of `a65933f` |
| State | Committed on `ros2_inference` (2026-11-06). |
| Platform | Ubuntu 24.04.4, ROS 2 Jazzy, Python 3.12 |
| Goal | Robot drives autonomously to a point specified in a saved map. |
| Hardware status | Run on the real robot on 2026-11-06; see the update below. Sections 2–12 are the original 2026-11-03 snapshot. |

---

## Update 2026-11-07 — portable mapping setup and RViz

The current setup entry point is [docs/MAPPING_SETUP.md](docs/MAPPING_SETUP.md).
Manual mapping now includes a standalone display costmap and red collision
footprint, without starting navigation controllers. RViz reconstructs the
RGB-D scene with `MapCloud` on `/mapData`, alongside the coloured costmap
on `/mapping_costmap/costmap`. Navigation's separate close-approach costmap
settings are unchanged.

Mouse and phone calibration live in `config/odometry_sensors.yaml`. The
launch files no longer force NVIDIA rendering; GPU selection is optional
and device-specific. The NVIDIA workaround described in the dated hardware
session below is historical. The README also replaces its old EKF-blocker
and geometry claims with the current setup instructions.

---

## Update 2026-11-06 — first hardware session

Resolved / changed since the snapshot below:

- **EKF blocker fixed** (`ros-jazzy-robot-localization` upgraded); `twist_mux`
  works again too.
- **Odometry sources** used by the EKF (`config/ekf.yaml`):
  **optical floor mouse** (`mouse_odom`, vx, vy) while connected; wheel
  encoders (vx, vy) only after mouse messages time out. The selector
  passes one translation source at a time. OAK-D gyro (yaw rate) and **phone
  compass** (`phone_compass`, absolute yaw, relative to first reading,
  never rejected). Wheel yaw rate is no longer fused.
- **Calibrated** with `mouse_distance_test` (3 tape-measured runs, 1.30 m):
  mouse 587.9 counts/inch, `wheel_radius` 0.0483 m. `base_radius`
  0.12781 m from the `base-odometry` branch.
- **RTAB-Map grid bug:** `Grid/Sensor` was `0` (= laser scan in 0.23), so
  the 2D map was always empty. Now `1` (depth). Stricter noise filtering
  plus `GridGlobal/*` cleanup removes depth-noise specks.
- **RViz Map display** fails on the Intel/Mesa GPU (shader link error);
  launches run RViz on the NVIDIA GPU via PRIME offload.
- **One-session workflow:** `navigation.launch.py mapping:=true
  teleop:=true` = SLAM + keyboard + Nav2 + RViz (`config/nav_mapping.rviz`)
  + RTAB-Map viewer. Keyboard and Nav2 share the wheels through
  `twist_mux` (keyboard priority). Export maps with
  `scripts/export_map.sh <name>`.
- **Nav2 deliberately tuned for close approach:** holonomic (MPPI Omni),
  max 0.10 / 0.08 / 0.5, and the robot is modelled at **half size**
  (`robot_radius` 0.09 vs a real 0.18 m chassis; inflation 0.14; small
  collision-monitor stop box). The real chassis can touch obstacles that
  Nav2 believes it clears. Real-size values are in comments in
  `config/nav2.yaml`. The URDF body/wheels are drawn at the same half size
  under the camera; drive kinematics still use the real `base_radius`.

Still open: mouse mount angle/offset are the `base-odometry` branch
values (not re-measured); the compass on the robot reads a disturbed
field (~80 µT); no side/rear sensing.

---

## 1. The robot

- Three-wheel **omnidirectional** base. Wheels at 150°, −90°, 30°,
  driven by Feetech STS3215 servos in Wheel Mode (IDs 7, 8, 9) over one
  serial bus at 1 Mbaud.
- **OAK-D (BW1098OBC, BNO086 IMU)** on a mast, nominally 1.0 m above
  `base_link`, pitched ~30.5° down (`cam_pitch: 0.5323` rad).
- The OAK-D is the **only** environment sensor. No lidar, no bumpers, no
  ultrasonics, no wheel-independent position reference.
- Two separate USB serial controllers exist. `…58CD176774` is the
  **wheels**; `…58CD176748` is the **arm**. Easy to mix up.

Top speed is bounded by the drive: with `wheel_radius 0.05` and
`max_raw_speed 2500`, pure-forward motion saturates near **0.22 m/s**.
Commanding more makes the inverse kinematics scale all three wheels down
proportionally, so the robot moves *slower than commanded* with no error.

---

## 2. What existed before this work

Working: `omni_drive` (open-loop `/cmd_vel` → wheels, **write-only**),
`oakd_slam.launch.py` (RTAB-Map visual SLAM, mapping + relocalization,
verified on a ~0.74 × 0.73 m desk-scale test map), `oakd_pointcloud`
(standalone cloud, conflicts with SLAM over the camera),
`camera_subscriber` (demo).

Missing: all navigation. No odometry, no URDF, no Nav2, no 2D grid
tuning, no goal interface. Nothing on any branch referenced Nav2,
costmaps, or URDF.

---

## 3. Architecture now

### Frame tree — exactly one publisher per transform

```
map ──> odom ──> base_link ──> base_footprint
                     ├────────> oak ──> oak_rgb_camera_optical_frame
                     │                └> oak_imu_corrected
                     └────────> wheels, camera mast
```

| Transform | Published by |
| --- | --- |
| `map -> odom` | RTAB-Map |
| `odom -> base_link` | `robot_localization` EKF |
| `base_link -> oak -> …` | DepthAI driver (from `cam_pos_*` / `cam_pitch` launch args) |
| `base_link -> base_footprint`, wheels, mast | `robot_state_publisher` (URDF) |
| `oak -> oak_imu_corrected` | static TF in `oakd_slam.launch.py` |

Duplicating any of these breaks TF. This is why Nav2 runs through
`navigation_launch.py` and **not** `bringup_launch.py` — the latter adds
AMCL and `map_server`, which would fight RTAB-Map over `map -> odom` and
`/map`.

### Data flow

```
RTAB-Map          ──> /map (OccupancyGrid)  and  map -> odom
encoders          ──> /wheel/odom ─┬──> EKF ──> /odometry/filtered
IMU (Madgwick)    ─────────────────┘              + odom -> base_link
/oak/rgbd/points  ──> obstacles_detection ──> /obstacles ──> Nav2 costmaps

Nav2 ──> cmd_vel_nav ──> velocity_smoother ──> cmd_vel_smoothed
     ──> collision_monitor ──> /cmd_vel ──> omni_drive ──> wheels
```

`navigation_launch.py` wires `cmd_vel_nav` / `cmd_vel_smoothed` /
`cmd_vel` itself. Nav2 Jazzy publishes plain `geometry_msgs/Twist`
(`enable_stamped_cmd_vel` defaults false), which `omni_drive` already
subscribes to — no adapter needed.

---

## 4. Files

### New

| File | Job |
| --- | --- |
| `mlkdrg_control/omni_kinematics.py` | Pure functions: wheel matrix, forward/inverse kinematics, tick-wrap handling, SE(2) pose integration, velocity-scaled covariance. No ROS imports, fully unit-tested. |
| `mlkdrg_control/nav_goal.py` | Sends one `NavigateToPose` goal. Gates on real localization, logs distance remaining, cancels on Ctrl+C, exits nonzero on failure. |
| `config/ekf.yaml` | `robot_localization` EKF. Owns `odom -> base_link`. |
| `config/nav2.yaml` | Nav2, tuned for a holonomic base with a forward-only camera. |
| `config/nav_mapping.rviz` | RViz layout: 2D and 3D map, camera, robot model, Nav2 plan and costmaps, goal tool. |
| `config/waypoints.yaml` | Named goals in the `map` frame. |
| `urdf/mlkdrg.urdf.xacro` | `base_link`, `base_footprint`, wheels, mast. Camera frames deliberately excluded. |
| `launch/base.launch.py` | description + drive + EKF (+ optional teleop). |
| `launch/mapping.launch.py` | base + SLAM mapping + teleop. |
| `launch/navigation.launch.py` | base + SLAM localization + obstacles + Nav2 + RViz. |
| `test/test_omni_kinematics.py` | 19 tests. |
| `test/test_nav_goal.py` | 8 tests. |

### Modified

| File | Change |
| --- | --- |
| `mlkdrg_control/omni_drive.py` | Added encoder reading and odometry publishing. All prior behaviour preserved. |
| `launch/oakd_slam.launch.py` | Added `odom_source`, `base_height`, explicit absolute topic names; 3-DoF constraint and occupancy-grid tuning. Rewritten around `OpaqueFunction`. |
| `setup.py` | Installs `urdf/` and `*.rviz`; adds the `nav_goal` entry point. |
| `package.xml` | 11 new `exec_depend` entries. |
| `README.md` | New Section 11 (full navigation walkthrough); Section 9 updated. |

---

## 5. Design decisions and why

Written down because the *why* is not recoverable from the code.

**Odometry lives inside `omni_drive`, not a separate node.** Only one
process can own the Feetech serial bus. The control loop reads all three
encoders with a single `GroupSyncRead` (≈0.5 ms at 1 Mbaud), then writes
goal speeds — read before write, so the pose reflects motion the previous
command actually produced.

**Position deltas, not `Present_Speed`.** Tick deltas are exact and
quantisation-limited (1 tick ≈ 0.077 mm of travel); the speed register is
noisy and coarse. Wrap across 4095/0 is resolved by shortest signed
difference, valid to ~25 rev/s — far above anything the drive commands.

**SE(2) exponential map for pose integration, not Euler.** A Euler step
accumulates systematic error proportional to turn rate whenever the robot
translates while rotating. The closed-form exponential is exact for a
constant twist, which is the correct assumption between samples. A unit
test drives a full 400-step circle and returns to the origin within 1e-9.

**Drive and odometry share one matrix.** `wheel_matrix()` is used by both
directions, so they cannot silently disagree after an edit.

**The EKF uses selected *velocities*, not pose.** Keeps a single integrator
in the filter instead of two estimates fighting over accumulated drift.

**The EKF fuses IMU *yaw rate only*.** Madgwick runs without a
magnetometer, so its absolute yaw has an arbitrary origin and is useless
as a global heading reference — but its gyro is far better than the
wheels over short horizons and corrects wheel slip during turns. Linear
acceleration is deliberately **not** fused: the IMU sits a metre up a
mast, so rotation injects lever-arm accelerations that read as
translation.

**`Reg/Force3DoF` + `Optimizer/Slam2D`.** Without them the pose estimate
pitches, rolls and floats, which smears the projected 2D grid and makes
Nav2's static map unusable.

**Normal-based ground segmentation, not a height cut.** On a camera
pitched 30° down, a flat height threshold turns distant floor into
phantom obstacles.

**`Grid/RayTracing true`.** Without it the grid only ever *gains*
obstacles and never clears them, and Nav2 cannot plan.

**Grid heights derived from `base_height`.** `base_link` sits a wheel
radius above the floor, so every floor-relative threshold is shifted.
Hardcoding these is the usual cause of a grid that is either solid
obstacle or completely empty.

**MPPI with `motion_model: "Omni"`.** The base can strafe. RPP and the
graceful controller are differential-only. DWB would need explicit `vy`
sampling.

**`vy_max` is half `vx_max`, and `PreferForwardCritic` weight is raised
to 10.0.** The camera only looks forward; strafing is near-blind motion.

**The local costmap includes the static layer.** Unusual for a rolling
costmap, but necessary here: without it, mapped walls beside the robot
become free space the moment they leave the camera's view.

**`allow_unknown: false` everywhere.** The robot will refuse to plan
through space that was never surveyed. Correct for a near-blind platform.

**`base_footprint` is a *child* of `base_link`, not the root.** The EKF
publishes `odom -> base_link`; making `base_footprint` the URDF root
would give `base_link` two parents and break TF. The first draft had this
bug.

**Absolute topic names into `rtabmap.launch.py`.** It runs its nodes in
the `rtabmap` namespace, so relative names resolve to `/rtabmap/map` and
Nav2's static layer would never find them.

**No `twist_mux`.** It is broken on this machine (see blockers). Mapping
uses teleop, navigation uses Nav2, never simultaneously — so arbitration
is not on the critical path. Re-add it later if manual override during
autonomous driving is wanted.

**Camera frames are NOT in the URDF.** The DepthAI driver publishes
`base_link -> oak -> …` from its own launch arguments. Describing them
twice would create a conflicting tree.

---

## 6. Blockers

### Stale ROS packages — must fix before the EKF runs

`ros-jazzy-diagnostic-updater` was upgraded to `4.2.7` (2026-09-12)
without rebuilding packages that link against it. Its `Updater`
constructor gained a parameter, so dependents abort at startup:

```
undefined symbol: _ZN18diagnostic_updater7UpdaterC1E...
```

Confirmed broken: **`robot_localization`** (3.8.3, built 2026-04-12) and
**`twist_mux`** (4.5.0, built 2026-04-12). Fixed rebuilds are already in
apt. 387 ROS packages are upgradable overall.

```bash
sudo apt update
sudo apt upgrade
```

Then verify `ros2 run robot_localization ekf_node --ros-args
--params-file <install>/share/mlkdrg_control/config/ekf.yaml` stays
running instead of exiting 127.

### Pre-existing, unrelated to this work

- `colcon test` fails at collection on the **original tree too**:
  `test/test_so101_bridge.py` imports `depthai`, which lives only in the
  venv while `colcon test` uses the system Python. Verified by stashing.
- `ament_copyright` fails repo-wide (no file has a copyright header).
  New files follow the existing convention.
- Three `ament_flake8` import-order errors, all in pre-existing files
  (`so101_bridge.py`, `scripts/ros2_link_test.py`,
  `test/test_so101_bridge.py`).

---

## 7. Numbers that must be measured

Every one of these is a **guess inherited from LeKiwi**, not a
measurement of this chassis. They all change how far the robot thinks it
has travelled.

| Value | Current | Where |
| --- | --- | --- |
| `wheel_radius` | 0.05 m | launch arg → drive + URDF |
| `base_radius` | 0.125 m | launch arg → drive + URDF |
| `base_height` | 0.05 m | launch arg → URDF + RTAB-Map grid thresholds |
| `robot_radius` | 0.25 m | `config/nav2.yaml`, both costmaps |
| `wheel_signs` | `[1,1,1]` | bench test |
| `encoder_signs` | follows `wheel_signs` | bench test, independently |
| Nav2 velocity limits | 0.20 / 0.10 / 1.0 | must stay under the real ~0.22 m/s cap |

Calibration procedure is `README.md` Section 11, Steps 2–3. **Treat it as
mandatory.** Drive a marked 1.0 m and scale `wheel_radius` by the ratio;
spin one full turn and correct `base_radius` from the yaw error.

---

## 8. Proven vs unproven

### Verified on this workstation (no robot)

- Package builds clean.
- All four launch files compose (`ros2 launch … --show-args`).
- `ament_flake8` and `ament_pep257` clean on all new/modified files.
- **34 unit tests pass**, including a 400-step closed circle for the
  SE(2) integrator and a full encode→decode round trip through the
  register/tick chain.
- **Odometry chain run live** in dry-run mode (`enable_hardware:=false`,
  which dead-reckons commanded velocity):

  | Command | Result | Expected |
  | --- | --- | --- |
  | 0.10 m/s, 2.0 s | x = +0.2000 | 0.20 |
  | 0.5 rad/s, 2.0 s | yaw = +1.0100 | ~1.00 |
  | 0.10 m/s at yaw 1.01 | dx = +0.109, dy = +0.170 | 0.106 / 0.169 |

  Twist returns to zero after stop; covariance scales with speed.

### Not verified — needs hardware

Encoder reads from real servos · all kinematic constants · the EKF
(blocked) · RTAB-Map's tuned grid against a real room ·
`obstacles_detection` output · every Nav2 tuning value · collision
monitor behaviour · `nav_goal` end to end.

---

## 9. Blind spots — a real safety limit

The OAK-D sees roughly a 70° forward wedge. Mounted a metre up and
pitched ~30° down, it **cannot see the floor immediately in front of the
base**, and sees **nothing to the sides or behind**. The base is
holonomic, so it *can* strafe into things it has never observed.

Four mitigations are configured, none a substitute for supervision:
static layer retained in the local costmap; forward motion strongly
preferred; `nav2_collision_monitor` projecting the commanded twist
against `/obstacles`; planner refuses unknown space.

A person stepping in from the side, a low obstacle below the camera's
near edge, or anything behind will **not** be detected. Add bumpers or
short-range sensors before unsupervised operation.

---

## 10. Command reference

```bash
# every terminal
source /opt/ros/jazzy/setup.bash
source "$HOME/HCR_ws/install/setup.bash"

# build
cd "$HOME/HCR_ws"
colcon build --base-paths src --symlink-install --packages-select mlkdrg_control

# bench: wheels on blocks, check direction and encoder signs
ros2 launch mlkdrg_control base.launch.py \
  enable_hardware:=true 'wheel_ids:=[7,8,9]' teleop:=true

# build the navigation map (wheel odometry + teleop)
ros2 launch mlkdrg_control mapping.launch.py \
  enable_hardware:=true 'wheel_ids:=[7,8,9]'
ros2 service call /rtabmap/backup std_srvs/srv/Empty '{}'   # before Ctrl+C

# navigation, motors OFF — always do this first
ros2 launch mlkdrg_control navigation.launch.py

# navigation, motors ON
ros2 launch mlkdrg_control navigation.launch.py \
  enable_hardware:=true 'wheel_ids:=[7,8,9]'

# send a goal
ros2 run mlkdrg_control nav_goal --ros-args -p 'pose:=[1.0, 0.0, 0.0]'
ros2 run mlkdrg_control nav_goal --ros-args -p waypoint:=bench
```

Health checks:

```bash
ros2 topic hz /wheel/odom /odometry/filtered /obstacles
ros2 run tf2_ros tf2_echo map base_link
ros2 topic echo /rtabmap/info --field proximity_detection_id   # must be nonzero
ros2 lifecycle get /controller_server                          # must be active
ros2 topic echo /collision_monitor_state
```

`proximity_detection_id` going nonzero is the **only real proof** the
robot knows where it is. A `map -> base_link` transform is not: RTAB-Map
republishes the last correction saved in the database at startup, so the
robot can look confidently localized while standing somewhere else.
`nav_goal` enforces this gate before sending anything.

---

## 11. Next steps

1. `sudo apt upgrade`, confirm `ekf_node` starts. **Blocks everything.**
2. Connect the robot. Bench-test wheel direction and encoder signs.
3. Calibrate `wheel_radius` and `base_radius` against a tape measure.
4. Set `robot_radius` in `config/nav2.yaml` from the real chassis width.
5. Map the actual operating area; confirm `/map` looks like the room.
6. Navigation with motors off; confirm plans and `/cmd_vel`.
7. Navigation with motors on, hand on the power switch.
8. Record waypoints into `config/waypoints.yaml`.

Tuning likely to need attention after first contact: `inflation_radius`
(0.45) and `cost_scaling_factor` for a 0.25 m robot in real corridors;
MPPI `vx_max` / `PreferForwardCritic` weight; the `PolygonStop` dimensions
in the collision monitor; `Grid/RangeMax` (4.0 m) against real OAK-D
depth quality.

---

## 12. Open questions

- `~/.ros/oak_live_nav.db` (448 MB) and `~/.ros/rtabmap.db` (204 MB),
  both dated 2026-10-28, exist locally but are in **no branch** and match
  no path this repo uses (default is `~/.ros/mlkdrg_oakd_map.db`, which
  does not exist). **Were these earlier navigation attempts?** If there
  is prior work or a prior survey worth reusing, it changes Step 5.
- Should this land on a `ros2_navigation` branch rather than
  `ros2_inference`?
- Is an SO-101 arm mounted on the base during navigation? It affects
  `robot_radius` and the collision polygons.
- Does the camera mast height actually measure 1.0 m, and is the pitch
  still 30.5°? Both are currently inherited defaults.
