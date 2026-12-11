# MilkDragon - HCR2026

MilkDragon is a home-assistance robot with an omni-directional base, two SO-101
arms, voice interaction, gaze estimation and object detection. It fetches objects
from a table or box, switches off a light, and disposes of rubbish.

Final repository: [HCR2026_MilkDragon](https://github.com/Ivanlu77/HCR2026_MilkDragon), branch `main`.

## Repository contents

| Directory | Contents |
|---|---|
| [code/](code/README.md) | All implementation, configuration, firmware, training and analysis scripts |
| [hardware/](hardware/README.md) | 3D models, print plates, IMU wiring and assembly notes |
| [software/](software/README.md) | Signed Android Naiwa APK, version information, checksum and connection guide |
| [experiments/](experiments/README.md) | Navigation, voice, gaze and manipulation evidence; remaining result-upload folders |

This README summarizes setup, operation and handover. Component READMEs
provide the necessary technical details.

## Setup and run

### Computers and prerequisites

| Machine | Runtime | Responsibility |
|---|---|---|
| Main laptop | Ubuntu 24.04, ROS 2 Jazzy, Python 3.12 | Base, navigation, voice, gaze, detection, task manager and browser console |
| Arm Jetson | JetPack 7 / Ubuntu 24.04, ROS 2 Jazzy, CUDA 13 | Dual arms, wrist cameras and ACT/SmolVLA policies |

Install ROS 2 Jazzy first, then clone on both computers. Keep the destination
name shown below because deployment configurations use it:

```bash
mkdir -p ~/HCR_ws/src
git clone -b main https://github.com/Ivanlu77/HCR2026_MilkDragon.git   ~/HCR_ws/src/HCR2026_MilkDragon
```

On the laptop, run `~/HCR_ws/src/HCR2026_MilkDragon/code/setup.sh main --all`.
On the Jetson, run `~/HCR_ws/src/HCR2026_MilkDragon/code/setup.sh arm --all`.
The setup script installs dependencies, creates Python environments, configures
the Ethernet/udev/clock settings, builds the ROS packages and creates workspace
shortcuts. Individual steps are `--deps`, `--python`, `--link` and `--build`;
without flags it links/checks the workspace and reports missing resources.
Log out and in after group changes, then reconnect USB devices.

The computers use Ethernet addresses `192.168.50.1` (laptop) and `192.168.50.2`
(Jetson), ROS domain `10` and chrony clock synchronization. Connect the cable
before starting ROS. If Ethernet detection fails, run
`code/scripts/setup_link.sh main --ifname <interface>` on the laptop, or use
`arm` on the Jetson. The interface name is listed by `ip link`.

### Restore resources before physical operation

- Maps: `~/HCR_ws/map_sets/<name>/map.db` and `waypoints.yaml` (`1` by default).
- Arm configuration: [arm_local.yaml](code/config/arm_local.yaml), including
  actual serial/camera paths, policy selection and durations. Leader/follower
  calibration is included under `code/extra_dependnecies/calibration/`.
- Default arm policies: mixed-precision SmolVLA TensorRT assets and engines under
  `~/HCR_ws/deployment/smolvla`. ACT checkpoints remain an alternative under
  `code/checkpoints/{table,light,bin,box}/pretrained_model/`.
- Follow [arm setup and validation](code/arm_station/README.md). Use the team's
  [LeRobot fork](https://github.com/Shad0wSAMA/lerobot), not an unrelated install.
- Restore/teach the stow pose and object alignment references for the actual
  robot. Recheck mounting calibration after changing sensors or arms.
- Optional command-understanding key: `GEMINI_API_KEY` in `~/HCR_ws/.env`.
  Without it, the parser falls back to keyword rules. Never commit credentials.

Trained arm artifacts and maps are not bundled. Setup alone cannot make a fresh
clone ready for physical tasks.

### Start and use

```bash
# Arm Jetson
~/HCR_ws/start_arm.sh

# Main laptop: first rehearse without moving the robot
~/HCR_ws/start.sh sim
# Full hardware operation, after setup/calibration/resource checks
~/HCR_ws/start.sh
```

Open the console at `http://127.0.0.1:8090`. Press **Start**, say the wake word,
wait for the beep and speak the command. The task manager navigates, aligns,
runs the arm and returns home. For a handover, say **done** or confirm in the
console. Use its Tasks view for breakpoints, Map for waypoints, Arm/Jetson for
hardware status and Data for recording/DAgger. Stop a launch with Ctrl+C.
`start.sh nomap --hw --voice` runs voice/base interaction without a map;
`start.sh --lan` exposes the console on the LAN.

For a new map use `~/HCR_ws/start_mapping.sh <map-set>`; existing maps must match
their waypoints. In another ROS terminal:

```bash
source /opt/ros/jazzy/setup.bash
source ~/HCR_ws/set_ros_domain_10.bash
source ~/HCR_ws/install/setup.bash
```

| Symptom | First check |
|---|---|
| Jetson absent from console | Both launches running; cable, ping and ROS domain; restart ROS if cable was connected late |
| Ping works but ROS does not | Source the shared domain script, check firewall and clock synchronization |
| Policy missing or not ready | Paths/precision in `arm_local.yaml`, required engines and stow pose |
| Arm camera missing | USB paths in configuration; original wrist-camera ports were left 2.1 and right 2.3 |
| Gripper does not open correctly | Use the team's threshold-gripper LeRobot fork and matching calibration |

The signed [Android character app](software/android/README.md) connects to the
laptop on port `8766`. Its status polling is supported, but automatic discovery
and control buttons require server endpoints absent from this snapshot. Device
installation and a complete app/robot run have not been verified here.

## Software architecture

The main pipeline is voice/gaze → task manager → navigation and arm actions.
Nav2 and RTAB-Map handle navigation/localization; the EKF fuses odometry and IMU.
`twist_mux` arbitrates drive commands. The arm Jetson receives the head camera,
robot heartbeat and arm goals over Ethernet. Stop state and robot heartbeat gate
arm execution.

See [code/README.md](code/README.md) for module locations, ROS interfaces,
navigation/calibration and data collection; [arm_station](code/arm_station/README.md)
for policies; [hardware](hardware/README.md) for parts and wiring.

## Experiments

[Navigation results](experiments/navigation/README.md) include obstacle avoidance
and odometry/localization methods, CSV data, statistics and supplementary figures
(about 7 MiB). The recorded N1 outcomes were 16/20 goals reached, four safe aborts
and no collisions in those 20 trials; this is a limited experiment, not a general
safety guarantee. N3 compares five odometry/localization estimates using nine
accepted square-path laps. The raw MCAP is missing, but extracted poses remain.

[Voice results](experiments/voice/README.md) include wake-word detection, speaker localisation, command interpretation and ethics notes. [Gaze](experiments/gaze/README.md) and [manipulation](experiments/manipulation/README.md) provide further methods and summary results. Identification, whole-system and user-study folders still await their owners' uploads. Follow [the experiment upload guide](experiments/README.md); placeholder folders do not imply completed evaluations. Executable analysis code belongs under `code/experiments/`.

## Contributors and handover

The following roles are inferred from old repository history, except navigation
which is explicitly attributed in its experiment notes. Confirm full names,
account aliases and final responsibilities before submission.

| Account | Recorded contribution area |
|---|---|
| `soapmansantos` | Navigation, odometry, mapping and N1/N3 evaluation |
| `Shad0wSAMA` | Arm deployment, SmolVLA/TensorRT, DAgger, integration, console and detector updates |
| `MichaelWu678` | Gaze integration, region selection and voice/gaze task selection |
| `milk-drag` | Voice/wake integration, thresholds, Jetson runtime and idle resource handling |
| `Sachinator12` | Object-identification models and functionality |
| `SImoNJess` | Speech-to-task pipeline, LLM task parser and command-recognition evaluation |
| `BalanceRobotDev` | Appears in history; owned components still need confirmation |

Still needed: results for the other modules and human-user study; full hardware
schematics/BOM/datasheets; editable CAD/head generator sources and verified print
settings/assembly; versioned arm models/engines and maps; reproducible environment
versions; Android source, matching bridge features and installation verification;
final member attribution and Ubuntu/Jetson end-to-end validation. The head print
set's original notes state it has not been test-sliced or printed.

The course also requires a separate research paper (at most 10 double-column,
single-spaced pages including references and figures); a demonstration video is
optional. Keep the experiment data/figures because they are required evidence.

Source snapshot: `Ivanlu77/HCR2026_MilkDragon`, `feature/arm-jetson-split`, commit
`6b96d6c17d054d7af161d0dd56b3ce7418a602ba`. Unit-test suites are omitted; runtime
diagnostics and analysis tools are retained. Existing third-party license notices
remain. The old checkout, instructions and local document backup are ignored.
Static parsing and 11 parser/FSM scenarios passed during migration; this is not a
ROS build, Android installation or physical robot validation.
