# Arm station

The Jetson runs the two SO-101 follower arms, wrist cameras and learned policies.
The laptop runs navigation, voice, gaze, task coordination and the console.
See the [root setup guide](../../README.md#setup-and-run).

## Configuration and required artifacts

[arm_local.yaml](../config/arm_local.yaml) is the active hardware/policy
configuration. Check serial ports, camera USB paths, robot ID, calibration,
durations, `models`, `policies` and `target_models` against the actual robot.
The default mappings use SmolVLA TensorRT; ACT remains selectable.

| Resource | Location |
|---|---|
| LeRobot | Team fork `https://github.com/Shad0wSAMA/lerobot`, editable install in `~/lerobot`, Python `~/venvs/lerobot/bin/python` |
| Follower/leader calibration | [extra_dependnecies/calibration/](../extra_dependnecies/calibration/) |
| Stow pose | `~/.ros/arm_station_stow.yaml` on the Jetson |
| ACT checkpoints | `code/checkpoints/{table,light,bin,box}/pretrained_model/` |
| SmolVLA deployment | `~/HCR_ws/deployment/smolvla/` with task assets, shared/task engines and manifests/checksums |
| Task language | [arm_instructions.yaml](../config/arm_instructions.yaml); use the training dataset's wording |

The fork supplies the threshold gripper used for data collection. An unrelated
upstream LeRobot install may not reproduce the trained gripper behaviour.
The export tooling records tested fork commit
`8d1745b827e17ffd8cdd258b0f7ff62a41ed86f4`.

## Start and calibrate

Connect the Ethernet cable before launching, ping `192.168.50.1` from the Jetson,
and verify clock synchronization with `chronyc tracking`. Both computers use ROS
domain 10 through `set_ros_domain_10.bash`. Run `~/HCR_ws/start_arm.sh` on the
Jetson and the main launch on the laptop; inspect the console Arm and Jetson views.

Teach a stow pose once for a new assembly, with the arms supported in their
resting position. On the Jetson in a separate sourced ROS terminal:

```bash
source /opt/ros/jazzy/setup.bash
source ~/HCR_ws/set_ros_domain_10.bash
source ~/HCR_ws/install/setup.bash
ros2 run arm_station teach_stow --release
```

Confirm both wrist cameras, head stream, calibration and stow status before
running a physical policy. The saved head/left/right camera mapping is
`camera1`/`camera2`/`camera3`, with three 640x480 inputs and 12 arm joints.
Compare live crops with training images if the navigation camera setup changes.

## TensorRT deployment and validation

Export and engine instructions are in [tools/smolvla_tensorrt](../tools/smolvla_tensorrt/README.md).
The current `mixed` profile uses FP16 vision/expert engines and FP32 prefill/state
engines. The build script accepts `fp32` or `fp16`, not `mixed`; the runtime
selects the needed files from those engine directories. Its default is an earlier
FP32 build baseline. Restore/build all components required by the selected profile
and validate them on the target GPU; do not treat a fresh export as tested hardware.

The runtime shares one VLM across four task contexts and keeps task projections
and experts resident. SmolVLA uses guided RTC, 40-action chunks and a 20-frame
execution/queue horizon. ACT retains its existing execution path. Switching to
the torch backend requires a full checkpoint, not an assets-only export directory.

Generate integration fixtures on the laptop, from `~/HCR_ws`:

```bash
PYTHONPATH=src/HCR2026_MilkDragon/code/arm_station \
deployment/smolvla/.venv/bin/python -m commands.verify_smolvla_trt \
  --root deployment/smolvla --fixtures deployment/smolvla/armstation_fixtures --generate
```

Copy fixtures to the Jetson, then run:

```bash
cd ~/HCR_ws/install/arm_station/share/arm_station
~/venvs/lerobot/bin/python -m commands.verify_smolvla_trt \
  --root ~/HCR_ws/deployment/smolvla \
  --fixtures ~/HCR_ws/deployment/smolvla/armstation_fixtures --async-check
```

This checks numerical actions, preprocessing, reset/resume, resident contexts and
asynchronous queues without opening arms. Save `integration_results.json` with
the actual configuration under the manipulation experiment results. Supervised
physical trials are still needed for task-success claims.

## Readiness and stops

The station requires a stopped base, fresh `/robot/state`, no active safety stop,
devices/cameras, policy and known stow pose. Loss of the main heartbeat or head
stream stops policy execution. A hard stop holds the arms; a normal stop/run end
uses the configured return/stow path. Do not assume arms can be released without
support. Recording/DAgger sessions temporarily own the arms and exclude tasks.
See [data collection](../README.md#data-collection) for the leader/recording flow.
