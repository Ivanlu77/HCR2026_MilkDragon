# SmolVLA TensorRT in arm_station

The Jetson configuration `config/arm_local.yaml` selects SmolVLA TensorRT by
default. Original ACT models `table`, `light`, `bin`, and `box` remain selectable.
The SmolVLA entries are `smolvla_table`, `smolvla_light`, `smolvla_bin`, and
`smolvla_box`. Task operations and box/table targets use those SmolVLA entries.

```yaml
smolvla_backend: tensorrt
smolvla_trt_root: ~/HCR_ws/deployment/smolvla
preload_models: true
```

Each SmolVLA model path points to the export's `onnx/<task>/assets` directory,
which contains its configuration, tokenizer and normalization statistics. It
does not need a duplicate `model.safetensors`. A model is ready only when its
shared and task-specific FP32 engines exist. An unrelated checkpoint path is
rejected instead of silently using another task's exported weights.

Start on the Jetson with the existing entry point:

```bash
~/HCR_ws/start_arm.sh
```

`commands.policy_worker` installs the TensorRT loader before LeRobot loads the
first policy. It never constructs a PyTorch SmolVLA backbone. All four policy
contexts retain their own tokenizer, statistics and action queue; they share
one serialized TensorRT runtime. All four state projections and experts are
loaded before the worker becomes ready and remain resident alongside the one
shared VLM. Task switching selects existing engine/context instances; it does
not deserialize, allocate or free engines. Unloading the worker releases all
ten engines. Startup fails and releases completed allocations if any expert
cannot be loaded; it does not silently fall back to loading experts on demand.

The saved camera mapping is preserved: head → camera1, left wrist → camera2,
right wrist → camera3. Image resizing/padding and state padding use LeRobot's
original SmolVLA helpers. State clipping and normalization run on CPU; TensorRT
runs the vision encoder, prefill and ten expert steps on CUDA. The policy slices
the 32-dimensional output back to 12 dimensions, then the original saved
postprocessor converts normalized actions to joint units.

The asynchronous `RTCInferenceEngine` runs guided RTC
(`rtc.enabled=true`, `rtc.mode=guided`) with a 40-action chunk. Each task's
expert engine (`expert_rtc_step.engine`) has the exact vector-Jacobian product
of the velocity network compiled in, so the new chunk is steered towards the
actions still queued from the previous one instead of being spliced on. The
worker passes the remaining actions and the measured inference delay to each
asynchronous prediction. Execution horizon and queue threshold are both 20
(`smolvla_rtc_horizon`, `smolvla_rtc_queue_threshold` in the config).
torch.compile stays disabled. The original pause/reset, dispatch gates,
finite-action checks and return-to-start controller still own motion. ACT
retains its existing CUDA policy and 20-step blending behavior.

Worker events report `inference_backend=tensorrt`; `prediction` and
`action_debug` events show each guided chunk and the actions dispatched.
TensorRT allocations do not appear in `torch.cuda.memory_allocated()`, so its
`gpu_mb` is device-wide used memory and `gpu_device_free_mb` is also reported.
Stats also include `trt_resident_experts` and `trt_active_expert`.

All-resident verification with the RTC experts on the Orin Nano
(2026-12-02, verify process alone) measured about 1.14 GiB of free device
memory (each RTC expert engine is about 758 MiB) and 0.10–0.11 ms to select
another resident expert. Initial activation took 10.9 seconds. A guided chunk
took 490–500 ms warm (1.25 s for the first, cold call), i.e. about 15 frames at
30 Hz; the asynchronous check saw a maximum delay of 15–16 frames against the
20-frame threshold and no missing control ticks. These are offline
measurements; available unified memory also depends on the navigation,
vision and voice processes running alongside, which this test does not
start.

## Offline verification

This test does not instantiate an arm, open a serial port, or send actuator
commands. Fixtures include three distinct 640×480 RGB images, real checkpoint
normalization statistics, out-of-range synthetic state values to exercise
clipping, the task instruction and fixed initial noise. Independent ONNX
Runtime references are generated on the laptop, then compared against the
installed TensorRT adapter, including action unnormalization.

On the laptop, from the workspace:

```bash
PYTHONPATH=src/HCR2026_MilkDragon/arm_station \
deployment/smolvla/.venv/bin/python -m commands.verify_smolvla_trt \
  --root deployment/smolvla --fixtures deployment/smolvla/armstation_fixtures --generate
```

On the Jetson, after copying the fixture directory:

```bash
cd ~/HCR_ws/install/arm_station/share/arm_station
~/venvs/lerobot/bin/python -m commands.verify_smolvla_trt \
  --root ~/HCR_ws/deployment/smolvla \
  --fixtures ~/HCR_ws/deployment/smolvla/armstation_fixtures --async-check
```

For every task, the test checks normalized/canonical actions, tokenization,
state clipping, two background inference resume/reset cycles, and 60 simulated
control ticks at 30 Hz across queue refills. Results are
written to `armstation_fixtures/integration_results.json`. It validates the
software path; physical task success requires a supervised robot run.
The test also checks that all four expert/context identities remain unchanged
across task switches, and records activation time and device memory.

The previous Jetson configuration was backed up at
`~/HCR_ws/deployment/smolvla/armstation_backup/arm_local.before_tensorrt.yaml`.
To select ACT again, point operations and targets at the original ACT model
names. Setting only `smolvla_backend: torch` is insufficient for the export's
assets-only paths: the PyTorch backend needs a complete checkpoint.

The reproducible ONNX export and target-engine build scripts are in
[tools/smolvla_tensorrt](../tools/smolvla_tensorrt/README.md).

## DAgger with SmolVLA

The data page's DAgger runs a SmolVLA model the same way: the data worker
calls `policy_worker.setup_smolvla_tensorrt`, which the policy worker uses
too (CPU processors, TensorRT engines, guided RTC with the configured
horizon and queue threshold, the checkpoint's camera renaming). arm_station
passes the same `ARM_STATION_SMOLVLA_*` environment to it. See
[recording training data](DATA_COLLECTION.md).
