# Shared-VLM SmolVLA export and TensorRT deployment

Final snapshot note: the runtime configuration selects `mixed` precision.
The FP32 build/validation sequence below is the earlier baseline. Match the
exported assets and engines to `config/arm_local.yaml`; see
[runtime documentation](../../arm_station/README.md#tensorrt-deployment-and-validation) for verification and
the precision profiles. Generated artifacts and validation reports are not bundled.

These are the scripts used to export and validate the four SmolVLA tasks.
They expect the repository under `~/HCR_ws/src/HCR2026_MilkDragon`, matching
the robot's existing workspace layout. Default artifacts live outside git in
`~/HCR_ws/deployment/smolvla`; checkpoints are under
`~/HCR_ws/models/eight_models_pretrained/smolvla/{bin,box,light,table}/pretrained_model`.

Use the team's LeRobot fork, tested at commit
`8d1745b827e17ffd8cdd258b0f7ff62a41ed86f4`, with its SmolVLA dependencies.
The laptop export environment additionally needs `requirements-export.txt`.
Keep the Jetson's existing CUDA PyTorch and JetPack TensorRT installation;
`requirements-jetson.txt` lists the extra Python packages used there.

From the repository's `code/` directory on the laptop, using that export environment:

```bash
python tools/smolvla_tensorrt/prepare_export.py
HF_HUB_OFFLINE=1 python tools/smolvla_tensorrt/export_onnx.py
```

Preparation downloads only the pinned backbone configuration and processor
files. Export loads the actual task checkpoints, audits frozen VLM hashes,
and refuses sharing when their weights or interfaces differ. It exports ten
static batch=1 ONNX models: one vision encoder, one VLM prefill, and four
state projections plus four expert steps. Per-module and full ten-step chunk
comparisons run against ONNX Runtime. The output includes task processors,
tokenizers, deterministic samples, `validation.json`, `manifest.json`, and
`checksums.json` in the deployment root. No checkpoint model weights are copied
into the task assets.

Copy `deployment/smolvla/onnx/` and `checksums.json` to the same workspace
location on the Jetson, then from the Jetson repository's `code/` directory:

```bash
~/venvs/lerobot/bin/python tools/smolvla_tensorrt/verify_transfer.py
~/venvs/lerobot/bin/python tools/smolvla_tensorrt/build_engines.py --precision fp32
~/venvs/lerobot/bin/python tools/smolvla_tensorrt/trt_infer.py --precision fp32
```

Engine builds run sequentially on the target GPU with TF32 disabled and a
512 MiB workspace limit. The inference CLI reuses arm_station's canonical
runtime: one shared VLM, all four experts resident. Build and verification
tools accept `--root` when the deployment directory differs. Export accepts
`--models` and `--output`; its backbone configuration path is read from the
default deployment root's `base_config_path.txt`.

FP32 is the validated deployment precision. Plain FP16 failed the numerical
checks; `--precision fp16` and `diagnose_precision.py` are experimental tools,
not the default deployment. Do not commit generated weights, ONNX, engines,
datasets, caches or downloaded tokenizer artifacts.

For raw RGB/state preprocessing, asynchronous queue tests and the normal
`start_arm.sh` entry point, see
[arm_station integration](../../arm_station/README.md#tensorrt-deployment-and-validation).
