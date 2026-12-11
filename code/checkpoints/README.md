# Arm policy artifacts (not bundled)

This snapshot contains no trained arm checkpoints. Restore complete exports,
including configuration, saved processors and normalization statistics.

Optional ACT paths in `config/arm_local.yaml`:

```text
checkpoints/table/pretrained_model/
checkpoints/light/pretrained_model/
checkpoints/bin/pretrained_model/
checkpoints/box/pretrained_model/
```

The default task mappings select SmolVLA TensorRT. Task assets live at
`~/HCR_ws/deployment/smolvla/onnx/{table,light,bin,box}/assets`; shared and
task-specific engines must also be restored or built on the target Jetson.
See [runtime deployment](../arm_station/README.md#tensorrt-deployment-and-validation) and
[export/build tools](../tools/smolvla_tensorrt/README.md).

For handover, supply durable download locations, versions, checksums and access
instructions for all required artifacts. Local machine paths alone do not make
artifacts available to future users. Large binaries are ignored; this inventory
remains tracked.
