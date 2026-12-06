# Inference bundle changes

## 2026-12-06 — ACT Multi inference export

- Added ACT Multi rollout/task selection, extracted DINO/checkpoint compatibility,
  object detection, pause alignment, visual pan guard, completion/end-state stop,
  end-range summary utility/data, and action/state tracing support under `commands/`.
- Added ACT Multi source files and an extracted DINOv2/attention module under
  `extra_dependnecies/lerobot/src/lerobot/policies/act_multi/`, preserving the
  LeRobot source layout. Refreshed the required follower configuration overlay.
- Included the existing separately trained object head and source-rig calibration
  files in `commands/weights/` and `commands/calibration/`. Action-policy checkpoint
  weights remain external. No training/data-processing or other policy entry points added.
- Made the exported launcher portable: local checkpoint path, saved task/action-step
  defaults, optional bundled detector selection, and a consistent, overridable 0.8
  completion threshold. No original source checkout files were changed.
- Added a manifest-checked overlay installer, dependency/checkpoint checker,
  inference requirements and deployment instructions.
- Validation: installed the overlay into an isolated clean archive of the pinned
  LeRobot commit; all 37 hardware-free tests passed. Strictly loaded the real
  four-expert ACT Multi checkpoint from step 47,500 and the included object head
  on CPU, including successful backbone-fingerprint validation. Shell syntax and
  Python error checks passed. No robot or camera connections were opened; live
  hardware behavior was not tested during this export.
