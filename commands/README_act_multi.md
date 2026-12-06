# ACT Multi inference bundle

This bundle contains ACT Multi inference, its separately trained object box/presence
head, pause alignment, the visual pan guard, task-completion/end-state stopping,
and action/state tracing. All project runtime commands live in `commands/`.
LeRobot additions retain their `src/lerobot/...` layout inside
`extra_dependnecies/lerobot/`. No training or dataset-processing entry points are included.

## Install the LeRobot overlay

Use Python 3.12 and the LeRobot checkout at commit
`d3793b7e36522321c1c455f0dc4826db3793dceb` (version 0.6.2), matching this rig's runtime.
This bundle supplements that framework; it is not a complete LeRobot distribution.
The older robot-control environments described elsewhere in this repository do
not necessarily provide its chunk-policy and synchronous-rollout APIs.

From this project's root, activate the environment used by your LeRobot checkout:

```bash
python -m pip install -e './lerobot[core_scripts,feetech,pyzmq-dep,transformers-dep]'
python -m pip install -r commands/requirements_act_multi.txt
python commands/install_act_multi_dependencies.py ./lerobot
python commands/install_act_multi_dependencies.py ./lerobot --apply
python commands/check_act_multi_inference.py
```

The installer previews changes unless `--apply` is given. It copies the ACT Multi
sources and the bundled project robot overlay into matching paths, backing up
replaced files under `.act_multi_overlay_backups/`. It validates the framework
against the bundled baseline hashes. `--skip-base-check` is available for a checkout
whose compatibility you have independently established. It does not install
packages, download weights, edit other policies, or connect to hardware.

Shared DINOv2/attention support was extracted into
`src/lerobot/policies/act_multi/vision_backbone.py`; neither ACT Extra's policy nor
its launcher is needed. The rollout explicitly imports ACT Multi before LeRobot
parses the checkpoint, registering it with the existing policy factory without
replacing the framework's global policy registry or factory.

## Action checkpoint and object model

Supply a complete exported ACT Multi `pretrained_model` directory: `config.json`,
`model.safetensors`, and the saved pre/postprocessor JSON and statistics files.
The large ACT action checkpoint is external to this bundle. Supply its path as
the first argument or set `POLICY_PATH`. The portable fallback location is
`commands/checkpoints/act_multi/pretrained_model`.

The existing 4.4 MB detector is included at
`commands/weights/act_multi_object_head.pt`. It predicts presence and normalized
centre/width/height (`xywh`) for vial, switch, and black waste from right-wrist
DINOv2 spatial features. It is selected automatically only when a visual control
option is enabled and `OBJECT_HEAD_PATH` is unset. Set `OBJECT_HEAD_PATH` to use
another separately exported head. The deployed ACT backbone weights and image
size must match the head's saved fingerprint; incompatible weights are rejected.

The checkpoint already contains DINOv2 weights, so inference does not download a
separate backbone. The loader translates supported Transformers attention-key
spellings and strictly loads every expert and shared parameter.

```bash
python commands/check_act_multi_inference.py --checkpoint /path/to/pretrained_model
# Optional CPU load/fingerprint check; no hardware is opened:
python commands/check_act_multi_inference.py --checkpoint /path/to/pretrained_model \
  --object-head commands/weights/act_multi_object_head.pt --load-model
```

## Task selection and normal inference

Task indices are the checkpoint's **zero-based dataset labels**, not expert slots.
Exact saved task names also work. The saved mapping is authoritative; indices
may be noncontiguous. If omitted, selection uses the saved default, then index 2
when present, then the first saved index. Only the selected expert runs.

```bash
bash commands/infer_dual_act_multi.sh /path/to/pretrained_model --list-tasks
bash commands/infer_dual_act_multi.sh /path/to/pretrained_model 2 --dry-run
bash commands/infer_dual_act_multi.sh /path/to/pretrained_model 2
```

`--list-tasks` and `--dry-run` do not open serial devices, cameras or the OAK stream.
`PYTHON_BIN` selects another interpreter. `N_ACTION_STEPS` overrides the checkpoint's
saved action-step setting. Other controls include `DEVICE`, `FPS`, `DURATION`,
`DISPLAY_DATA`, `LEFT_ARM_PORT`, `RIGHT_ARM_PORT`, `LEFT_WRIST_CAMERA`,
`RIGHT_WRIST_CAMERA`, `FOLLOWER_ID` and `OAK_PORT`; run `--help` for the full list.
Hardware defaults mirror the current source rig and remain environment-overridable.

Calibration files for the source rig's `follower_arm2_left/right` IDs are included
under `commands/calibration/robots/so_follower/`. On that same calibrated rig, set:

```bash
export HF_LEROBOT_CALIBRATION="$PWD/commands/calibration"
```

For another rig, use its calibration root and matching `FOLLOWER_ID`.
The launcher starts the bundled OAK RGB publisher and closes it on exit. The
shared rollout retains normalized-state clamping, non-finite-command rejection,
and the source project's hold/shutdown/disconnect behavior.

## Optional visual control

These modes are mutually exclusive and use the right shoulder-pan joint only:

```bash
bash commands/infer_dual_act_multi.sh /path/to/pretrained_model 2 --align-on-stop --dry-run
bash commands/infer_dual_act_multi.sh /path/to/pretrained_model 2 --visual-pan-guard --dry-run
```

Remove `--dry-run` to run. `--align-on-stop` waits for stable measured motion and ACT
targets, then freezes other targets while the backbone/object head centres the
object at `ALIGN_HZ=5`, within `ALIGN_TOLERANCE_PX=5` at width 224. Once centred, it
clears queued actions and resumes ACT with fresh inference. Detection loss or an
alignment fault follows the source controller's configured hold/shutdown behavior.

`--visual-pan-guard` instead adds a bounded pan adjustment to each current ACT
action while the other ACT outputs continue. Missing detections release this
addition; the correction does not accumulate over successive ACT outputs.

The launcher's current setup defaults are `ALIGN_IMAGE_SIGN=-1`,
`ALIGN_PAN_KP=0.375`, `ALIGN_MAX_STEP=0.3`, `ALIGN_MAX_SPEED=5` and
`ALIGN_MAX_OFFSET=5`. The sign describes how **object image x** responds to
increasing pan: +1 means rightward image movement, -1 leftward. It is not the
physical arm-turn direction. These are copied setup parameters, not a calibration
for another robot. All `ALIGN_*` environment overrides remain supported.

## Optional completion stop

```bash
bash commands/infer_dual_act_multi.sh /path/to/pretrained_model 2 --stop-on-complete-end --dry-run
```

This requires a checkpoint with a trained completion head. Completion is latched
after `COMPLETE_COUNT=3` positives at `COMPLETE_THRESHOLD=0.8`, polled at
`COMPLETE_HZ=5`. ACT continues until all measured joints remain within the chosen
task's dataset end-state ranges for `COMPLETE_END_HOLD_SECONDS=0.5`.
`COMPLETE_END_JOINT_MARGIN=3` and `COMPLETE_END_GRIPPER_MARGIN=5` expand those ranges.
No object head is needed for this mode. The legacy `--stop-on-complete-return`
alias remains accepted. The initial pose does not define the endpoint.

The included `commands/end_state_ranges/annotated_combined_1202_224.json` covers
the original 497-episode dataset and its saved task mapping. Use ranges matching
your checkpoint; name/index/joint mismatches fail startup. Regenerate from a
matching annotated dataset with:

```bash
python commands/summarize_act_multi_end_states.py /path/to/dataset \
  --output commands/end_state_ranges/my_dataset.json
COMPLETE_END_RANGES_PATH="$PWD/commands/end_state_ranges/my_dataset.json" \
  bash commands/infer_dual_act_multi.sh /path/to/pretrained_model 2 --stop-on-complete-end
```

## Verification and provenance

Run hardware-free controller, checkpoint, task-routing and launcher tests:

```bash
python -m unittest discover -s commands/tests -p 'test_act_multi_*.py' -v
```

`commands/act_multi_bundle_manifest.json` records source paths, transformations,
file hashes and tested runtime versions. `ACTION_TRACE_PATH` changes the action
trace destination; the accompanying state trace shares its session ID.
`TRACE_POLICY_INPUT=1` adds console input tracing. No original traces, videos,
training-state checkpoints or unrelated policy launchers were added to this bundle.
