# Extra dependencies for dual ACT inference

ACT Multi inference additionally includes `lerobot/src/lerobot/policies/act_multi/`
with its configuration, complete checkpoint architecture, processor, object head
and extracted DINOv2/attention support. The baseline ACT/chunk/inference framework
comes from the compatible LeRobot checkout described in
[`../commands/README_act_multi.md`](../commands/README_act_multi.md).
Use `commands/install_act_multi_dependencies.py` to preview/apply the source overlay.
ACT Multi's commands, detector weights, calibration snapshots, endpoint ranges,
requirements and verification tools are under `commands/`.

This directory contains the project-specific LeRobot source files and calibration data required by `commands/infer_dual_act.sh` that are not otherwise included in this upload tree.

## Contents

- `lerobot/src/lerobot/robots/so_follower/`: the customized SO follower implementation, configuration, and gripper load trigger.
- `lerobot/src/lerobot/robots/bi_so_follower/`: the bimanual SO follower implementation and configuration used to construct left/right arms.
- `lerobot/src/lerobot/robots/robot.py`: the calibration file lookup/save behavior used by the follower.
- `calibration/robots/so_follower/follower_arm1_left.json` and `follower_arm1_right.json`: calibration data for the IDs passed by the inference launcher (`follower_arm1_left` and `follower_arm1_right`).

The launcher also needs LeRobot and its Python dependencies installed. To apply these project-specific LeRobot files, copy the contents of `lerobot/src/lerobot/` into the matching `src/lerobot/` paths of the LeRobot checkout used at runtime. Place the calibration JSON files under the runtime calibration root at `robots/so_follower/` (by default `~/.cache/huggingface/lerobot/calibration/robots/so_follower/`), or set `HF_LEROBOT_CALIBRATION` to a calibration root containing that structure.
