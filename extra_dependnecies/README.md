# LeRobot source and calibration references

This directory keeps the project-specific LeRobot source files and arm calibration data used when preparing a LeRobot installation for `arm_station`. The active robot flow runs the policy through `arm_station/commands/`; these files are reference copies for setting up that environment.

## Contents

- `lerobot/src/lerobot/robots/so_follower/`: the customized SO follower implementation, configuration, and gripper load trigger.
- `lerobot/src/lerobot/robots/bi_so_follower/`: the bimanual SO follower implementation and configuration used to construct left/right arms.
- `lerobot/src/lerobot/robots/robot.py`: the calibration file lookup/save behavior used by the follower.
- `calibration/robots/so_follower/follower_arm1_left.json` and `follower_arm1_right.json`: calibration data for the `follower_arm1_left` and `follower_arm1_right` arm IDs.
- `calibration/teleoperators/so_leader/leader_arm_left.json` and `leader_arm_right.json`: calibration data for the two leader arms.

The arm station also needs LeRobot and its Python dependencies installed. To apply these project-specific LeRobot files, copy the contents of `lerobot/src/lerobot/` into the matching `src/lerobot/` paths of the LeRobot checkout used at runtime. The calibration files are used from here, not copied: `calibration_dir: ../extra_dependnecies/calibration` in `config/arm_local.yaml` makes arm_station set `HF_LEROBOT_CALIBRATION` to this folder at every start, so `~/.cache/huggingface/lerobot/calibration` is not read, and arm_station does not start when `follower_arm1_left.json` or `follower_arm1_right.json` is missing. `python -m commands.calibrate_arm <arm>` (from `arm_station/`) writes a new calibration here; commit it.
