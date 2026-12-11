# Arm calibration

The calibration of the two follower arms and the two leader arms, used by
`arm_station`:

- `calibration/robots/so_follower/follower_arm_left.json` and
  `follower_arm_right.json`: the followers (`robot_id: follower_arm`).
- `calibration/teleoperators/so_leader/leader_arm_left.json` and
  `leader_arm_right.json`: the leaders.

The files are used from here, not copied. `calibration_dir:
../extra_dependnecies/calibration` in `config/arm_local.yaml` makes
arm_station set `HF_LEROBOT_CALIBRATION` to this folder at every start, so
`~/.cache/huggingface/lerobot/calibration` is not read. arm_station does
not start when `follower_arm_left.json` or `follower_arm_right.json` is
missing. `python -m commands.calibrate_arm <arm>` (from `arm_station/`)
writes a new calibration here; commit it.

## LeRobot

LeRobot is not kept here. arm_station runs the team's fork,
<https://github.com/Shad0wSAMA/lerobot> (branch `main`, tested at
`8d1745b8`). The fork is upstream LeRobot plus one commit, "Add
load-triggered gripper control for SO followers". It adds the threshold
gripper: the gripper opens fully at an action of 25 or more, and while
closing it stops and holds at contact. The ACT models were trained on data
recorded with it; with upstream LeRobot the gripper barely opens. Install
it as in code/arm_station/README.md, "Configuration and required artifacts".
