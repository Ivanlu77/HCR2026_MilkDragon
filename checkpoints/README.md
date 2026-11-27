# Training checkpoints

Each directory contains the resolved `checkpoints/last` snapshot from its training run, including both `pretrained_model/` for inference and `training_state/` for resuming training.

- `act_1118_03/020000/`: step 20,000
- `act_1115_02/030000/`: step 30,000
- `act_1120_01/040000/`: step 40,000 (the model `table` in `config/arm_local.yaml`)

ACT exports of `act_data1126_h200` (20,000 steps, 256×256 crop-resize preprocessing), the `pretrained_model` files directly in the folder:

- `light/`: `recording_dual_so101_light` (the model `light`, TURN_OFF_LIGHT)
- `bin/`: `recording_dual_so101_bin` (the model `bin`, DROP_TRASH)
- `box/`: `recording_dual_so101_box` (the model `box`, no task operation yet)

To run inference with one of these, pass its `pretrained_model` directory as the first argument to `commands/infer_dual_act.sh`.

The Jetson launcher defaults to this repository’s act_1120_01/040000/pretrained_model/ directory. Place the complete pretrained_model export there, or pass another checkpoint path explicitly.
