SCRIPT_DIR=.

BASE_MODEL="/workspace/checkpoint/ckpt_1029"
DATA_PATH="/workspace/datasets/Lerobot_1028_12_dim"
LOG_PATH="ckpt1_run_eval.log"

PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}" \
python -W "ignore::UserWarning:torchvision.io._video_deprecation_warning" \
    scripts/eval_policy.py \
    --model_path "$BASE_MODEL" \
    --dataset-path "$DATA_PATH" \
    --data_config unified_data_config \
    --data_config_yaml "$SCRIPT_DIR/data_config.yaml" \
    --steps 1000 \
    --trajs 1 \
    --start_traj 10 \
    --modality_keys joints \
    --eval_valid_names arm \
    --embodiment-tag new_embodiment \
    --video_backend torchvision_av \
    --plot \
    --save_plot_path "$SCRIPT_DIR/ckpt1_eval.png" \
    > "$LOG_PATH" 2>&1
