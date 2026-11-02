#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
BASE_MODEL="${BASE_MODEL:-/workspace/checkpoint/ckpt_1029}"
DATA_PATH="${DATA_PATH:-/workspace/datasets/Lerobot_1028_12_dim}"
LOG_PATH="${LOG_PATH:-$SCRIPT_DIR/run_action_head.log}"
PLOT_PATH="${PLOT_PATH:-$SCRIPT_DIR/ckpt1_run_action_head.png}"

PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}" \
python -W "ignore::UserWarning:torchvision.io._video_deprecation_warning" \
    "$SCRIPT_DIR/eval_policy_cached_latents.py" \
    --model-path "$BASE_MODEL" \
    --dataset-path "$DATA_PATH" \
    --data-config unified_data_config \
    --data-config-yaml "$PROJECT_DIR/data_config.yaml" \
    --steps "${STEPS:-1000}" \
    --trajs "${TRAJS:-1}" \
    --start-traj "${START_TRAJ:-10}" \
    --modality-keys joints \
    --eval-valid-names arm \
    --embodiment-tag new_embodiment \
    --plot \
    --save-plot-path "$PLOT_PATH" \
    > "$LOG_PATH" 2>&1

cat "$LOG_PATH"
