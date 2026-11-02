#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
BASE_MODEL="${BASE_MODEL:-/workspace/checkpoint/ckpt_1029}"
DATA_PATH="${DATA_PATH:-/workspace/datasets/Lerobot_1028_12_dim}"
ENDPOINT="${ENDPOINT:-tcp://127.0.0.1:5560}"
LOG_PATH="${LOG_PATH:-$SCRIPT_DIR/live_action_eval.log}"
PLOT_PATH="${PLOT_PATH:-$SCRIPT_DIR/live_action_eval.png}"
RESULTS_PATH="${RESULTS_PATH:-$SCRIPT_DIR/live_action_eval.json}"
EXTRA_ARGS=()
if [[ -n "${API_TOKEN:-}" ]]; then
  EXTRA_ARGS+=(--api-token "$API_TOKEN")
fi

PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}" \
python -W "ignore::UserWarning:torchvision.io._video_deprecation_warning" \
  "$SCRIPT_DIR/eval_live_service.py" \
  --model-path "$BASE_MODEL" \
  --dataset-path "$DATA_PATH" \
  --data-config-yaml "$PROJECT_DIR/data_config.yaml" \
  --endpoint "$ENDPOINT" \
  --steps "${STEPS:-1000}" \
  --trajs "${TRAJS:-1}" \
  --start-traj "${START_TRAJ:-0}" \
  --operating-frequency-hz "${OPERATING_FREQUENCY_HZ:-5}" \
  --video-delta-indices "${VIDEO_DELTA_INDICES:-0}" \
  --modality-keys joints \
  --eval-valid-names arm \
  --embodiment-tag new_embodiment \
  --plot \
  --save-plot-path "$PLOT_PATH" \
  --results-path "$RESULTS_PATH" \
  "${EXTRA_ARGS[@]}" \
  > "$LOG_PATH" 2>&1

cat "$LOG_PATH"
