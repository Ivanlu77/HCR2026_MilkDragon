#!/usr/bin/env bash
# Activate the HCR LeRobot environment before running this script.
# sudo chmod 666  /dev/ttyACM0 /dev/ttyACM1 /dev/ttyACM2 /dev/ttyACM3 /dev/ttyACM4 /dev/ttyACM5

set -euo pipefail

usage() {
  cat <<'HELP'
Infer ACT Multi using the bundled dual-arm rollout, calibration and cameras.

Usage:
  bash HCR2026_MilkDragon/commands/infer_dual_act_multi.sh [checkpoint] [task_index or exact prompt]

Task indices are ZERO-BASED dataset labels, unlike ACT Extra's one-based task IDs.
The saved default_task_index is used if configured; otherwise index 2 or the first saved index.

  --list-tasks  Print saved task indices and names without loading weights or opening hardware.
  --dry-run    Validate selection and print the command without opening hardware.
  --align-on-stop  After a stable ACT pause, center the detected object using right pan only.
  --visual-pan-guard  Add a small visual correction to each ACT shoulder-pan output.
    Other ACT joint targets continue normally; mutually exclusive with --align-on-stop.
  --stop-on-complete-end  Stop after confirmed completion and measured task-specific dataset end state.
  --stop-on-complete-return  Legacy alias; now uses dataset end-state ranges, not the initial pose.

Examples:
  bash HCR2026_MilkDragon/commands/infer_dual_act_multi.sh --dry-run
  bash HCR2026_MilkDragon/commands/infer_dual_act_multi.sh --list-tasks
  TASK_INDEX=1 bash HCR2026_MilkDragon/commands/infer_dual_act_multi.sh
  bash HCR2026_MilkDragon/commands/infer_dual_act_multi.sh /path/to/pretrained_model 3

Environment overrides:
  POLICY_PATH, TASK_INDEX or TASK (exact saved name), PYTHON_BIN (active environment)
  LEFT_ARM_PORT, RIGHT_ARM_PORT, LEFT_WRIST_CAMERA, RIGHT_WRIST_CAMERA, FOLLOWER_ID
  OAK_PORT, DURATION (60), N_ACTION_STEPS (saved checkpoint value), FPS (30)
  DEVICE (cuda), DISPLAY_DATA (true), ACTION_TRACE_PATH, TRACE_POLICY_INPUT
  STOP_ON_COMPLETE_END (0), COMPLETE_HZ (5), COMPLETE_THRESHOLD (0.8), COMPLETE_COUNT (3)
  COMPLETE_END_RANGES_PATH (commands/end_state_ranges/annotated_combined_1202_224.json)
  COMPLETE_END_JOINT_MARGIN (3 degrees), COMPLETE_END_GRIPPER_MARGIN (5 on 0-100 scale)
  COMPLETE_END_HOLD_SECONDS (0.5): every joint must stay in its selected task's end range this long.
  Bounds are final-frame dataset min/max plus margins; no comparison to the run's starting pose.
  Completion is latched after N consecutive positives; ACT continues until measured end-state match.
  Legacy STOP_ON_COMPLETE_RETURN and COMPLETE_RETURN_TOL/GRIPPER_TOL/RETURN_SECONDS are accepted.
  Works without the object head/pan guard. Completion/state/results are written to the action trace.
  OBJECT_HEAD_PATH (optional extra box/presence head; available through policy object APIs)
  ALIGN_ON_STOP (0), ALIGN_IMAGE_SIGN (-1 for this setup; override with +1/-1)
  VISUAL_PAN_GUARD (0): enable the action-output guard instead of pause alignment.
    Sign means increasing pan moves OBJECT IMAGE X right (+1) or left (-1).
    The physical direction of arm movement does not determine this sign.
  ALIGN_HZ (5), ALIGN_TOLERANCE_PX (5), ALIGN_PIXEL_WIDTH (224), ALIGN_CONFIDENCE (0.8)
  ALIGN_STOP_SECONDS (0.5), ALIGN_STOP_EPS (0.3), ALIGN_REARM_DELTA (1.0)
  ALIGN_PAN_KP (0.375), ALIGN_MAX_STEP (0.3), ALIGN_MAX_SPEED (5), ALIGN_MAX_OFFSET (5)
  ALIGN_MAX_SECONDS (12), ALIGN_LOST_SECONDS (1)
  Gain reference: approximately 80 px = 30 degrees at image width 224.
  Pan increments use driver command units (degrees with this robot's defaults).
  Stop thresholds use each joint's command units; grippers use their own 0-100 scale.
  Pixel error is horizontal distance to image center at ALIGN_PIXEL_WIDTH; KP is command units/pixel.
  Other joint targets stay fixed only during pause alignment; the guard preserves other ACT outputs.
  Without a confident detection the guard passes all ACT outputs through, including pan.
  When detected it adds a bounded adjustment to the current ACT pan target; other outputs pass through.
  Only the adjustment is held between detector updates; it does not accumulate across actions.
  Centered/missing detections give zero adjustment. Detection loss does not stop ACT.
  Invalid output latches a fault; explicit reset is needed to clear it.
  ALIGN_MAX_SECONDS, ALIGN_LOST_SECONDS, ALIGN_STOP_* and ALIGN_REARM_DELTA apply only to pause alignment.
  For the guard, ALIGN_MAX_OFFSET caps the additive deviation from the ACT pan output.
  Existing shutdown behavior applies to faults in either mode.

Use the HCR checkout's environment (Transformers 5.4/5.5), for example:
  PYTHON_BIN=/path/to/environment/bin/python bash commands/infer_dual_act_multi.sh /path/to/pretrained_model
ACT Multi has no binary or language-MLP conditioning. Only the selected expert runs.
HELP
}

TASK_INDEX="${TASK_INDEX:-}"

# Setup-specific visual-pan defaults. The live trace suggests image x decreases
# as pan increases. Keep the additive visual correction small relative to ACT.
# Explicit environment values still take precedence over these defaults.
export ALIGN_IMAGE_SIGN="${ALIGN_IMAGE_SIGN:--1}"
export ALIGN_MAX_STEP="${ALIGN_MAX_STEP:-0.3}"
export ALIGN_MAX_SPEED="${ALIGN_MAX_SPEED:-5}"
export ALIGN_MAX_OFFSET="${ALIGN_MAX_OFFSET:-5}"

CALLER_DIR="$PWD"
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE_ROOT="$(cd -- "${PROJECT_ROOT}/.." && pwd)"
export COMPLETE_END_RANGES_PATH="${COMPLETE_END_RANGES_PATH:-${PROJECT_ROOT}/commands/end_state_ranges/annotated_combined_1202_224.json}"
if [[ "$COMPLETE_END_RANGES_PATH" != /* ]]; then
  export COMPLETE_END_RANGES_PATH="${CALLER_DIR}/${COMPLETE_END_RANGES_PATH}"
fi
# Set OBJECT_HEAD_PATH to the real extra-head file in the calling environment.
export COMPLETE_THRESHOLD="${COMPLETE_THRESHOLD:-0.8}"
ARGS=()
LIST_TASKS=0
DRY_RUN="${DRY_RUN:-0}"
for argument in "$@"; do
  case "$argument" in
    --help|-h) usage; exit 0 ;;
    --list-tasks) LIST_TASKS=1 ;;
    --dry-run) DRY_RUN=1 ;;
    --align-on-stop) export ALIGN_ON_STOP=1 ;;
    --visual-pan-guard) export VISUAL_PAN_GUARD=1 ;;
    --stop-on-complete-end|--stop-on-complete-return) export STOP_ON_COMPLETE_END=1 ;;
    *) ARGS+=("$argument") ;;
  esac
done
if [[ -z "${OBJECT_HEAD_PATH:-}" && -f "$PROJECT_ROOT/commands/weights/act_multi_object_head.pt" ]]; then
  if [[ "${ALIGN_ON_STOP:-0}" =~ ^(1|true|yes|on)$ || "${VISUAL_PAN_GUARD:-0}" =~ ^(1|true|yes|on)$ ]]; then
    export OBJECT_HEAD_PATH="$PROJECT_ROOT/commands/weights/act_multi_object_head.pt"
  fi
fi
fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
(( ${#ARGS[@]} <= 2 )) || fail "Expected checkpoint and task index/prompt; ACT Multi has no binary inputs."
POLICY_PATH="${ARGS[0]:-${POLICY_PATH:-${PROJECT_ROOT}/commands/checkpoints/act_multi/pretrained_model}}"
[[ "$POLICY_PATH" == /* ]] || POLICY_PATH="${CALLER_DIR}/${POLICY_PATH}"
SELECTOR="${ARGS[1]:-${TASK:-${TASK_INDEX:-}}}"
if [[ -n "${OBJECT_HEAD_PATH:-}" && "$OBJECT_HEAD_PATH" != /* ]]; then
  export OBJECT_HEAD_PATH="${CALLER_DIR}/${OBJECT_HEAD_PATH}"
fi
PYTHON_BIN="$(command -v "${PYTHON_BIN:-python}")" || fail "Python interpreter not found."
export PATH="$(dirname -- "$PYTHON_BIN"):$PATH"
export PYTHONPATH="${PROJECT_ROOT}/lerobot/src:${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
cd "$PROJECT_ROOT"

SELECTION="$("$PYTHON_BIN" - "$POLICY_PATH" "$SELECTOR" "$LIST_TASKS" <<'PY'
import json
import os
from pathlib import Path
import sys

from commands.act_multi_rollout import select_task
from commands.act_multi_alignment import AlignmentConfig
from commands.act_multi_completion import CompletionConfig
from commands.act_multi_end_states import EndStateRanges

root, selector, listing = sys.argv[1:]
config = json.loads((Path(root) / "config.json").read_text())
# Validate mapping even when listing tasks, before any model/hardware initialization.
select_task(config)
if listing == "1":
    indices = config.get("task_indices") or list(range(config["num_tasks"]))
    names = config.get("task_names") or [""] * len(indices)
    for slot, (index, name) in enumerate(zip(indices, names, strict=True)):
        print(f"task_index={index} (expert {slot}): {name or '<no saved name>'}")
    raise SystemExit(0)
if not (Path(root) / "model.safetensors").is_file():
    raise SystemExit(f"Model weights not found in {root}")
index, name = select_task(config, selector)
try:
    completion = CompletionConfig.from_environment()
    if completion is not None:
        completion.validate(float(os.environ.get("FPS", "30")))
        if not config.get("use_task_complete_head", False):
            raise ValueError("Completion stopping requires a checkpoint with use_task_complete_head=true")
        ranges = EndStateRanges(completion.end_ranges_path)
        joint_names = config.get("action_feature_names") or next(iter(ranges.targets.values())).names
        ranges.for_task(index, joint_names, name)
    alignment = AlignmentConfig.from_environment()
    if alignment is not None:
        alignment.validate(float(os.environ.get("FPS", "30")))
        head_path = os.environ.get("OBJECT_HEAD_PATH") or config.get("object_head_path")
        if not head_path or not Path(head_path).expanduser().is_file():
            raise ValueError("Visual control requires an existing OBJECT_HEAD_PATH or saved policy.object_head_path")
except ValueError as error:
    raise SystemExit(str(error))
print(index)
print(name)
print(config.get("n_action_steps", config.get("chunk_size", 100)))
PY
)"
if [[ "$LIST_TASKS" == 1 ]]; then
  printf '%s\n' "$SELECTION"
  exit 0
fi
mapfile -t SELECTED <<< "$SELECTION"
SELECTED_INDEX="${SELECTED[0]}"
SELECTED_TASK="${SELECTED[1]}"

LEFT_ARM_PORT="${LEFT_ARM_PORT:-/dev/serial/by-id/usb-1a86_USB_Single_Serial_5AE6085963-if00}"
RIGHT_ARM_PORT="${RIGHT_ARM_PORT:-/dev/serial/by-id/usb-1a86_USB_Single_Serial_58CD176748-if00}"
RIGHT_WRIST_CAMERA="${RIGHT_WRIST_CAMERA:-/dev/v4l/by-path/pci-0000:00:14.0-usbv2-0:1.3:1.0-video-index0}"
LEFT_WRIST_CAMERA="${LEFT_WRIST_CAMERA:-/dev/v4l/by-path/pci-0000:00:14.0-usbv2-0:1.4.3:1.0-video-index0}"
export OAK_PORT="${OAK_PORT:-5555}"
export TRACE_POLICY_INPUT="${TRACE_POLICY_INPUT:-0}"
camera_source() {
  if [[ "$1" =~ ^[0-9]+$ ]]; then printf '%s' "$1";
  else "$PYTHON_BIN" -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$1"; fi
}
RIGHT_SOURCE="$(camera_source "$RIGHT_WRIST_CAMERA")"
LEFT_SOURCE="$(camera_source "$LEFT_WRIST_CAMERA")"
cmd=(
  "$PYTHON_BIN" -m commands.act_multi_rollout
  --strategy.type=base
  --inference.type=sync
  --robot.type=mixed_so_follower
  "--robot.left_arm_config.port=$LEFT_ARM_PORT"
  "--robot.right_arm_config.port=$RIGHT_ARM_PORT"
  "--robot.id=${FOLLOWER_ID:-follower_arm2}"
  "--robot.left_arm_config.cameras={wrist: {type: opencv, index_or_path: $LEFT_SOURCE, width: 640, height: 480, fps: 30, fourcc: MJPG}}"
  "--robot.right_arm_config.cameras={wrist: {type: opencv, index_or_path: $RIGHT_SOURCE, width: 640, height: 480, fps: 30, fourcc: MJPG}}"
  "--robot.cameras={head: {type: zmq, server_address: '127.0.0.1', port: $OAK_PORT, camera_name: head, width: 640, height: 480, fps: 30}}"
  "--policy.path=$POLICY_PATH"
  "--policy.default_task_index=$SELECTED_INDEX"
  --policy.pretrained_backbone_weights=null
  "--task=$SELECTED_TASK"
  "--policy.n_action_steps=${N_ACTION_STEPS:-${SELECTED[2]}}"
  "--duration=${DURATION:-60}"
  "--display_data=${DISPLAY_DATA:-true}"
  "--device=${DEVICE:-cuda}"
  "--fps=${FPS:-30}"
)
if [[ -n "${OBJECT_HEAD_PATH:-}" ]]; then
  cmd+=("--policy.object_head_path=$OBJECT_HEAD_PATH")
fi
ALIGN_ENABLED="${ALIGN_ON_STOP:-0}"
GUARD_ENABLED="${VISUAL_PAN_GUARD:-0}"
COMPLETE_ENABLED="${STOP_ON_COMPLETE_END:-0}"
LEGACY_COMPLETE_ENABLED="${STOP_ON_COMPLETE_RETURN:-0}"
if [[ "${LEGACY_COMPLETE_ENABLED,,}" =~ ^(1|true|yes|on)$ ]]; then COMPLETE_ENABLED=1; fi
if [[ "${ALIGN_ENABLED,,}" =~ ^(1|true|yes|on)$ || "${GUARD_ENABLED,,}" =~ ^(1|true|yes|on)$ || "${COMPLETE_ENABLED,,}" =~ ^(1|true|yes|on)$ ]]; then
  cmd+=(--interpolation_multiplier=1)
fi
if [[ "${ALIGN_ENABLED,,}" =~ ^(1|true|yes|on)$ || "${GUARD_ENABLED,,}" =~ ^(1|true|yes|on)$ ]]; then
  CONTROL_MODE="Stop alignment"
  if [[ "${GUARD_ENABLED,,}" =~ ^(1|true|yes|on)$ ]]; then CONTROL_MODE="Visual pan guard"; fi
  printf '%s enabled: predictor=%s Hz, tolerance=%s px at width=%s; image response sign=%s\n' \
    "$CONTROL_MODE" \
    "${ALIGN_HZ:-5}" "${ALIGN_TOLERANCE_PX:-5}" "${ALIGN_PIXEL_WIDTH:-224}" "$ALIGN_IMAGE_SIGN"
  printf 'Pan tuning: gain=%s units/px, max step=%s, max speed=%s units/s, max offset=%s\n' \
    "${ALIGN_PAN_KP:-0.375}" "$ALIGN_MAX_STEP" "$ALIGN_MAX_SPEED" "$ALIGN_MAX_OFFSET"
fi
if [[ "${COMPLETE_ENABLED,,}" =~ ^(1|true|yes|on)$ ]]; then
  printf 'Completion end-state stop enabled: %s consecutive predictions >=%s at %s Hz; range margin=%s joint/%s gripper for %s s\n' \
    "${COMPLETE_COUNT:-3}" "${COMPLETE_THRESHOLD:-0.8}" "${COMPLETE_HZ:-5}" \
    "${COMPLETE_END_JOINT_MARGIN:-${COMPLETE_RETURN_TOL:-3}}" "${COMPLETE_END_GRIPPER_MARGIN:-${COMPLETE_GRIPPER_TOL:-5}}" "${COMPLETE_END_HOLD_SECONDS:-${COMPLETE_RETURN_SECONDS:-0.5}}"
  printf 'End-state ranges: %s (task_index=%s)\n' "$COMPLETE_END_RANGES_PATH" "$SELECTED_INDEX"
fi
printf 'Checkpoint: %s\nTask index %s: %s\n' "$POLICY_PATH" "$SELECTED_INDEX" "${SELECTED_TASK:-<no saved name>}"
if [[ "$DRY_RUN" == 1 ]]; then
  printf '%q ' "${cmd[@]}"
  printf '\n'
  exit 0
fi
for device in "$LEFT_ARM_PORT" "$RIGHT_ARM_PORT"; do
  [[ -e "$device" ]] || fail "Follower serial device missing: $device"
done
for camera in "$LEFT_WRIST_CAMERA" "$RIGHT_WRIST_CAMERA"; do
  [[ "$camera" =~ ^[0-9]+$ || -e "$camera" ]] || fail "Wrist camera missing: $camera"
done
source "$PROJECT_ROOT/commands/_oak_stream.sh"
start_oak_stream
"${cmd[@]}"
