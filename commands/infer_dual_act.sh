#!/usr/bin/env bash
set -euo pipefail

# sudo chmod 666  /dev/ttyACM0 /dev/ttyACM1 /dev/ttyACM2 /dev/ttyACM3 /dev/ttyACM4 /dev/ttyACM5

# Usage: ./commands/rollout_dual.sh [checkpoint_path] ["Task description"]
# Direct inference with SmolVLA (no dataset recording).

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

POLICY_PATH="${1:-/home/m2/workspace/training/outputs/train/act_1118_02/checkpoints/030000/pretrained_model}"
TASK="${2:-Pick and place the vial from the table to the platform.}"
RIGHT_WRIST_CAMERA="${RIGHT_WRIST_CAMERA:-/dev/v4l/by-path/pci-0000:00:14.0-usbv2-0:1.2:1.0-video-index0}"
LEFT_WRIST_CAMERA="${LEFT_WRIST_CAMERA:-/dev/v4l/by-path/pci-0000:00:14.0-usbv2-0:1.3:1.0-video-index0}"
FOLLOWER_ID="${FOLLOWER_ID:-follower_arm1}"
OAK_PORT="${OAK_PORT:-5555}"
DURATION="${DURATION:-60}"
N_ACTION_STEPS="${N_ACTION_STEPS:-50}"
FPS="${FPS:-30}"
export OAK_PORT

camera_source() {
  if [[ "$1" =~ ^[0-9]+$ ]]; then
    printf '%s' "$1"
  else
    printf "'%s'" "$1"
  fi
}
RIGHT_WRIST_SOURCE="$(camera_source "$RIGHT_WRIST_CAMERA")"
LEFT_WRIST_SOURCE="$(camera_source "$LEFT_WRIST_CAMERA")"

# ---- Preflight checks -------------------------------------------------------
fail() { echo "ERROR: $*" >&2; exit 1; }

[[ -f "$POLICY_PATH/config.json" ]] || fail "Checkpoint not found: $POLICY_PATH/config.json"

for dev in \
  /dev/serial/by-id/usb-1a86_USB_Single_Serial_5AE6085963-if00 \
  /dev/serial/by-id/usb-1a86_USB_Single_Serial_58CD176748-if00; do
  [[ -e "$dev" ]] || fail "Follower serial device missing: $dev"
done

[[ -e "$RIGHT_WRIST_CAMERA" ]] || fail "Right wrist camera missing: $RIGHT_WRIST_CAMERA"
[[ -e "$LEFT_WRIST_CAMERA" ]]  || fail "Left wrist camera missing: $LEFT_WRIST_CAMERA"

# ---- OAK stream -------------------------------------------------------------
source "$PROJECT_ROOT/commands/_oak_stream.sh"
start_oak_stream

TRACE_POLICY_INPUT=1

# ---- Rollout ----------------------------------------------------------------
cmd=(
  python -m commands.mixed_rollout
  --strategy.type=base
  --robot.type=mixed_so_follower
  --robot.left_arm_config.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5AE6085963-if00
  --robot.right_arm_config.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_58CD176748-if00
  --robot.id="$FOLLOWER_ID"
  --robot.left_arm_config.cameras="{wrist: {type: opencv, index_or_path: $LEFT_WRIST_SOURCE, width: 640, height: 480, fps: 30, fourcc: MJPG}}"
  --robot.right_arm_config.cameras="{wrist: {type: opencv, index_or_path: $RIGHT_WRIST_SOURCE, width: 640, height: 480, fps: 30, fourcc: MJPG}}"
  --robot.cameras="{head: {type: zmq, server_address: '127.0.0.1', port: $OAK_PORT, camera_name: head, width: 640, height: 480, fps: 30}}"
  --policy.path="$POLICY_PATH"
  --duration="$DURATION"
  --policy.n_action_steps=$N_ACTION_STEPS
  --display_data=true
  --device=cuda
  --fps="$FPS"
)

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' "${cmd[@]}"
  printf '\n'
  exit 0
fi

"${cmd[@]}"

