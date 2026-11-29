#!/usr/bin/env bash
set -euo pipefail

# Run the local ACT checkpoint on the SO101 follower. Type /start to move,
# /stop to stop a run, and Ctrl-C to disconnect. No dataset is recorded.
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export HF_LEROBOT_CALIBRATION="$PROJECT_ROOT/extra_dependnecies/calibration"  # the repository's, always
MODEL_PATH="${MODEL_PATH:-$PROJECT_ROOT/models/Act_1103}"
ROBOT_PORT="${ROBOT_PORT:-/dev/serial/by-id/usb-1a86_USB_Single_Serial_58CD176748-if00}"
WRIST_CAMERA="${WRIST_CAMERA:-/dev/video2}"
OAK_PORT="${OAK_PORT:-5555}"
DURATION="${DURATION:-60}"
export OAK_PORT

if [[ "$WRIST_CAMERA" =~ ^[0-9]+$ ]]; then
  WRIST_SOURCE="$WRIST_CAMERA"
else
  WRIST_SOURCE="'$WRIST_CAMERA'"
fi

cmd=(
  lerobot-rollout
  --strategy.type=base
  --inference.type=sync
  --policy.path="$MODEL_PATH"
  --robot.type=so101_follower
  --robot.port="$ROBOT_PORT"
  --robot.id=follower_arm_right
  --robot.use_degrees=true
  --robot.max_relative_target=10.0
  --robot.cameras="{wrist: {type: opencv, index_or_path: $WRIST_SOURCE, width: 640, height: 480, fps: 30, backend: 200}, head: {type: zmq, server_address: '127.0.0.1', port: $OAK_PORT, camera_name: head, width: 640, height: 480, fps: 30}}"
  --fps=30
  --duration="$DURATION"
  --interactive=true
  --return_to_initial_position=false
)

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' "${cmd[@]}"
  printf '\n'
  exit 0
fi

for file in config.json model.safetensors policy_preprocessor.json policy_postprocessor.json; do
  if [[ ! -f "$MODEL_PATH/$file" ]]; then
    echo "Missing ACT checkpoint file: $MODEL_PATH/$file" >&2
    exit 1
  fi
done

source "$PROJECT_ROOT/lerobot/.venv/bin/activate"
source "$PROJECT_ROOT/commands/_oak_stream.sh"
start_oak_stream
"${cmd[@]}"
