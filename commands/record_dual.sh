#!/usr/bin/env bash
set -euo pipefail

# Usage: ./commands/record_dual.sh [owner/dataset] ["Task description"]
# Both SO101 arms have five joints and one gripper (12 actions total).
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
source "$PROJECT_ROOT/lerobot/.venv/bin/activate"

REPO_ID="${1:-jay/recording_dual_so101}"
TASK="${2:-Pick and place the vial from the table to the platform.}"
DATASET_ROOT="$PROJECT_ROOT/data/$REPO_ID"
RESUME=false
[[ -f "$DATASET_ROOT/meta/info.json" ]] && RESUME=true
RIGHT_WRIST_CAMERA="${RIGHT_WRIST_CAMERA:-/dev/v4l/by-path/pci-0000:04:00.3-usb-0:2.2:1.0-video-index0}"
LEFT_WRIST_CAMERA="${LEFT_WRIST_CAMERA:-/dev/v4l/by-path/pci-0000:04:00.3-usb-0:2.4.3:1.0-video-index0}"
FOLLOWER_ID="${FOLLOWER_ID:-follower_arm}"
LEADER_ID="${LEADER_ID:-leader_arm}"
OAK_PORT="${OAK_PORT:-5555}"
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

cmd=(
  python -m commands.mixed_record
  --robot.type=mixed_so_follower
  --robot.left_arm_config.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5AE6085963-if00
  --robot.right_arm_config.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_58CD176748-if00
  --robot.id="$FOLLOWER_ID"
  --teleop.type=mixed_so_leader
  --teleop.left_arm_config.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_58FA092587-if00
  --teleop.right_arm_config.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5A46084459-if00
  --teleop.id="$LEADER_ID"
  --robot.left_arm_config.cameras="{wrist: {type: opencv, index_or_path: $LEFT_WRIST_SOURCE, width: 640, height: 480, fps: 30}}"
  --robot.right_arm_config.cameras="{wrist: {type: opencv, index_or_path: $RIGHT_WRIST_SOURCE, width: 640, height: 480, fps: 30}}"
  --robot.cameras="{head: {type: zmq, server_address: '127.0.0.1', port: $OAK_PORT, camera_name: head, width: 640, height: 480, fps: 30}}"
  --dataset.repo_id="$REPO_ID"
  --dataset.root="$DATASET_ROOT"
  --dataset.single_task="$TASK"
  --dataset.fps=30
  --dataset.num_episodes="${NUM_EPISODES:-10}"
  --dataset.episode_time_s="${EPISODE_TIME_S:-60}"
  --dataset.reset_time_s="${RESET_TIME_S:-30}"
  --dataset.push_to_hub=false
  --resume="$RESUME"
  --display_data=true
)

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' "${cmd[@]}"
  printf '\n'
  exit 0
fi

source "$PROJECT_ROOT/commands/_oak_stream.sh"
start_oak_stream
"${cmd[@]}"
