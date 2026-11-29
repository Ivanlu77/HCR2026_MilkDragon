#!/usr/bin/env bash
set -euo pipefail

# Usage: ./commands/record.sh [your_name/dataset_name] ["Task description"]
# Edit the defaults below to name your dataset and describe the demonstrated task.
# Override WRIST_CAMERA (OpenCV index/path) or OAK_PORT if needed.
# Dependencies in lerobot/.venv: depthai>=3,<4 and pyzmq.
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export HF_LEROBOT_CALIBRATION="$PROJECT_ROOT/extra_dependnecies/calibration"  # the repository's, always
source "$PROJECT_ROOT/lerobot/.venv/bin/activate"

REPO_ID="${1:-jay/recording}"
TASK="${2:-Reach and turn off the light switch.}"
# Keep datasets under the project's data folder, separated by repository ID.
DATASET_ROOT="$PROJECT_ROOT/data/$REPO_ID"
RESUME=false
[[ -f "$DATASET_ROOT/meta/info.json" ]] && RESUME=true
WRIST_CAMERA="${WRIST_CAMERA:-/dev/video2}"
WRIST_SOURCE="'$WRIST_CAMERA'"
if [[ "$WRIST_CAMERA" =~ ^[0-9]+$ ]]; then
  WRIST_SOURCE="$WRIST_CAMERA"
fi
export OAK_PORT="${OAK_PORT:-5555}"
READY_FILE="$(mktemp)"
export READY_FILE

# This LeRobot version supports ZMQ cameras but has no native DepthAI backend.
# Publish only OAK-D CAM_A, the same RGB camera selected by oakd_view.py.
python -u - <<'PY' &
import base64
import os
from pathlib import Path
import signal
import time

import cv2
import depthai as dai
import zmq

signal.signal(signal.SIGTERM, lambda *_: exit(0))
if not dai.Device.getAllAvailableDevices():
    raise SystemExit("No OAK-D found. Check USB/power and close other camera programs.")

with zmq.Context() as context:
    with context.socket(zmq.PUB) as publisher:
        publisher.setsockopt(zmq.LINGER, 0)
        publisher.setsockopt(zmq.SNDHWM, 2)
        publisher.bind(f"tcp://127.0.0.1:{os.environ['OAK_PORT']}")
        with dai.Pipeline() as pipeline:
            camera = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
            output = camera.requestOutput((640, 480), type=dai.ImgFrame.Type.BGR888i, fps=30)
            queue = output.createOutputQueue(maxSize=1, blocking=False)
            pipeline.start()
            ready = False
            while pipeline.isRunning():
                message = queue.tryGet()
                if message is None:
                    time.sleep(0.001)
                    continue
                # Match LeRobot's ImageServer: encode RGB array values, since
                # its ZMQCamera returns decoded values without BGR->RGB conversion.
                frame = cv2.cvtColor(message.getCvFrame(), cv2.COLOR_BGR2RGB)
                ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if not ok:
                    raise RuntimeError("Could not encode OAK-D RGB frame")
                publisher.send_json({
                    "timestamps": {"head": time.time()},
                    "images": {"head": base64.b64encode(jpeg).decode("ascii")},
                })
                if not ready:
                    Path(os.environ["READY_FILE"]).write_text("ready")
                    ready = True
PY
OAK_PID=$!

cleanup() {
  kill "$OAK_PID" 2>/dev/null || true
  wait "$OAK_PID" 2>/dev/null || true
  rm -f -- "$READY_FILE"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Wait for the first OAK frame before connecting the robot.
for ((attempt=0; attempt<150; attempt++)); do
  if ! kill -0 "$OAK_PID" 2>/dev/null; then
    echo "OAK-D stream failed to start; see the error above." >&2
    exit 1
  fi
  [[ -s "$READY_FILE" ]] && break
  sleep 0.2
done
if [[ ! -s "$READY_FILE" ]]; then
  echo "Timed out waiting for the OAK-D RGB camera." >&2
  exit 1
fi

lerobot-record \
  --robot.type=so101_follower \
  --robot.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_58CD176748-if00 \
  --robot.id=follower_arm_right \
  --robot.max_gripper_torque=300 \
  --teleop.type=so101_leader \
  --teleop.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5A46084459-if00 \
  --teleop.id=leader_arm_right \
  --robot.cameras="{wrist: {type: opencv, index_or_path: $WRIST_SOURCE, width: 640, height: 480, fps: 30, backend: 200}, head: {type: zmq, server_address: '127.0.0.1', port: $OAK_PORT, camera_name: head, width: 640, height: 480, fps: 30}}" \
  --dataset.repo_id="$REPO_ID" \
  --dataset.root="$DATASET_ROOT" \
  --dataset.single_task="$TASK" \
  --dataset.fps=30 \
  --dataset.num_episodes=10 \
  --dataset.episode_time_s=60 \
  --dataset.reset_time_s=30 \
  --dataset.push_to_hub=false \
  --resume="$RESUME" \
  --display_data=true \
  --display_compressed_images=true
