#!/usr/bin/env bash
# Source this file, then call start_oak_stream before launching LeRobot.

_stop_oak_stream() {
  kill "$OAK_PID" 2>/dev/null || true
  wait "$OAK_PID" 2>/dev/null || true
  rm -f -- "$READY_FILE"
}

start_oak_stream() {
  READY_FILE="$(mktemp)"
  export READY_FILE OAK_PORT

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
  trap _stop_oak_stream EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM

  for ((attempt=0; attempt<150; attempt++)); do
    if ! kill -0 "$OAK_PID" 2>/dev/null; then
      echo "OAK-D stream failed to start; see the error above." >&2
      return 1
    fi
    [[ -s "$READY_FILE" ]] && return 0
    sleep 0.2
  done
  echo "Timed out waiting for the OAK-D RGB camera." >&2
  return 1
}
