#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
PID_FILE="$SCRIPT_DIR/service.pid"
LOG_FILE="$SCRIPT_DIR/service.log"
if [[ -f "$PID_FILE" ]]; then
  old_pid="$(cat "$PID_FILE")"
  if kill -0 "$old_pid" 2>/dev/null && ps -p "$old_pid" -o args= | grep -Fq 'eagle_zmq_service.py'; then
    echo "Eagle service is already running (PID $old_pid)."
    exit 0
  fi
  rm -f "$PID_FILE"
fi
cd "$PROJECT_DIR"
nohup python "$SCRIPT_DIR/eagle_zmq_service.py" --checkpoint /workspace/checkpoint/ckpt_1029 --host 127.0.0.1 --port 5560 >> "$LOG_FILE" 2>&1 < /dev/null &
service_pid=$!
echo "$service_pid" > "$PID_FILE"
sleep 1
if ! kill -0 "$service_pid" 2>/dev/null; then
  rm -f "$PID_FILE"
  echo "Eagle service failed to start; inspect $LOG_FILE" >&2
  exit 1
fi
echo "Started Eagle service (PID $service_pid). Log: $LOG_FILE"
