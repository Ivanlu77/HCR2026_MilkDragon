#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PID_FILE="$SCRIPT_DIR/service.pid"
pid=""
if [[ -f "$PID_FILE" ]]; then pid="$(cat "$PID_FILE")"; fi
if [[ ! "$pid" =~ ^[0-9]+$ ]] || ! ps -p "$pid" -o args= 2>/dev/null | grep -Fq 'eagle_zmq_service.py'; then
  pid="$(pgrep -f '[e]agle_zmq_service.py' | head -n 1 || true)"
fi
if [[ ! "$pid" =~ ^[0-9]+$ ]]; then
  rm -f "$PID_FILE"
  echo "No Eagle service found in this environment."
  exit 0
fi
echo "Sending graceful stop to Eagle service (PID $pid)."
kill -TERM "$pid"
for _ in $(seq 1 30); do
  if ! kill -0 "$pid" 2>/dev/null; then
    rm -f "$PID_FILE"
    echo "Eagle service stopped."
    exit 0
  fi
  sleep 1
done
echo "Service did not exit after 30 seconds; force stopping PID $pid." >&2
kill -KILL "$pid" 2>/dev/null || true
rm -f "$PID_FILE"
echo "Eagle service stopped."
