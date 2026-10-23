#!/usr/bin/env bash
# Start the robot web control server on the Jetson using the lerobot env python.
set -e
cd "$(dirname "$0")"
exec "$HOME/miniforge3/envs/lerobot/bin/python" -m uvicorn app:app --host 0.0.0.0 --port 8000
