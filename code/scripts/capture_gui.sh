#!/usr/bin/env bash
# Start the collector without rebuilding the ROS package.
CAPTURE_REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source /opt/ros/jazzy/setup.bash
source "$CAPTURE_REPO/set_ros_domain_10.bash"
if [[ -f "$CAPTURE_REPO/../../../install/setup.bash" ]]; then
    source "$CAPTURE_REPO/../../../install/setup.bash"
fi
set -e
export PYTHONPATH="$CAPTURE_REPO${PYTHONPATH:+:$PYTHONPATH}"
exec /usr/bin/python3 -m mlkdrg_control.capture_gui "$@"
