#!/bin/bash
# Start the whole robot the way mlkdrg-robot.service does.
#
# Settings come from ~/HCR_ws/robot.env (optional), for example:
#   MLKDRG_MODE=task          task | mapping | turn
#   MLKDRG_ARM=local          none | remote | local | sim
#   MLKDRG_HARDWARE=true      false: nothing moves
#   MLKDRG_ARGS="console_host:=0.0.0.0"
# and API keys from ~/HCR_ws/.env (DEEPSEEK_API_KEY=... or GEMINI_API_KEY=...).
set -e
WS="${MLKDRG_WS:-$HOME/HCR_ws}"
set -a
[ -f "$WS/.env" ] && . "$WS/.env"
[ -f "$WS/robot.env" ] && . "$WS/robot.env"
set +a
set +u
source /opt/ros/jazzy/setup.bash
source "$WS/install/setup.bash"
# Images (~770 KB a frame) are larger than Fast DDS's default shared-memory
# segment, so they went over UDP in fragments and most were lost (the OAK-D
# made 28 Hz, 5 Hz arrived). LARGE_DATA sends them over shared memory / TCP.
export FASTDDS_BUILTIN_TRANSPORTS="${FASTDDS_BUILTIN_TRANSPORTS:-LARGE_DATA}"
exec ros2 launch mlkdrg_control robot.launch.py \
    mode:="${MLKDRG_MODE:-task}" \
    arm:="${MLKDRG_ARM:-local}" \
    enable_hardware:="${MLKDRG_HARDWARE:-true}" \
    ${MLKDRG_ARGS:-}
