#!/bin/bash
# Start the whole robot the way mlkdrg-robot.service does.
#
# Settings come from ~/HCR_ws/robot.env (optional), for example:
#   MLKDRG_MODE=task          task | mapping | turn
#   MLKDRG_ARM=remote         none | remote | local | sim
#                             (default: local on a Jetson, remote elsewhere)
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
source "$WS/src/HCR2026_MilkDragon/code/scripts/ros_env.sh"
if [ -e /etc/nv_tegra_release ]; then default_arm=local; else default_arm=remote; fi
exec ros2 launch mlkdrg_control robot.launch.py \
    mode:="${MLKDRG_MODE:-task}" \
    arm:="${MLKDRG_ARM:-$default_arm}" \
    enable_hardware:="${MLKDRG_HARDWARE:-true}" \
    ${MLKDRG_ARGS:-}
