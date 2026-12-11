#!/usr/bin/env bash
# Start the arm Jetson: only arm_station (the two arms, their wrist cameras
# and the policy on the GPU). The laptop runs the rest of the robot
# (start.sh, arm:=remote) and reaches it over the Ethernet cable.
# code/arm_station/README.md

usage() {
    cat <<'EOF'
Usage: start_arm.sh [options] [launch arguments name:=value ...]

Builds xlerobot_interfaces and arm_station when needed, then runs
arm_station with config/arm_local.yaml (the arms' ports, wrist cameras and
models on this Jetson).

Options:
  --build       Force a rebuild
  --no-build    Skip the build check
  --build-only  Build what needs it, then exit without starting
  -n            Print the command without running it
  -h, --help    Show this help

Examples:
  start_arm.sh
  start_arm.sh config_file:=$HOME/my_arm.yaml
EOF
}

say()  { printf '\033[1;36m[arm]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[arm] warning:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m[arm] error:\033[0m %s\n' "$*" >&2; exit 1; }

REPO="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
WS="$(cd "$REPO/../../.." && pwd)"
ROS_SETUP=/opt/ros/jazzy/setup.bash
LAPTOP=192.168.50.1

build=auto build_only=false dry_run=false extra=()
for arg in "$@"; do
    case "$arg" in
        --build) build=force ;;
        --no-build) build=skip ;;
        --build-only) build_only=true ;;
        -n) dry_run=true ;;
        -h|--help) usage; exit 0 ;;
        *:=*) extra+=("$arg") ;;
        *) usage >&2; die "unknown argument: $arg" ;;
    esac
done

if [[ -n "${VIRTUAL_ENV:-}" ]]; then
    PATH="${PATH//$VIRTUAL_ENV\/bin:/}"
    unset VIRTUAL_ENV
fi
[[ -f "$ROS_SETUP" ]] || die "$ROS_SETUP not found"
set +u
# shellcheck disable=SC1090
source "$ROS_SETUP"
# shellcheck disable=SC1091
source "$REPO/scripts/ros_env.sh"

# --- Build: only what this Jetson runs ---------------------------------------
stamp="$WS/build/.start_arm_sh_stamp"
build_cmd=(colcon build --symlink-install
    --base-paths src/HCR2026_MilkDragon/code/xlerobot_interfaces
        src/HCR2026_MilkDragon/code/arm_station
    --packages-select xlerobot_interfaces arm_station
    --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3)

needs_build() {
    [[ -f "$WS/install/setup.bash" && -f "$stamp" ]] || return 0
    [[ -n "$(cd "$REPO" && find xlerobot_interfaces arm_station/setup.py \
        arm_station/package.xml arm_station/launch arm_station/config \
        arm_station/commands -newer "$stamp" -print -quit 2>/dev/null)" ]]
}

if [[ "$build" == force ]] || { [[ "$build" == auto ]] && needs_build; }; then
    say "build: ${build_cmd[*]}"
    if ! $dry_run; then
        (cd "$WS" && "${build_cmd[@]}") || die "build failed"
        mkdir -p "$WS/build" && touch "$stamp"
    fi
elif [[ "$build" == auto ]]; then
    say "build is up to date"
fi
if $build_only; then
    exit 0
fi

if [[ -f "$WS/install/setup.bash" ]]; then
    # shellcheck disable=SC1091
    source "$WS/install/setup.bash"
elif ! $dry_run; then
    die "$WS/install/setup.bash not found; run without --no-build"
fi

# --- Preflight ----------------------------------------------------------------
if [[ -z "${MLKDRG_LINK_ADDRESS:-}" ]]; then
    warn "no address on the cable to the laptop (192.168.50.x): plug it in, or run scripts/setup_link.sh arm once"
elif ! ping -c 1 -W 1 "$LAPTOP" >/dev/null 2>&1; then
    warn "the laptop ($LAPTOP) does not answer ping; arm_station waits for its /robot/state"
else
    say "laptop $LAPTOP answers on the cable ($MLKDRG_LINK_ADDRESS)"
fi
# The models were trained with the fork's threshold gripper; upstream
# LeRobot (pip install lerobot) leaves the gripper nearly shut.
lerobot_python="$(sed -nE 's/^lerobot_python:[[:space:]]*([^[:space:]#]+).*/\1/p' "$REPO/config/arm_local.yaml")"
lerobot_python="${lerobot_python/#\~/$HOME}"
if [[ -x "$lerobot_python" ]] && ! "$lerobot_python" -c \
        'import lerobot.robots.so_follower.gripper_trigger' >/dev/null 2>&1; then
    warn "LeRobot in $lerobot_python has no threshold gripper: install the fork (git clone https://github.com/Shad0wSAMA/lerobot.git ~/lerobot; pip install --no-deps -e ~/lerobot), code/arm_station/README.md"
fi
if ! $dry_run && pgrep -f 'lib/arm_station/arm_station' >/dev/null; then
    die "arm_station is already running (pkill -INT -f 'ros2 launch arm_station')"
fi

cmd=(ros2 launch arm_station arm_station.launch.py
    "config_file:=$REPO/config/arm_local.yaml" "${extra[@]}")
if $dry_run; then
    printf '%q ' "${cmd[@]}"; echo
    exit 0
fi
say "launch: ${cmd[*]}"
say "stop with Ctrl+C"
exec "${cmd[@]}"
