#!/usr/bin/env bash
# One command to survey a map: source ROS, rebuild when needed, check the
# sensors, and run mapping.launch.py with the floor mouse for position and
# the BNO08x board for heading (odom:=mouse_bno).
# The survey itself is described in code/README.md#navigation-and-calibration, "Build a map".

usage() {
    cat <<'EOF'
Usage: start_mapping.sh [set name] [options] [launch arguments name:=value ...]

Starts a new, empty map in the given map set (default: the active set;
see config/map_sets.yaml). The set's previous map and waypoints are moved
to ~/HCR_ws/map_sets/.old/<name>_<date>_<time>/. The map's origin is where
the robot stands now. Drive with the keyboard window, stop with Ctrl+C and
wait for "Saving database/long-term memory...done!".

Odometry: position from the floor mouse, heading from the BNO08x board
(odom:=mouse_bno). Another mode: odom:=<mode>, see base.launch.py.

Options:
  --extend      Extend the set's map instead of starting an empty one
                (fresh:=false)
  --dry         Do not write to the motors (enable_hardware:=false)
  --console     Also start the debug console (http://127.0.0.1:8090)
  --no-viz      No RTAB-Map / RViz windows
  --no-teleop   No keyboard window (drive from the console instead)
  --build       Force a rebuild
  --no-build    Skip the build check
  -n            Print the command without running it
  -h, --help    Show this help

Any name:=value is passed to mapping.launch.py unchanged. Examples:
  start_mapping.sh                    (survey the active set)
  start_mapping.sh 2                  (survey set 2)
  start_mapping.sh 2 --extend         (add to set 2's map)
  start_mapping.sh --dry --no-teleop database_path:=/tmp/check.db
                                      (check the sensors, keep no map)
EOF
}

say()  { printf '\033[1;36m[mapping]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[mapping] warning:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m[mapping] error:\033[0m %s\n' "$*" >&2; exit 1; }

REPO="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
WS="$(cd "$REPO/../../.." && pwd)"
WHEEL_PORT=/dev/serial/by-id/usb-1a86_USB_Single_Serial_58CD176774-if00
MOUSE_DEVICE=/dev/input/by-id/usb-PixArt_HP_USB_Optical_Mouse-event-mouse

set_name="" fresh=true hw=true console=false viz=true teleop=true
build_flag="" dry_run=false
extra=()
for arg in "$@"; do
    case "$arg" in
        --extend) fresh=false ;;
        --dry) hw=false ;;
        --console) console=true ;;
        --no-viz) viz=false ;;
        --no-teleop) teleop=false ;;
        --build|--no-build) build_flag="$arg" ;;
        -n) dry_run=true ;;
        -h|--help) usage; exit 0 ;;
        *:=*) extra+=("$arg") ;;
        -*) usage >&2; die "unknown option: $arg" ;;
        *)
            [[ -z "$set_name" ]] || die "two set names: $set_name and $arg"
            [[ "$arg" =~ ^[A-Za-z0-9_-]+$ ]] \
                || die "map set name '$arg': use letters, digits, \"-\" and \"_\""
            set_name="$arg" ;;
    esac
done

# Value of a name:=value argument given by the user, or the default.
arg_value() {
    local name="$1" item value="$2"
    for item in "${extra[@]}"; do
        [[ "$item" == "$name":=* ]] && value="${item#*:=}"
    done
    printf '%s' "$value"
}

# --- Environment and build ---------------------------------------------------
# start.sh owns the build rules; let it build, then source the result here.
if ! $dry_run; then
    "$REPO/scripts/start.sh" --build-only $build_flag || die "build failed"
fi
if [[ -n "${VIRTUAL_ENV:-}" ]]; then
    PATH="${PATH//$VIRTUAL_ENV\/bin:/}"
    unset VIRTUAL_ENV
fi
# shellcheck disable=SC1091
source /opt/ros/jazzy/setup.bash
# shellcheck disable=SC1091
source "$REPO/scripts/ros_env.sh"
if [[ -f "$WS/install/setup.bash" ]]; then
    # shellcheck disable=SC1091
    source "$WS/install/setup.bash"
elif ! $dry_run; then
    die "$WS/install/setup.bash not found; run without --no-build"
fi

# --- Launch arguments ----------------------------------------------------------
args=(odom:=mouse_bno "fresh:=$fresh" "enable_hardware:=$hw"
      "console:=$console" "teleop:=$teleop"
      "rtabmap_viz:=$viz" "mapping_rviz:=$viz")
[[ -n "$set_name" ]] && args+=("map:=$set_name")
# Given last, so a name:=value on the command line wins.
args+=("${extra[@]}")
cmd=(ros2 launch mlkdrg_control mapping.launch.py "${args[@]}")

if $dry_run; then
    printf '%q ' "${cmd[@]}"; echo
    exit 0
fi

# --- Preflight ------------------------------------------------------------------
if pgrep -f 'ros2 launch mlkdrg_control (mapping|navigation)' >/dev/null; then
    die "mapping or navigation is already running. Stop it with Ctrl+C in its terminal first."
fi

odom="$(arg_value odom mouse_bno)"
if [[ "$odom" == mouse* ]]; then
    mouse="$(arg_value mouse_device "$MOUSE_DEVICE")"
    [[ -e "$mouse" ]] || die "floor mouse not found: $mouse (plug it in, or mouse_device:=<path>)"
    [[ -r "$mouse" ]] || warn "no read permission on $mouse (install config/99-mlkdrg-odom-mouse.rules)"
fi
if [[ "$odom" == *bno* ]]; then
    # esp32_imu's port: auto takes the first of these (esp32_imu.py).
    if ! compgen -G '/dev/serial/by-id/usb-Espressif_*' >/dev/null; then
        die "BNO08x board (ESP32-C3 on USB) not found: plug it in, or choose another odom:=<mode>"
    fi
fi

if [[ "$(arg_value enable_hardware "$hw")" == true ]]; then
    port="$(arg_value port "$WHEEL_PORT")"
    [[ -e "$port" ]] || die "wheel servo port not found: $port (use --dry to start without motors)"
    [[ -w "$port" ]] || warn "no write permission on $port"
    warn "MOTORS ENABLED: the wheels will move. Keep the area around the robot clear."
else
    say "dry run: no motor writes"
fi

if [[ "$(arg_value fresh "$fresh")" == true && -z "$(arg_value database_path '')" ]]; then
    say "new survey: the set's current map (if any) goes to map_sets/.old/"
else
    say "extending the existing map"
fi
say "odometry: $odom"
say "launch: ${cmd[*]}"
say "stop with Ctrl+C and wait for 'Saving database/long-term memory...done!'"
# exec: Ctrl+C goes straight to the launch, which saves the database.
exec "${cmd[@]}"
