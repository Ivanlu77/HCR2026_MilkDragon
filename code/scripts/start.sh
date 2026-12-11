#!/usr/bin/env bash
# One command to start the robot: source ROS, rebuild when needed, check the
# hardware, launch, and open the debug console.
# Details of every launch argument: README.md#setup-and-run

usage() {
    cat <<'EOF'
Usage: start.sh [mode] [options] [launch arguments name:=value ...]

With no arguments this starts the whole robot: navigation in a second
terminal, the Task Manager, voice, and the motors enabled.

Modes (default: full):
  full     Whole robot: navigation + Task Manager + voice, motors enabled
           (base:=false cmd_vel_topic:=/cmd_vel_turn)
  nomap    Task Manager and base only: wake, turn, listen. Needs no map.
           Motors and voice are off unless --hw / --voice is given.
  sim      Simulated navigation and arm, to rehearse the task flows
           (nav:=sim arm:=sim). Motors and voice are off unless asked for.

Options:
  --hw          Enable the motors (enable_hardware:=true wheel_ids:=[7,8,9])
  --dry         Do not write to the motors
  --voice       Start the voice node (voice:=true speaker:=default)
  --no-voice    Do not start the voice node
  --gaze        Keep the gaze OAK-D open all the time (gaze_always:=true),
                for a live picture of the face and the gaze. Without it the
                gaze camera opens only after "Hey Nailong"
  --no-gaze     Do not start gaze at all ("Hey Nailong" then asks for words)
  --viz         Also open the RTAB-Map and RViz windows at start
                (default: none; open them from the console's switches)
  --lan         Let other computers on the local network open the console
                (console_host:=0.0.0.0). The page has no password: anyone on
                the network can then drive the robot.
  --build       Force a rebuild
  --no-build    Skip the build check
  --build-only  Build what needs it, then exit without starting
  --no-browser  Do not open the debug console page
  -n            Print the commands without running them
  -h, --help    Show this help

Any other name:=value is passed to task_manager.launch.py unchanged and
overrides the defaults above. Examples:
  start.sh
  start.sh --dry --no-voice
  start.sh nomap --hw --voice "pause_after:=['turn_to_user']"
  start.sh sim "pause_after:=['all']"
  start.sh --lan             (console reachable at http://<robot IP>:8090)
  start.sh llm:=deepseek
  start.sh arm:=sim          (no arm: its steps succeed without moving)
  start.sh arm:=remote       (the arms on the Jetson over Ethernet, code/arm_station/README.md;
                              the default on a laptop / PC)
  start.sh arm:=local        (arms and policy on this Jetson, config/arm_local.yaml;
                              the default on a Jetson)
  start.sh arm:=real         (start nothing for the arm)
  start.sh map:=2            (map set 2; see config/map_sets.yaml)
  start.sh odom:=wheel_gyro  (odometry sources; default: mouse position + IMU heading)
  start.sh turn_heading:=phone (turns corrected by the phone; default: the BNO08x IMU)

API keys (GEMINI_API_KEY, ...) can be kept in a .env file in the workspace
root; this script loads it.
EOF
}

say()  { printf '\033[1;36m[start]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[start] warning:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m[start] error:\033[0m %s\n' "$*" >&2; exit 1; }

REPO="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
WS="$(cd "$REPO/../../.." && pwd)"
ROS_SETUP=/opt/ros/jazzy/setup.bash
WHEEL_PORT=/dev/serial/by-id/usb-1a86_USB_Single_Serial_58CD176774-if00
WHEEL_IDS='[7,8,9]'

mode=full hw="" voice="" build=auto build_only=false browser=true dry_run=false lan=false
gaze=auto      # auto: with the voice node, camera on "Hey Nailong" only
viz=false
extra=()
for arg in "$@"; do
    case "$arg" in
        full|nomap|sim) mode="$arg" ;;
        --hw) hw=true ;;
        --dry) hw=false ;;
        --voice) voice=true ;;
        --no-voice) voice=false ;;
        --gaze) gaze=always ;;
        --no-gaze) gaze=false ;;
        --lan) lan=true ;;
        --viz) viz=true ;;
        --build) build=force ;;
        --no-build) build=skip ;;
        --build-only) build_only=true ;;
        --no-browser) browser=false ;;
        -n) dry_run=true ;;
        -h|--help) usage; exit 0 ;;
        *:=*) extra+=("$arg") ;;
        *) usage >&2; die "unknown argument: $arg" ;;
    esac
done

# Only the whole-robot mode enables the motors and voice by default.
if [[ "$mode" == full ]]; then mode_default=true; else mode_default=false; fi
hw="${hw:-$mode_default}"
voice="${voice:-$mode_default}"

# Value of a name:=value argument given by the user, or the default.
arg_value() {
    local name="$1" item value="$2"
    for item in "${extra[@]}"; do
        [[ "$item" == "$name":=* ]] && value="${item#*:=}"
    done
    printf '%s' "$value"
}

# --- Environment ----------------------------------------------------------
# The build and the nodes use the system Python; the launch files give the
# venv Python to the nodes that need it.
if [[ -n "${VIRTUAL_ENV:-}" ]]; then
    PATH="${PATH//$VIRTUAL_ENV\/bin:/}"
    unset VIRTUAL_ENV
fi
[[ -f "$ROS_SETUP" ]] || die "$ROS_SETUP not found"
# shellcheck disable=SC1090
source "$ROS_SETUP"
# Domain 10, DDS on this machine and the cable to the arm Jetson only.
# shellcheck disable=SC1091
source "$REPO/scripts/ros_env.sh"

for env_file in "$WS/.env" "$REPO/.env"; do
    if [[ -f "$env_file" ]]; then
        set -a
        # shellcheck disable=SC1090
        source "$env_file"
        set +a
        say "loaded $env_file"
    fi
done

# --- Build ----------------------------------------------------------------
stamp="$WS/build/.start_sh_stamp"
build_cmd=(colcon build --symlink-install
    --base-paths src src/HCR2026_MilkDragon/code/xlerobot_interfaces
        src/HCR2026_MilkDragon/code/identification
        src/HCR2026_MilkDragon/code/arm_station
    --packages-select xlerobot_interfaces object_locator_interfaces
        object_locator mlkdrg_control arm_station
    --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3)

needs_build() {
    [[ -f "$WS/install/setup.bash" && -f "$stamp" ]] || return 0
    # Python sources are symlinked; only these need a rebuild.
    [[ -n "$(cd "$REPO" && find setup.py setup.cfg package.xml \
        xlerobot_interfaces identification/object_locator_interfaces \
        identification/object_locator/setup.py identification/models \
        launch config resource scripts/teleop_terminal.sh \
        arm_station/setup.py arm_station/launch arm_station/commands \
        -newer "$stamp" -print -quit 2>/dev/null)" ]]
}

if [[ "$build" == force ]] || { [[ "$build" == auto ]] && needs_build; }; then
    say "build: ${build_cmd[*]}"
    if ! $dry_run; then
        (cd "$WS" && "${build_cmd[@]}") || die "build failed"
        touch "$stamp"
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

# --- Launch arguments -------------------------------------------------------
tm_args=() nav_args=()
case "$mode" in
    sim)  tm_args+=(nav:=sim arm:=sim) ;;
    full) tm_args+=(base:=false cmd_vel_topic:=/cmd_vel_turn) ;;
esac
# The robot runs without the viewer windows; the console opens them.
nav_args+=("rtabmap_viz:=$viz" "nav_rviz:=$viz")
if $hw; then
    hw_args=(enable_hardware:=true "wheel_ids:=$WHEEL_IDS")
    if [[ "$mode" == full ]]; then nav_args+=("${hw_args[@]}"); else tm_args+=("${hw_args[@]}"); fi
fi
$voice && tm_args+=(voice:=true speaker:=default)
case "$gaze" in
    always) tm_args+=(gaze:=true gaze_always:=true)
            $voice || warn "--gaze without the voice node: a live picture only, nothing asks gaze where the user looked" ;;
    false)  tm_args+=(gaze:=false) ;;
    auto)   tm_args+=("gaze:=$voice") ;;
esac
$lan && tm_args+=(console_host:=0.0.0.0)
# The arms: on this Jetson (local), or on the Jetson over the cable when this
# is the laptop (remote). arm:= on the command line overrides it.
if [[ -e /etc/nv_tegra_release ]]; then default_arm=local; else default_arm=remote; fi
arm="$(arg_value arm "$default_arm")"
[[ "$mode" == sim ]] && arm="$(arg_value arm sim)"
[[ "$mode" == sim ]] || tm_args+=("arm:=$arm")
tm_args+=("${extra[@]}")
# Navigation must load the same map set as the tasks' waypoints, and it
# runs the base, so the odometry choices are its arguments.
for item in "${extra[@]}"; do
    case "$item" in
        map:=*|odom:=*|ekf_config:=*|mouse_device:=*|second_mouse_device:=*|\
        use_bno:=*|rtabmap_viz:=*|nav_rviz:=*)
            nav_args+=("$item") ;;
        # Turns corrected by the BNO08x board need its node with the base.
        turn_heading:=bno)
            nav_args+=(use_bno:=true) ;;
    esac
done

tm_cmd=(ros2 launch mlkdrg_control task_manager.launch.py "${tm_args[@]}")
nav_cmd=(ros2 launch mlkdrg_control navigation.launch.py "${nav_args[@]}")

# --- Preflight --------------------------------------------------------------
if ! $dry_run && pgrep -f 'lib/mlkdrg_control/task_manager' >/dev/null; then
    die "the Task Manager is already running. Press Ctrl+C in its terminal (or: pkill -INT -f 'ros2 launch mlkdrg_control')"
fi

if [[ "$(arg_value enable_hardware "$hw")" == true ]]; then
    port="$(arg_value port "$WHEEL_PORT")"
    if [[ ! -e "$port" ]]; then
        $dry_run || die "wheel servo port not found: $port (use --dry to start without motors)"
    elif [[ ! -w "$port" ]]; then
        warn "no write permission on $port"
    fi
    warn "MOTORS ENABLED: the wheels will move. Keep the area around the robot clear."
else
    say "dry run: no motor writes"
fi

if [[ "$(arg_value voice "$voice")" == true ]]; then
    # Default: the provider whose key is set (DeepSeek, else Gemini), as
    # task_manager.launch.py chooses.
    default_llm=gemini
    [[ -n "${DEEPSEEK_API_KEY:-}" ]] && default_llm=deepseek
    llm="$(arg_value llm "$default_llm")"
    key_name="${llm^^}_API_KEY"
    [[ -n "${!key_name:-}" ]] || warn "$key_name is not set; voice commands use keyword rules only"
    if ! lsusb 2>/dev/null | grep -qiE 'respeaker|xvf|2886:'; then
        warn "reSpeaker microphone not detected"
    fi
fi

if [[ "$arm" == remote ]]; then
    arm_host="$(arg_value arm_host 192.168.50.2)"
    if [[ -z "${MLKDRG_LINK_ADDRESS:-}" ]]; then
        warn "no address on the cable to the arm Jetson (192.168.50.x): plug it in, or run scripts/setup_link.sh main once. The arm will not be reachable."
    elif ! ping -c 1 -W 1 "$arm_host" >/dev/null 2>&1; then
        warn "the arm Jetson ($arm_host) does not answer ping: is it on? The robot starts anyway; the arm steps wait for it."
    else
        say "arm Jetson $arm_host answers on the cable ($MLKDRG_LINK_ADDRESS)"
    fi
fi

console="$(arg_value console true)"
console_port="$(arg_value console_port 8090)"
console_url="http://127.0.0.1:$console_port"

if $dry_run; then
    [[ "$mode" == full ]] && printf '%q ' "${nav_cmd[@]}" && echo
    printf '%q ' "${tm_cmd[@]}" && echo
    exit 0
fi

# --- Run --------------------------------------------------------------------
nav_pid_file="" browser_pid=""
cleanup() {
    [[ -n "$browser_pid" ]] && kill "$browser_pid" 2>/dev/null
    if [[ -n "$nav_pid_file" && -s "$nav_pid_file" ]]; then
        say "stopping navigation"
        kill -INT "$(cat "$nav_pid_file")" 2>/dev/null
        rm -f "$nav_pid_file"
    fi
}
trap cleanup EXIT
trap : INT

if [[ "$mode" == full ]]; then
    nav_pid_file="$(mktemp --suffix=.nav.pid)"
    # A background job of this script starts with Ctrl+C (SIGINT) ignored, and so would
    # every node of the launch: cleanup's kill -INT would leave them all running, and the
    # next start.sh would run a second navigation beside them. Give them SIGINT back.
    nav_line="echo \$\$ > $(printf '%q' "$nav_pid_file"); exec env --default-signal=INT $(printf '%q ' "${nav_cmd[@]}")"
    say "navigation: ${nav_cmd[*]}"
    if [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]] && command -v gnome-terminal >/dev/null; then
        gnome-terminal --title="navigation" -- bash -c "$nav_line"
    else
        nav_log="$WS/log/navigation_$(date +%F_%H-%M-%S).log"
        # Job control on for this one job: without it bash starts background
        # jobs with SIGINT ignored, every node inherits that, and neither
        # Ctrl+C nor cleanup's kill -INT could stop navigation.
        set -m
        bash -c "$nav_line" >"$nav_log" 2>&1 &
        set +m
        say "no graphical terminal; navigation runs in the background, log: $nav_log"
    fi
fi

if [[ "$console" == true ]]; then
    say "debug console: $console_url"
    console_host="$(arg_value console_host "$($lan && echo 0.0.0.0 || echo 127.0.0.1)")"
    if [[ "$console_host" == 0.0.0.0 ]]; then
        for address in $(hostname -I 2>/dev/null); do
            [[ "$address" == *:* ]] || say "  from other computers: http://$address:$console_port"
        done
        warn "the console is open to the local network and has no password: anyone on it can drive the robot"
    fi
    if $browser && [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]] && command -v xdg-open >/dev/null; then
        (
            for _ in $(seq 60); do
                if (exec 3<>"/dev/tcp/127.0.0.1/$console_port") 2>/dev/null; then
                    xdg-open "$console_url" >/dev/null 2>&1
                    break
                fi
                sleep 0.5
            done
        ) &
        browser_pid=$!
    fi
fi

say "launch: ${tm_cmd[*]}"
say "stop with Ctrl+C"
"${tm_cmd[@]}"
