#!/usr/bin/env bash
# Set up a fresh clone of this repository as a ROS workspace that runs.
#
#   ~/HCR_ws/src/HCR2026_MilkDragon/code/setup.sh [main|arm] [options]
#
# The repository must sit in <workspace>/src/. Then, in <workspace>:
#   start.sh, start_mapping.sh, start_arm.sh,
#   set_ros_domain_10.bash                           links into the repository
#   map_sets/, models/                               created if missing
# and a report of what is still missing. Options add the slower steps.
# README.md#setup-and-run (the laptop) and code/arm_station/README.md (the arm Jetson).

usage() {
    cat <<'EOF'
Usage: setup.sh [main|arm] [options]

  main   the laptop: the whole robot but the arms (default off a Jetson)
  arm    the arm Jetson: arm_station only (default on a Jetson)

With no option it only checks the layout, makes the links and folders in
the workspace and reports what is missing. Nothing needs sudo then.

Options:
  --deps     apt packages and rosdep (sudo)
  --python   main: the workspace venv (wheel SDK, voice, gaze, PyTorch,
             YOLO) and the voice and gaze models;
             arm: ~/venvs/lerobot with CUDA PyTorch and the team's LeRobot
             fork (https://github.com/Shad0wSAMA/lerobot)
  --link     the Ethernet cable, clock, udev rules (scripts/setup_link.sh, sudo)
  --build    colcon build of what this machine runs
  --all      all of the above
  -h, --help this help

Examples:
  ./setup.sh                 # links, folders, report
  ./setup.sh --all           # a new laptop, from nothing to running
  ./setup.sh arm --python    # the LeRobot venv on the arm Jetson
EOF
}

say()  { printf '\033[1;36m[setup]\033[0m %s\n' "$*"; }
ok()   { printf '  \033[1;32mok\033[0m       %s\n' "$*"; }
miss() { printf '  \033[1;33mmissing\033[0m  %s\n' "$*"; missing=$((missing + 1)); }
warn() { printf '\033[1;33m[setup] warning:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m[setup] error:\033[0m %s\n' "$*" >&2; exit 1; }

REPO="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
CHECKOUT="$(dirname "$REPO")"
REPO_NAME="$(basename "$CHECKOUT")/code"
ROS_SETUP=/opt/ros/jazzy/setup.bash
LEROBOT_FORK=https://github.com/Shad0wSAMA/lerobot.git
LEROBOT_DIR="$HOME/lerobot"
LEROBOT_VENV="$HOME/venvs/lerobot"

if [[ -f /etc/nv_tegra_release ]]; then role=arm; else role=main; fi
deps=false python=false link=false build=false
for arg in "$@"; do
    case "$arg" in
        main|arm) role="$arg" ;;
        --deps) deps=true ;;
        --python) python=true ;;
        --link) link=true ;;
        --build) build=true ;;
        --all) deps=true python=true link=true build=true ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; die "unknown argument: $arg" ;;
    esac
done
[[ $EUID -ne 0 ]] || die "run it as the normal user; it uses sudo where needed"

# --- Layout: <workspace>/src/<this repository> --------------------------------
[[ "$(basename "$(dirname "$CHECKOUT")")" == src ]] || die "$CHECKOUT is not in a folder named src.
  Clone it as <workspace>/src/HCR2026_MilkDragon, for example:
    mkdir -p ~/HCR_ws/src
    git clone -b main https://github.com/Ivanlu77/HCR2026_MilkDragon.git \\
        ~/HCR_ws/src/HCR2026_MilkDragon"
WS="$(cd "$REPO/../../.." && pwd)"
say "workspace $WS, role $role ($([[ $role == main ]] && echo laptop || echo arm Jetson))"

# --- Links in the workspace ---------------------------------------------------
# Links, not copies: the scripts find the repository from their real path,
# and a git pull updates them.
link_in_ws() {
    local name="$1" target="src/$REPO_NAME/$2" path="$WS/$1"
    if [[ -L "$path" && "$(readlink "$path")" == "$target" ]]; then
        return
    fi
    if [[ -e "$path" || -L "$path" ]]; then
        mv "$path" "$path.bak.$(date +%Y%m%d_%H%M%S)"
        warn "$path was there: moved aside as $path.bak.*"
    fi
    ln -s "$target" "$path"
    say "$name -> $target"
}
link_in_ws start.sh scripts/start.sh
link_in_ws start_mapping.sh scripts/start_mapping.sh
link_in_ws start_arm.sh scripts/start_arm.sh
link_in_ws set_ros_domain_10.bash set_ros_domain_10.bash
mkdir -p "$WS/map_sets" "$WS/models"

# --- System packages ----------------------------------------------------------
MAIN_APT=(git python3.12-venv python3-pip python3-colcon-common-extensions
    python3-rosdep python3-numpy python3-opencv python3-pil gnome-terminal
    ffmpeg libportaudio2 ros-jazzy-depthai-ros-v3 ros-jazzy-rtabmap-ros
    ros-jazzy-imu-filter-madgwick ros-jazzy-robot-localization
    ros-jazzy-navigation2 ros-jazzy-nav2-bringup ros-jazzy-twist-mux
    ros-jazzy-robot-state-publisher ros-jazzy-xacro
    ros-jazzy-teleop-twist-keyboard ros-jazzy-cv-bridge ros-jazzy-rviz2)
ARM_APT=(git python3-venv python3-pip python3-colcon-common-extensions
    python3-rosdep python3-zmq python3-opencv python3-yaml python3-numpy)

if $deps; then
    [[ -f "$ROS_SETUP" ]] || die "ROS 2 Jazzy is not installed: follow
  https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html first"
    if [[ $role == main ]]; then packages=("${MAIN_APT[@]}"); else packages=("${ARM_APT[@]}"); fi
    say "apt: ${#packages[@]} packages"
    sudo apt-get update -qq
    sudo apt-get install -y "${packages[@]}"
    if [[ $role == main ]]; then
        # shellcheck disable=SC1090
        source "$ROS_SETUP"
        [[ -d /etc/ros/rosdep/sources.list.d ]] || sudo rosdep init
        rosdep update
        # rosdep stops recursion at package.xml: list nested packages explicitly.
        (cd "$WS" && rosdep install --from-paths "src/$REPO_NAME" \
            "src/$REPO_NAME/xlerobot_interfaces" \
            "src/$REPO_NAME/identification" "src/$REPO_NAME/arm_station" --ignore-src \
            --rosdistro jazzy -y) || warn "rosdep could not install everything"
    fi
fi

# --- Python -------------------------------------------------------------------
setup_main_python() {
    local venv="$WS/venv" py="$WS/venv/bin/python"
    if [[ ! -x "$py" ]]; then
        say "venv: $venv (with the system packages)"
        /usr/bin/python3.12 -m venv --system-site-packages "$venv"
    fi
    touch "$venv/COLCON_IGNORE"
    "$py" -m pip install -q --upgrade pip
    say "venv: wheel servo SDK, voice, gaze"
    "$py" -m pip install -q ftservo-python-sdk==2.0.1
    # openWakeWord 0.6 needs download_models(), but its TFLite dependency
    # has no Python 3.12 wheel. This robot uses the ONNX backend only.
    "$py" -m pip install -q --no-deps openwakeword==0.6.0
    "$py" -m pip install -q requests scipy scikit-learn tqdm
    "$py" -m pip install -q -r <(sed '/^openwakeword/d' "$REPO/voice/requirements.txt")
    "$py" -m pip install -q mediapipe==1.1.1
    "$py" "$REPO/voice/download_models.py"
    "$py" "$REPO/gaze/download_models.py"
    if ! "$py" -c 'import torch' 2>/dev/null; then
        say "venv: PyTorch (CUDA build: GPU if there is one, else the CPU)"
        "$py" -m pip install -q torch==2.11.0 torchvision==0.26.0 \
            --index-url https://download.pytorch.org/whl/cu128
    fi
    # --no-deps: ultralytics would add a second OpenCV (both are cv2).
    "$py" -m pip install -q --no-deps ultralytics ultralytics-thop
    "$py" -m pip install -q matplotlib polars psutil
    [[ -f "$WS/models/yolov8n.pt" ]] || (cd "$WS/models" &&
        "$py" -c "from ultralytics import YOLO; YOLO('yolov8n.pt')")
}

setup_arm_python() {
    local py="$LEROBOT_VENV/bin/python"
    if [[ ! -x "$py" ]]; then
        say "venv: $LEROBOT_VENV"
        mkdir -p "$(dirname "$LEROBOT_VENV")"
        python3 -m venv "$LEROBOT_VENV"
    fi
    "$py" -m pip install -q --upgrade pip
    if ! "$py" -c 'import torch, sys; sys.exit(not torch.cuda.is_available())' 2>/dev/null; then
        say "venv: CUDA 13 PyTorch (JetPack 7)"
        "$py" -m pip install -q torch torchvision \
            --index-url https://download.pytorch.org/whl/cu130
    fi
    if [[ ! -d "$LEROBOT_DIR/.git" ]]; then
        say "LeRobot: cloning the fork into $LEROBOT_DIR"
        git clone "$LEROBOT_FORK" "$LEROBOT_DIR"
    fi
    say "LeRobot: pip install -e $LEROBOT_DIR, keeping the CUDA PyTorch"
    "$py" -m pip install -q -e "$LEROBOT_DIR[feetech,smolvla]" \
        -c <("$py" -m pip freeze | grep -E '^torch')
}

if $python; then
    if [[ $role == main ]]; then setup_main_python; else setup_arm_python; fi
fi

# --- Ethernet cable, clock, udev rules -----------------------------------------
if $link; then
    "$REPO/scripts/setup_link.sh" "$role" || warn "setup_link.sh failed"
fi

# --- Build --------------------------------------------------------------------
if $build; then
    [[ -f "$ROS_SETUP" ]] || die "$ROS_SETUP not found: run with --deps first"
    # shellcheck disable=SC1090
    source "$ROS_SETUP"
    if [[ $role == main ]]; then
        "$WS/start.sh" --build-only || die "the build failed"
    else
        "$WS/start_arm.sh" --build-only || die "the build failed"
    fi
fi

# --- What is still missing ----------------------------------------------------
missing=0
say "check"
if [[ -f "$ROS_SETUP" ]]; then ok "ROS 2 Jazzy"; else miss "ROS 2 Jazzy (README.md#setup-and-run, 1)"; fi
if [[ -f "$WS/install/setup.bash" ]]; then ok "workspace built"; else miss "build: ./setup.sh --build"; fi
if id -nG | grep -qw dialout; then ok "user in dialout (servo boards)"; else miss "dialout group: ./setup.sh --link, then log out and in"; fi
if [[ $role == main ]]; then
    py="$WS/venv/bin/python"
    if [[ -x "$py" ]]; then ok "venv $WS/venv"; else miss "venv: ./setup.sh --python"; fi
    if [[ -x "$py" ]] && "$py" -c 'import scservo_sdk' 2>/dev/null; then ok "wheel servo SDK"; else miss "wheel servo SDK: ./setup.sh --python"; fi
    if compgen -G "$REPO/voice/models/*" >/dev/null; then ok "voice models"; else miss "voice models: ./setup.sh --python"; fi
    if [[ -f "$WS/models/yolov8n.pt" ]] || compgen -G "$WS/models/*_best.pt" >/dev/null; then ok "YOLO model in $WS/models"; else miss "YOLO model: ./setup.sh --python"; fi
    if [[ -f /etc/udev/rules.d/80-mlkdrg-oak.rules ]]; then ok "udev rules"; else miss "udev rules (OAK-D, floor mouse): ./setup.sh --link"; fi
    if compgen -G "$WS/map_sets/*/map.db" >/dev/null; then
        ok "maps: $(cd "$WS/map_sets" && ls -d -- */ | tr -d / | tr '\n' ' ')"
    else
        miss "maps (not in git): copy a map set into $WS/map_sets/<name>/ (map.db, waypoints.yaml), or build one (code/README.md#navigation-and-calibration)"
    fi
    if [[ -f "$WS/.env" ]]; then ok "$WS/.env (API keys)"; else miss "$WS/.env with GEMINI_API_KEY=... (optional: without it, keyword rules only)"; fi
else
    py="$LEROBOT_VENV/bin/python"
    if [[ -x "$py" ]] && "$py" -c 'import torch, sys; sys.exit(not torch.cuda.is_available())' 2>/dev/null; then
        ok "CUDA PyTorch in $LEROBOT_VENV"
    else
        miss "CUDA PyTorch in $LEROBOT_VENV: ./setup.sh arm --python"
    fi
    if [[ -x "$py" ]] && "$py" -c 'import lerobot.robots.so_follower.gripper_trigger' 2>/dev/null; then
        ok "LeRobot fork (threshold gripper)"
    else
        miss "the LeRobot fork: ./setup.sh arm --python"
    fi
    for model in light bin box; do
        if [[ -f "$REPO/checkpoints/$model/config.json" ]]; then ok "model $model"; else miss "model $model (not in git): copy its pretrained_model folder to $REPO/checkpoints/$model"; fi
    done
    for side in left right; do
        f="$REPO/extra_dependnecies/calibration/robots/so_follower/follower_arm_$side.json"
        if [[ -f "$f" ]]; then ok "calibration $side"; else miss "calibration $side: $f"; fi
    done
    if [[ -f "$HOME/.ros/arm_station_stow.yaml" ]]; then ok "stow pose"; else miss "stow pose: ros2 run arm_station teach_stow (code/arm_station/README.md)"; fi
fi
if ip -4 -o addr show | grep -q ' 192\.168\.50\.'; then ok "Ethernet cable address"; else miss "cable address 192.168.50.x: plug in the Ethernet cable (and its USB adapter), or set it up with ./setup.sh --link"; fi

if (( missing )); then
    say "$missing missing (above)"
else
    say "ready: $([[ $role == main ]] && echo "$WS/start.sh" || echo "$WS/start_arm.sh")"
fi
