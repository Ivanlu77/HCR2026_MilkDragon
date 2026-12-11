#!/usr/bin/env bash
# Forward the OAK-D from Windows (usbipd-win) into WSL, then start gaze.py. Usage: ./run.sh [gaze.py args]
set -u
cd "$(dirname "$0")"
USBIPD="/mnt/c/Program Files/usbipd-win/usbipd.exe"
export DEPTHAI_SEARCH_TIMEOUT=60000 DEPTHAI_CONNECT_TIMEOUT=60000 DEPTHAI_BOOTUP_TIMEOUT=60000 DEPTHAI_WATCHDOG_INITIAL_DELAY=60000
source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate oakd

cleanup() { trap - EXIT INT TERM; pkill -f usbip-auto-attach 2>/dev/null; kill 0 2>/dev/null; }
trap cleanup EXIT INT TERM

# The camera shows up as 03e7:2485 before DepthAI boots it and 03e7:f63b after, each on its own bus id.
# Keep one attach loop per bus id, started as soon as that id appears.
watch_usb() {
    declare -A started
    while true; do
        while read -r busid vidpid; do
            if [[ $vidpid == 03e7:2485 || $vidpid == 03e7:f63b ]] && [[ -z ${started[$busid]:-} ]]; then
                started[$busid]=1
                "$USBIPD" attach --wsl --busid "$busid" --auto-attach >/dev/null 2>&1 &
            fi
        done < <("$USBIPD" list 2>/dev/null | tr -d '\r' | awk '/^[0-9]+-[0-9.]+ /{print $1, $2}')
        sleep 1
    done
}
# Only one copy can hold the camera: stop an earlier run (and its attach loops) first.
if pgrep -f "^python gaze\.py" >/dev/null; then
    echo "stopping the gaze.py that is already running"
    pkill -f "^python gaze\.py"; pkill -f usbip-auto-attach; pkill -f "usbipd.exe attach"
    sleep 2
fi
if ! "$USBIPD" list 2>/dev/null | tr -d '\r' | grep -E "03e7:(2485|f63b)" | grep -qE "Shared|Attached"; then
    echo "OAK-D not shared with WSL. Once, in an administrator PowerShell:"
    echo "  usbipd bind --busid <BUSID>   (see: usbipd list)"
    echo "  usbipd policy add --effect Allow --operation AutoBind --hardware-id 03e7:f63b"
fi

watch_usb &

SCRIPT=${SCRIPT:-gaze.py}  # SCRIPT=other.py ./run.sh runs another script with the camera attached
if [[ $SCRIPT == gaze.py ]]; then
    python field.py field.json | head -12
    echo
    echo "open http://localhost:8080"
fi
# Track two faces by default: whoever runs the test is often in view too; the one on the person's spot is used.
[[ $SCRIPT == gaze.py && $# -eq 0 ]] && set -- --faces 2
python "$SCRIPT" "$@"
