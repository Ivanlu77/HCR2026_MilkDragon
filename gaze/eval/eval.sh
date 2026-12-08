#!/usr/bin/env bash
# One entry point for the gaze trials. Run from anywhere:
#
#   gaze/eval/eval.sh check                          gaze OAK-D plugged in, models, gaze.py answering
#   gaze/eval/eval.sh start [gaze.py args]           terminal 1: gaze.py with the robot's settings; page at :8080
#   gaze/eval/eval.sh trials <person> [condition] [run_trials args]   terminal 2: one session (default natural)
#   gaze/eval/eval.sh status                         sessions recorded
#   gaze/eval/eval.sh score [session dirs]           score every session (or those given)
#
# Python: $PY, else the workspace venv (~/HCR_ws/venv), else python3.
set -euo pipefail

EVAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$EVAL_DIR/../.." && pwd)"
if [[ -z "${PY:-}" ]]; then
    if [[ -x "$HOME/HCR_ws/venv/bin/python3" ]]; then PY="$HOME/HCR_ws/venv/bin/python3"; else PY=python3; fi
fi
URL="${GAZE_URL:-http://127.0.0.1:8080}"
# The gaze OAK-D's serial, as on the robot (mlkdrg_control/oak_devices.py).
GAZE_OAK="$(sed -n "s/^GAZE_OAK = '\(.*\)'/\1/p" "$REPO_DIR/mlkdrg_control/oak_devices.py")"
cd "$REPO_DIR"

check() {
    echo "repo:   $REPO_DIR ($(git rev-parse --abbrev-ref HEAD) @ $(git rev-parse --short HEAD))"
    echo "python: $PY"
    [[ -f gaze/models/face_landmarker.task ]] && echo "models: ok" \
        || echo "models: MISSING -> (cd gaze && $PY download_models.py)"
    echo "OAK-Ds on USB: $(lsusb | grep -c 03e7) (the gaze one is $GAZE_OAK)"
    if curl -s -m 1 "$URL/pose" | grep -q '"session": *"running"'; then
        echo "gaze.py: running at $URL"
    else
        echo "gaze.py: not answering at $URL -> start it in another terminal: gaze/eval/eval.sh start"
    fi
    if pgrep -af "gaze_node|gaze.py --on-demand" >/dev/null; then
        echo "WARNING: the robot's gaze_node holds the gaze camera; stop it, or run trials with"
        echo "         GAZE_URL=http://127.0.0.1:8091 and --session"
    fi
}

cmd="${1:-}"; shift || true
case "$cmd" in
    check)  check ;;
    start)
        cd gaze
        echo "gaze.py with the robot's settings (2 faces, 10 fps, gaze OAK-D). Check the page: http://127.0.0.1:8080"
        exec "$PY" gaze.py --faces 2 --fps 10 --device "$GAZE_OAK" "$@" ;;
    trials)
        [[ $# -ge 1 ]] || { echo "usage: $0 trials <person> [condition] [run_trials args]"; exit 2; }
        person="$1"; shift
        condition="natural"
        if [[ $# -ge 1 && "$1" != --* ]]; then condition="$1"; shift; fi
        "$PY" gaze/eval/run_trials.py --person "$person" --condition "$condition" --url "$URL" "$@" ;;
    status)
        for d in "$EVAL_DIR"/data/*/; do
            [[ -f "$d/session.json" ]] || continue
            "$PY" -c "import json,sys; s=json.load(open(sys.argv[1])); print(f\"{s['person']:6s} {s['condition']:12s} {s.get('n_trials',0):3d} trials  {s['started']}\")" "$d/session.json"
        done ;;
    score)  "$PY" gaze/eval/score_trials.py "$@" ;;
    *)      sed -n '2,9p' "$0"; exit 2 ;;
esac
