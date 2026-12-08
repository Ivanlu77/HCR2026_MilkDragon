#!/usr/bin/env bash
# Voice + gaze together. Run from anywhere:
#
#   eval/fusion/eval.sh check                       gaze.py answering, reSpeaker free, models
#   eval/fusion/eval.sh record <person> [args]      one session (20 trials); gaze.py must be running
#   eval/fusion/eval.sh status                      sessions recorded
#   eval/fusion/eval.sh score [sessions] [--llm deepseek]
#
# gaze.py: start it in another terminal with gaze/eval/eval.sh start.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$HERE/../.." && pwd)"
if [[ -z "${PY:-}" ]]; then
    if [[ -x "$HOME/HCR_ws/venv/bin/python3" ]]; then PY="$HOME/HCR_ws/venv/bin/python3"; else PY=python3; fi
fi
export PY
cd "$REPO_DIR"
cmd="${1:-}"; shift || true
case "$cmd" in
    check)
        voice/eval/eval.sh check || true
        echo "--"
        gaze/eval/eval.sh check ;;
    record)
        [[ $# -ge 1 ]] || { echo "usage: $0 record <person> [record_fusion args]"; exit 2; }
        person="$1"; shift
        "$PY" eval/fusion/record_fusion.py --person "$person" "$@" ;;
    status)
        for d in "$HERE"/data/*/; do
            [[ -f "$d/session.json" ]] || continue
            "$PY" -c "import json,sys; s=json.load(open(sys.argv[1])); print(f\"{s['person']:6s} {s['condition']:10s} {s.get('n_trials',0):3d} trials  {s['started']}\")" "$d/session.json"
        done ;;
    score)
        # The LLM arms need its key: the workspace .env, as start.sh loads it.
        if [[ " $* " == *" --llm "* && -f "$HOME/HCR_ws/.env" ]]; then set -a; source "$HOME/HCR_ws/.env"; set +a; fi
        "$PY" eval/fusion/score_fusion.py "$@" ;;
    *)  sed -n '2,9p' "$0"; exit 2 ;;
esac
