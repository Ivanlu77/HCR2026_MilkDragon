#!/usr/bin/env bash
# One entry point for the voice evaluation (Silero VAD + Parakeet). Run from anywhere:
#
#   voice/eval/eval.sh check                         models, mic, who holds the reSpeaker
#   voice/eval/eval.sh record <speaker> <condition>  record the scripted prompts (e.g. s1 quiet_1m)
#   voice/eval/eval.sh status                        how many takes per speaker / condition
#   voice/eval/eval.sh run <set> [run_eval args]     evaluate a set, then score it
#   voice/eval/eval.sh score <results dir> [--include-unverified]
#
# Python: $PY, else the workspace venv (~/HCR_ws/venv), else python3.
set -euo pipefail

EVAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$EVAL_DIR/../.." && pwd)"
if [[ -z "${PY:-}" ]]; then
    if [[ -x "$HOME/HCR_ws/venv/bin/python3" ]]; then PY="$HOME/HCR_ws/venv/bin/python3"; else PY=python3; fi
fi
cd "$REPO_DIR"

check() {
    echo "repo:   $REPO_DIR ($(git rev-parse --abbrev-ref HEAD) @ $(git rev-parse --short HEAD))"
    echo "python: $PY"
    local models="$REPO_DIR/voice/models"
    if [[ -f "$models/silero_vad.onnx" && -f "$models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8/encoder.int8.onnx" ]]; then
        echo "models: ok"
    else
        echo "models: MISSING -> $PY voice/download_models.py  (or link voice/models to a checkout that has them)"
        return 1
    fi
    "$PY" -c "import sounddevice as sd; [print('mic:   ', i, d['name']) for i, d in enumerate(sd.query_devices()) if 'respeaker' in d['name'].lower() and d['max_input_channels']]" \
        || echo "mic:    sounddevice failed"
    if pgrep -af "sound_localization/server.py|voice_node" >/dev/null; then
        echo "WARNING: these hold the reSpeaker; stop them before recording:"
        pgrep -af "sound_localization/server.py|voice_node" | sed 's/^/   /'
    fi
}

status() {
    local m="$EVAL_DIR/sets/scripted/manifest.jsonl"
    [[ -f "$m" ]] || { echo "nothing recorded yet"; return; }
    "$PY" - "$m" <<'EOF'
import json, sys, collections
c = collections.Counter()
for line in open(sys.argv[1]):
    if line.strip():
        r = json.loads(line); c[(r["speaker"], r["condition"])] += 1
for (s, cond), n in sorted(c.items()):
    print(f"{s:8s} {cond:12s} {n:4d} takes")
print(f"total {sum(c.values())}")
EOF
}

cmd="${1:-}"; shift || true
case "$cmd" in
    check)  check ;;
    record)
        [[ $# -ge 2 ]] || { echo "usage: $0 record <speaker> <condition> [record_testset args]"; exit 2; }
        check >/dev/null || { check; exit 1; }
        speaker="$1" condition="$2"; shift 2
        "$PY" voice/eval/record_testset.py --speaker "$speaker" --condition "$condition" "$@" ;;
    status) status ;;
    run)
        [[ $# -ge 1 ]] || { echo "usage: $0 run <set> [run_eval args]"; exit 2; }
        set_name="$1"; shift
        "$PY" voice/eval/run_eval.py --set "$set_name" "$@"
        latest="$(ls -d "$EVAL_DIR/results/${set_name}_"* | sort | tail -1)"
        "$PY" voice/eval/score.py "$latest" ;;
    score)  "$PY" voice/eval/score.py "$@" ;;
    *)      sed -n '2,10p' "$0"; exit 2 ;;
esac
