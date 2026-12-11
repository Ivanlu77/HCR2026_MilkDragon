#!/usr/bin/env bash
# Combine the reviewed ZX1 purple-bottle dataset with new capture GUI photos.
set -e
YOLO_REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
YOLO_WORKSPACE="$(cd -- "$YOLO_REPO/../../.." && pwd)"
YOLO_PYTHON="$YOLO_WORKSPACE/venv/bin/python"
YOLO_DATA="$YOLO_WORKSPACE/datasets/zx1_purple/data.yaml"
if [[ ! -x "$YOLO_PYTHON" || ! -f "$YOLO_DATA" ]]; then
    printf '%s\n' 'Missing workspace venv or datasets/zx1_purple/data.yaml' >&2
    exit 1
fi
exec "$YOLO_PYTHON" \
    "$YOLO_REPO/identification/object_locator/training/finetune.py" \
    "$YOLO_WORKSPACE/photos" --labeled-dataset "$YOLO_DATA" \
    --work "$YOLO_WORKSPACE/finetune" "$@"
