"""Shared helpers for the VAD + ASR evaluation: paths, text normalisation, edit distance, provenance."""
import hashlib
import json
import platform
import re
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

EVAL_DIR = Path(__file__).resolve().parent
VOICE_DIR = EVAL_DIR.parent
REPO_DIR = VOICE_DIR.parent
DATA_DIR = EVAL_DIR / "data"          # audio, kept in git
SETS_DIR = EVAL_DIR / "sets"          # manifests and reference texts, in git
RESULTS_DIR = EVAL_DIR / "results"    # per-run outputs, in git

# The robot's own code is imported, so what is measured is what runs on the robot.
for p in (VOICE_DIR, REPO_DIR / "mlkdrg_control"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

_NUMBERS = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five",
            "6": "six", "7": "seven", "8": "eight", "9": "nine", "10": "ten"}
_SPELLING = {"ok": "okay", "o.k.": "okay", "mm": "", "um": "", "uh": "", "hmm": ""}
# Contractions written out, so "I'm finished" and "I am finished" score the same.
_CONTRACTIONS = {"i'm": "i am", "i'll": "i will", "i've": "i have", "i'd": "i would", "it's": "it is",
                 "that's": "that is", "what's": "what is", "there's": "there is", "let's": "let us",
                 "don't": "do not", "doesn't": "does not", "can't": "cannot", "won't": "will not",
                 "isn't": "is not", "we're": "we are", "you're": "you are", "they're": "they are",
                 "we'll": "we will", "you'll": "you will"}


def normalize(text):
    """Lower case, no punctuation, digits as words, fillers dropped: what WER is computed on."""
    text = (text or "").lower().replace("’", "'")
    words = []
    for w in re.findall(r"[a-z0-9']+(?:\.[a-z]\.)?", text):
        w = w.strip("'")
        if w in _CONTRACTIONS:
            words += _CONTRACTIONS[w].split()
            continue
        w = _SPELLING.get(w, w)
        w = _NUMBERS.get(w, w)
        if w:
            words.append(w)
    return words


def edit_distance(ref, hyp):
    """Levenshtein distance between two sequences, and its (sub, del, ins) split."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, sub, dele, ins = n, m, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            sub += ref[i - 1] != hyp[j - 1]
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            dele, i = dele + 1, i - 1
        else:
            ins, j = ins + 1, j - 1
    return int(d[n, m]), sub, dele, ins


def read_wav(path):
    with wave.open(str(path)) as w:
        assert w.getnchannels() == 1 and w.getsampwidth() == 2, f"{path}: want 16-bit mono"
        rate = w.getframerate()
        samples = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    return samples, rate


def sha256(path, limit=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:limit] if limit else h.hexdigest()


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def git(*args):
    try:
        return subprocess.run(["git", "-C", str(REPO_DIR), *args], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def provenance():
    """Everything needed to say which code, models and machine produced a result."""
    import sherpa_onnx
    try:
        from importlib.metadata import version
        sherpa_version = version("sherpa-onnx")
    except Exception:  # noqa: BLE001
        sherpa_version = getattr(sherpa_onnx, "__version__", None)
    cpu = None
    try:
        cpu = next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name"))
    except Exception:  # noqa: BLE001
        cpu = platform.processor()
    models = VOICE_DIR / "models"
    asr = models / "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--", "voice", "mlkdrg_control/task_parser.py")),
        "python": sys.version.split()[0],
        "sherpa_onnx": sherpa_version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": cpu,
        "models_sha256_16": {
            "silero_vad.onnx": sha256(models / "silero_vad.onnx", 16),
            "encoder.int8.onnx": sha256(asr / "encoder.int8.onnx", 16),
            "decoder.int8.onnx": sha256(asr / "decoder.int8.onnx", 16),
            "joiner.int8.onnx": sha256(asr / "joiner.int8.onnx", 16),
        },
    }
