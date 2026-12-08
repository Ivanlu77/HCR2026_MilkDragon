"""Freeze the commands the robot saved (voice/recordings/) into an evaluation set.

These clips were cut by the live Silero VAD before they were saved, so they test the
speech-to-text only: the VAD is evaluated on raw recordings (record_testset.py).

Each clip is paired with what the robot heard online (the "command" events in
~/.ros/mlkdrg_voice_logs/*.jsonl, matched by time), copied into voice/eval/data/<set>/
and listed with its sha256 in voice/eval/sets/<set>/manifest.jsonl.
A reference template sets/<set>/refs.tsv is written, pre-filled with the online text
and verified=0: listen to each clip, correct the text, set verified=1.

    python voice/eval/manifest_from_recordings.py --set existing
"""
import argparse
import csv
import glob
import json
import shutil
from datetime import datetime, timedelta
from pathlib import Path

from common import DATA_DIR, SETS_DIR, VOICE_DIR, read_wav, sha256, write_jsonl

LOG_DIR = Path.home() / ".ros" / "mlkdrg_voice_logs"


def command_events(log_dir):
    events = []
    for f in sorted(glob.glob(str(log_dir / "*.jsonl"))):
        for line in open(f):
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if e.get("event") == "command":
                events.append({"time": datetime.fromisoformat(e["time"]), "text": e.get("text", ""),
                               "state": e.get("state"), "parsed": e.get("parsed", {}),
                               "log": Path(f).name, "interaction": e.get("interaction")})
    return sorted(events, key=lambda e: e["time"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="existing")
    ap.add_argument("--recordings", type=Path, default=VOICE_DIR / "recordings")
    ap.add_argument("--log-dir", type=Path, default=LOG_DIR)
    ap.add_argument("--until", help="only clips up to this stamp (YYYYmmdd_HHMMSS), to freeze the set")
    args = ap.parse_args()

    wavs = sorted(args.recordings.glob("*.wav"))
    if args.until:
        wavs = [w for w in wavs if w.stem <= args.until]
    events = command_events(args.log_dir)
    used = set()
    out_dir = DATA_DIR / args.set
    set_dir = SETS_DIR / args.set
    out_dir.mkdir(parents=True, exist_ok=True)
    set_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for wav in wavs:
        saved = datetime.strptime(wav.stem, "%Y%m%d_%H%M%S")
        # The clip is saved right after it is transcribed; the log line follows, after the LLM if one was asked.
        match = next((i for i, e in enumerate(events) if i not in used
                      and saved - timedelta(seconds=2) <= e["time"] <= saved + timedelta(seconds=30)), None)
        e = events[match] if match is not None else None
        if match is not None:
            used.add(match)
        dest = out_dir / wav.name
        shutil.copy2(wav, dest)
        samples, rate = read_wav(dest)
        rows.append({
            "id": wav.stem, "audio": f"{args.set}/{wav.name}", "sha256": sha256(dest),
            "rate": rate, "duration_s": round(len(samples) / rate, 3),
            "segmented_by": "live_vad",   # already cut: no VAD evaluation on this set
            "online_text": e["text"] if e else None,
            "online_state": e["state"] if e else None,
            "online_parsed": (e["parsed"] or {}).get("task_type") or (e["parsed"] or {}).get("kind") if e else None,
            "log": e["log"] if e else None,
        })
    write_jsonl(set_dir / "manifest.jsonl", rows)

    refs = set_dir / "refs.tsv"
    if refs.exists():
        print(f"{refs} exists: kept (it holds hand-checked references)")
    else:
        with open(refs, "w", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(["id", "ref", "verified", "speaker", "condition", "note"])
            for r in rows:
                w.writerow([r["id"], r["online_text"] or "", 0, "", "", ""])
        print(f"wrote {refs}: correct 'ref' by listening, then set verified=1")

    matched = sum(r["online_text"] is not None for r in rows)
    total = sum(r["duration_s"] for r in rows)
    print(f"{len(rows)} clips, {total:.1f} s, {matched} paired with an online transcript -> {set_dir}/manifest.jsonl")


if __name__ == "__main__":
    main()
