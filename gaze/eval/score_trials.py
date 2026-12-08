"""Score gaze trials (run_trials.py) with the robot's own decision rule.

    python gaze/eval/score_trials.py                      # every session in gaze/eval/data/
    python gaze/eval/score_trials.py gaze/eval/data/p1_*  # some sessions

Per trial, from the cue on, gaze_fusion.dwell (what gaze_node publishes as /gaze/dwell: one region held
--dwell s without a break) gives the decision: correct, wrong region, or none within the window.
  trial accuracy        decision == region named (95 % Wilson interval), per person / region / condition
  confusion matrix      region named x region decided (or none)
  time to decision      cue -> dwell complete (includes the person's reaction and turning time)
  frame accuracy        frames from --settle s after the cue on the named region; eye / head / lost share
  flips                 changes of the reported region during the settled part of a trial
  neutral               while looking at the robot: share of frames reported as a region (via the robot),
                        and how often a dwell would already have fired there
Writes gaze/eval/results/<stamp>/{summary.md, summary.json, trials.tsv}.
"""
import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR.parent.parent / "mlkdrg_control"))
import gaze_fusion  # noqa: E402  (no ROS imports)

REGIONS = ["left", "table", "box", "right"]


def wilson(k, n, z=1.96):
    if n == 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def stamp_of(row):
    """Frame time: gaze.py's clock when it agrees with ours (same machine), else when it was received."""
    t = row.get("time")
    return t if t is not None and abs(t - row["rx"]) < 0.5 else row["rx"]


def first_dwell(samples, start, hold_s):
    """(region, seconds from start to when the dwell completed), or (None, longest hold)."""
    for k in range(1, len(samples) + 1):
        table, held = gaze_fusion.dwell(samples[:k], REGIONS, start=start, hold_s=hold_s)
        if table is not None:
            return table, round(samples[k - 1]["time"] - start, 2)
    return None, gaze_fusion.dwell(samples, REGIONS, start=start, hold_s=hold_s)[1]


def load(session_dir):
    s = json.loads((session_dir / "session.json").read_text())
    trials = [t for t in (json.loads(line) for line in open(session_dir / "trials.jsonl") if line.strip())
              if not t.get("discarded")]
    frames = [json.loads(line) for line in open(session_dir / "frames.jsonl") if line.strip()]
    for f in frames:
        f["t"] = stamp_of(f)
    return s, trials, frames


def score_session(session_dir, hold_s, settle_s):
    s, trials, frames = load(session_dir)
    out = []
    for tr in trials:
        i, target, cue = tr["trial"], tr["target"], tr["cue_time"]
        win = [f for f in frames if f["trial"] == i and f["phase"] == "cue"]
        neu = [f for f in frames if f["trial"] == i and f["phase"] == "neutral"]
        samples = [{"time": f["t"], "table": f["table"]} for f in win]
        decided, when = first_dwell(samples, cue, hold_s)
        settled = [f for f in win if f["t"] >= cue + settle_s]
        tables = [f["table"] for f in settled]
        neu_samples = [{"time": f["t"], "table": f["table"]} for f in neu]
        neu_dwell = gaze_fusion.dwell(neu_samples, REGIONS, hold_s=hold_s)[0] if neu_samples else None
        sources = Counter(f["source"] or "none" for f in settled)
        out.append({
            "session": session_dir.name, "person": s["person"], "condition": s["condition"], "trial": i,
            "target": target, "decided": decided or "none", "correct": int(decided == target),
            "decision_s": when if decided else None,
            # Already looking at the region when the cue was given (looked early, or cue given late):
            # such trials say nothing about reaction time.
            "on_target_at_cue": int(bool(win) and win[0]["table"] == target), "frames": len(win), "settled_frames": len(settled),
            "frame_acc": (sum(t == target for t in tables) / len(tables)) if tables else None,
            "flips": sum(a != b for a, b in zip(tables, tables[1:])),
            # gaze.py's source: "gaze" (eye ray), "head" (head ray), "lost" (no face; a side region may be held)
            "eyes_share": sources.get("gaze", 0) / len(settled) if settled else None,
            "head_share": sources.get("head", 0) / len(settled) if settled else None,
            "lost_share": (sources.get("lost", 0) + sources.get("none", 0)) / len(settled) if settled else None,
            "via_robot_share": (sum(bool(f["via_robot"]) for f in settled) / len(settled)) if settled else None,
            "neutral_frames": len(neu),
            "neutral_region_share": (sum(f["table"] is not None for f in neu) / len(neu)) if neu else None,
            "neutral_dwell": neu_dwell or "none",
            "distance_cm": (float(np.median([math.hypot(*f["origin_cm"][:2]) for f in settled if f.get("origin_cm")]))
                            if any(f.get("origin_cm") for f in settled) else None),
            "fps": float(np.median([f["fps"] for f in win if f.get("fps")])) if any(f.get("fps") for f in win) else None,
        })
    return out


def group_stats(rows):
    n, k = len(rows), sum(r["correct"] for r in rows)
    times = [r["decision_s"] for r in rows if r["correct"] and not r["on_target_at_cue"]]
    mean = lambda key: (float(np.mean([r[key] for r in rows if r[key] is not None]))
                        if any(r[key] is not None for r in rows) else None)
    return {"n": n, "correct": k, "acc": k / n if n else None, "acc_ci": wilson(k, n),
            "on_target_at_cue": sum(r["on_target_at_cue"] for r in rows) / n if n else None,
            "wrong": sum(r["decided"] not in ("none", r["target"]) for r in rows),
            "none": sum(r["decided"] == "none" for r in rows),
            "decision_s_median": float(np.median(times)) if times else None,
            "decision_s_p90": float(np.percentile(times, 90)) if times else None,
            "frame_acc": mean("frame_acc"), "flips_mean": mean("flips"), "eyes_share": mean("eyes_share"),
            "head_share": mean("head_share"), "lost_share": mean("lost_share"),
            "via_robot_share": mean("via_robot_share"), "neutral_region_share": mean("neutral_region_share"),
            "neutral_dwell_rate": (sum(r["neutral_dwell"] != "none" for r in rows) / n) if n else None}


def pct(x):
    return "–" if x is None else f"{100 * x:.1f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="*", type=Path)
    ap.add_argument("--dwell", type=float, default=gaze_fusion.DWELL_S, help="hold needed (robot: 2.0 s)")
    ap.add_argument("--settle", type=float, default=1.5, help="seconds after the cue before frames count")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    sessions = args.sessions or sorted(p for p in (EVAL_DIR / "data").glob("*") if (p / "trials.jsonl").exists())
    if not sessions:
        raise SystemExit("no sessions in gaze/eval/data/")
    rows = [r for s in sessions for r in score_session(s, args.dwell, args.settle)]

    groups = defaultdict(list)
    for r in rows:
        groups["all"].append(r)
        groups[f"person {r['person']}"].append(r)
        groups[f"condition {r['condition']}"].append(r)
        groups[f"region {r['target']}"].append(r)
    stats = {k: group_stats(v) for k, v in groups.items()}
    conf = {t: Counter(r["decided"] for r in rows if r["target"] == t) for t in REGIONS}

    out = args.out or EVAL_DIR / "results" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "trials.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(
        {"sessions": [s.name for s in sessions], "dwell_s": args.dwell, "settle_s": args.settle,
         "groups": stats, "confusion": {t: dict(c) for t, c in conf.items()}}, indent=2, default=float))

    L = [f"# Gaze trials ({len(sessions)} sessions, {len(rows)} trials)", "",
         f"Decision: `gaze_fusion.dwell`, one region held {args.dwell:.1f} s from the cue (as `/gaze/dwell` on the "
         f"robot). Frame figures from {args.settle:.1f} s after the cue.", "",
         "Time to decision: only trials where the person was not yet on the region at the cue. "
         "The neutral (looking at the robot) figures are in summary.json: valid only if 'Robot' was followed.", "",
         "| group | trials | dwell accuracy % [95% CI] | wrong | none | on region at cue % "
         "| time to decision median / p90 s | frame acc % | flips / trial | eyes / head / no face % | via robot % |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, s in stats.items():
        ci = s["acc_ci"]
        when = ("–" if s["decision_s_median"] is None
                else f"{s['decision_s_median']:.2f} / {s['decision_s_p90']:.2f}")
        flips = "–" if s["flips_mean"] is None else f"{s['flips_mean']:.1f}"
        L.append(f"| {k} | {s['n']} | {pct(s['acc'])} [{pct(ci[0])}, {pct(ci[1])}] | {s['wrong']} | {s['none']} "
                 f"| {pct(s['on_target_at_cue'])} | {when} | {pct(s['frame_acc'])} | {flips} "
                 f"| {pct(s['eyes_share'])} / {pct(s['head_share'])} / {pct(s['lost_share'])} "
                 f"| {pct(s['via_robot_share'])} |")
    L += ["", "Confusion (rows: region named, columns: region decided)", "",
          "| named \\ decided | " + " | ".join(REGIONS + ["none"]) + " |", "|---" * 6 + "|"]
    for t in REGIONS:
        L.append(f"| {t} | " + " | ".join(str(conf[t].get(d, 0)) for d in REGIONS + ["none"]) + " |")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
