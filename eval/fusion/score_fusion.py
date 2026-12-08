"""Does voice + gaze choose the right task more often than either alone?

    python eval/fusion/score_fusion.py                       # every session in eval/fusion/data/
    python eval/fusion/score_fusion.py eval/fusion/data/f1_*  # some sessions
    python eval/fusion/score_fusion.py --llm deepseek         # also the LLM arms (needs the API key; not repeatable)

Each trial's audio, from the end of the beep as the robot hears it, goes through the robot's speech pipeline
(live Silero VAD, then Parakeet); the speech
segment's times give the gaze window, as on the robot (voice_node: from gaze_before_s before the speech
to gaze_after_s after it; gaze_fusion.decide: the region looked at most). Then, against the task asked for:

  voice       task_parser.parse(transcript), keyword rules
  gaze        the region looked at while speaking -> its task (voice_node gaze_tasks)
  fused       gaze_fusion.fuse(voice, transcript, gaze): the robot's rule. Words win; a fetch without a
              place takes table/box from the look; a look at left/right never changes anything
  fused_novr  variant: as fused, but a look that crossed the robot (via_robot) is not used
  fused+      a variant to compare: as fused, and when the words are not understood at all,
              any region looked at (left/right too) gives its task
  *_ref       the same from the reference text instead of the transcript (speech recognition removed)

Accuracy per arm (Wilson 95 %), per kind (explicit: the words name the task; deictic: "that one";
at_robot: said while looking at the robot, which gaze reports as table/box: the words must still win, and
"that one" should be asked about, so its truth is UNKNOWN),
and McNemar's exact test of fused vs voice on the same trials.
Writes eval/fusion/results/<stamp>/{summary.md, summary.json, trials.tsv}.
"""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_DIR = HERE.parent.parent
sys.path[:0] = [str(REPO_DIR / "voice" / "eval"), str(REPO_DIR / "mlkdrg_control")]
from common import read_wav, provenance  # noqa: E402  (voice/eval; puts voice/ on the path)
import gaze_fusion  # noqa: E402
import task_parser  # noqa: E402
import voice_command as vc  # noqa: E402
from run_eval import run_pipeline  # noqa: E402
from wake_test import SAMPLE_RATE  # noqa: E402

# voice_node's defaults
GAZE_BEFORE_S, GAZE_AFTER_S = 0.5, 1.0
BEEP_S = 0.15     # wake_test.make_beep's length
GAZE_TASKS = {"left": "TURN_OFF_LIGHT", "right": "THROW_TRASH", "table": "FETCH_TABLE", "box": "FETCH_BOX"}
ARMS = ["voice", "gaze", "fused", "fused_novr", "fused+", "voice_ref", "fused_ref", "fused_novr_ref", "fused+_ref"]


def without_robot(look):
    """The look, unless it crossed the robot (looking at the robot reads as table/box behind it): then none."""
    return {**look, "found": False, "table": "", "error": "VIA_ROBOT"} if look.get("via_robot") else look


def wilson(k, n, z=1.96):
    if n == 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar(a, b):
    """Exact two-sided McNemar p for paired 0/1 lists: does b differ from a?"""
    up = sum(1 for x, y in zip(a, b) if not x and y)
    down = sum(1 for x, y in zip(a, b) if x and not y)
    n = up + down
    if n == 0:
        return up, down, 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(up, down) + 1)) / 2 ** n
    return up, down, min(1.0, 2 * tail)


def task_of(parsed):
    return parsed.task_type if parsed.kind == "task" else parsed.kind.upper()


def arms_for(text, look, ask=None):
    """voice / fused / fused+ answers for one text and one gaze decision (as voice_node._on_command)."""
    if not text.strip():
        voice = fused_in = task_parser.Parsed("unknown")
        hinted = False
    else:
        voice = task_parser.parse(text, ask=ask)
        hinted_ask = gaze_fusion.hinted_ask(ask, look, text)
        hinted = hinted_ask is not ask
        fused_in = task_parser.parse(text, ask=hinted_ask) if hinted else voice
    fused, _, note = gaze_fusion.fuse(fused_in, text, look, hinted=hinted)
    plus = fused
    if fused.kind == "unknown" and look.get("found") and look["table"] in GAZE_TASKS:
        plus = replace(fused, kind="task", task_type=GAZE_TASKS[look["table"]])
    return task_of(voice), task_of(fused), task_of(plus), note


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="*", type=Path)
    ap.add_argument("--llm", default=None, help="also run the LLM arms: gemini, deepseek or openai")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    sessions = args.sessions or sorted(p for p in (HERE / "data").glob("*") if (p / "trials.jsonl").exists())
    if not sessions:
        raise SystemExit("no sessions in eval/fusion/data/")
    ask = task_parser.make_asker(args.llm) if args.llm else None
    arms = ARMS + (["voice_llm", "fused_llm"] if ask else [])
    recognizer = vc.make_recognizer()

    rows = []
    for sdir in sessions:
        s = json.loads((sdir / "session.json").read_text())
        frames = [json.loads(line) for line in open(sdir / "frames.jsonl") if line.strip()]
        samples = [{"time": f["time"] if f.get("time") and abs(f["time"] - f["rx"]) < 0.5 else f["rx"],
                    "table": f["table"], "via_robot": f.get("via_robot")} for f in frames]
        for t in (json.loads(line) for line in open(sdir / "trials.jsonl") if line.strip()):
            audio, rate = read_wav(sdir / t["audio"])
            # The robot listens from the end of its beep (+ CUE_TAIL), not before: what came earlier is not heard.
            listen_from = t["beep_at"] - t["audio_start"] + BEEP_S + vc.CUE_TAIL
            r = run_pipeline(recognizer, audio[int(listen_from * SAMPLE_RATE):], vc.END_SILENCE)
            if r["seg_start_s"] is not None:
                start = t["audio_start"] + listen_from + r["seg_start_s"]
                end = t["audio_start"] + listen_from + r["seg_end_s"]
            else:   # nothing heard: the time between the beep and Enter
                start, end = t["beep_at"], t["stop_pressed"]
            look = gaze_fusion.decide(samples, start - GAZE_BEFORE_S, end + GAZE_AFTER_S)
            gaze_task = GAZE_TASKS.get(look["table"], "UNKNOWN") if look["found"] else "UNKNOWN"
            hyp, ref = r["hyp"], t["said"]
            v, f, fp, note = arms_for(hyp, look)
            vr, fr, fpr, _ = arms_for(ref, look)
            fn = arms_for(hyp, without_robot(look))[1]
            fnr = arms_for(ref, without_robot(look))[1]
            row = {"session": sdir.name, "person": s["person"], "id": t["id"], "pid": t["pid"], "kind": t["kind"],
                   "look": t["look"], "truth": t["task"], "said": ref, "heard": hyp,
                   "gaze_table": look["table"] or "none", "gaze_share": look["share"], "gaze_frames": look["frames"],
                   "gaze_error": look["error"], "via_robot": look["via_robot"], "speech_s": r["speech_s"],
                   "voice": v, "gaze": gaze_task, "fused": f, "fused_novr": fn, "fused+": fp,
                   "voice_ref": vr, "fused_ref": fr, "fused_novr_ref": fnr, "fused+_ref": fpr, "fuse_note": note}
            if ask:
                row["voice_llm"], row["fused_llm"], _, row["llm_note"] = arms_for(hyp, look, ask)
            for a in arms:
                row[f"ok_{a}"] = int(row[a] == t["task"])
            rows.append(row)
            print(f"{t['id']:22s} look {t['look']:5s} gaze {row['gaze_table']:5s} heard {hyp!r:40s} "
                  f"voice {v:14s} fused {f}")

    groups = defaultdict(list)
    for r in rows:
        groups["all"].append(r)
        groups[f"kind {r['kind']}"].append(r)
        groups[f"region {r['look']}"].append(r)
        groups[f"person {r['person']}"].append(r)
    table = {}
    for g, rs in groups.items():
        table[g] = {}
        for a in arms:
            k = sum(r[f"ok_{a}"] for r in rs)
            table[g][a] = {"k": k, "n": len(rs), "acc": k / len(rs), "ci": wilson(k, len(rs))}
    tests = {}
    for base, other in [("voice", "fused"), ("voice", "fused_novr"), ("fused", "fused_novr"), ("voice", "fused+"), ("gaze", "fused"), ("voice_ref", "fused_ref")] + (
            [("voice_llm", "fused_llm")] if ask else []):
        for g in ("all", "kind explicit", "kind deictic", "kind at_robot"):
            rs = groups.get(g, [])
            up, down, p = mcnemar([r[f"ok_{base}"] for r in rs], [r[f"ok_{other}"] for r in rs])
            tests[f"{other} vs {base} ({g})"] = {"fixed": up, "broken": down, "p": p}

    out = args.out or HERE / "results" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "trials.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    prov = provenance()
    (out / "summary.json").write_text(json.dumps(
        {"sessions": [s.name for s in sessions], "gaze_window": [GAZE_BEFORE_S, GAZE_AFTER_S], "llm": args.llm,
         "accuracy": table, "mcnemar": tests, **{k: prov[k] for k in ("git_commit", "sherpa_onnx", "cpu")}},
        indent=2, default=float))

    pct = lambda x: f"{100 * x:.1f}"
    L = [f"# Voice + gaze ({len(sessions)} sessions, {len(rows)} trials)", "",
         f"Speech: live VAD + Parakeet; gaze window {GAZE_BEFORE_S} s before to {GAZE_AFTER_S} s after the speech. "
         "Task accuracy %, 95 % Wilson interval in brackets. *_ref: from the reference text (no speech recognition).", "",
         "| group | n | " + " | ".join(arms) + " |", "|---|---|" + "---|" * len(arms)]
    for g, accs in table.items():
        cells = [f"{pct(accs[a]['acc'])} [{pct(accs[a]['ci'][0])}, {pct(accs[a]['ci'][1])}]" for a in arms]
        L.append(f"| {g} | {len(groups[g])} | " + " | ".join(cells) + " |")
    L += ["", "McNemar (paired, exact): trials the second arm fixed / broke compared with the first", "",
          "| comparison | fixed | broke | p |", "|---|---|---|---|"]
    L += [f"| {k} | {v['fixed']} | {v['broken']} | {v['p']:.3g} |" for k, v in tests.items()]
    bad = [r for r in rows if not r["ok_fused"]]
    if bad:
        L += ["", "## Fused errors", "", "| id | look | gaze | heard | voice | fused |", "|---|---|---|---|---|---|"]
        L += [f"| {r['id']} | {r['look']} | {r['gaze_table']} | {r['heard']} | {r['voice']} | {r['fused']} |"
              for r in bad]
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
