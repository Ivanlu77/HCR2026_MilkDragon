"""Score a run of run_eval.py against the hand-checked references.

    python voice/eval/score.py voice/eval/results/<run>
    python voice/eval/score.py voice/eval/results/<run> --include-unverified   # draft numbers only

Metrics, per mode (and per end-of-speech silence for the pipeline), with 95 % bootstrap intervals:
  WER, CER, sentence error rate, substitutions / deletions / insertions
  intent accuracy: task_parser.parse (keyword rules, no LLM) on the reference vs on the transcript
  keyword recall: task words in the reference (box, table, light, trash, stop, okay, ...) found in the transcript
  online agreement: the transcript equals what the robot heard live (reproducibility check)
  VAD (pipeline): no segment found, more than one segment, end-of-speech latency
  speed: decode time and real-time factor
Writes summary.md, summary.json and per_utterance.tsv into the run folder.
"""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from common import SETS_DIR, edit_distance, normalize, read_jsonl

import task_parser  # noqa: E402

KEYWORD_RES = [task_parser.STOP_WORDS, task_parser.LIGHT, task_parser.TRASH, task_parser.BOX, task_parser.TABLE,
               task_parser.CONFIRM_WORDS]
B = 1000


def intent(text, state):
    if not text.strip():
        return "EMPTY"
    p = task_parser.parse(text, ask=None, waiting=str(state or "").startswith("WAIT"))
    return p.task_type if p.kind == "task" else p.kind.upper()


def keywords(text):
    found = []
    for rx in KEYWORD_RES:
        found += [m.group(0).lower() for m in rx.finditer(text or "")]
    return found


def load_refs(set_name):
    path = SETS_DIR / set_name / "refs.tsv"
    with open(path, newline="") as f:
        return {r["id"]: r for r in csv.DictReader(f, delimiter="\t")}


def bootstrap(per_utt, stat, rng):
    n = len(per_utt)
    if n == 0:
        return None, None
    vals = [stat([per_utt[i] for i in rng.integers(0, n, n)]) for _ in range(B)]
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def wer_of(us):
    words = sum(u["ref_words"] for u in us)
    return sum(u["errors"] for u in us) / words if words else float("nan")


def mean_of(key):
    return lambda us: float(np.mean([u[key] for u in us])) if us else float("nan")


def score_group(us, rng):
    words = sum(u["ref_words"] for u in us)
    chars = sum(u["ref_chars"] for u in us)
    kw_total = sum(u["kw_ref"] for u in us)
    s = {
        "n": len(us), "ref_words": words,
        "wer": wer_of(us), "wer_ci": bootstrap(us, wer_of, rng),
        "cer": sum(u["char_errors"] for u in us) / chars if chars else float("nan"),
        "sub": sum(u["sub"] for u in us) / words if words else None,
        "del": sum(u["del"] for u in us) / words if words else None,
        "ins": sum(u["ins"] for u in us) / words if words else None,
        "ser": mean_of("sent_err")(us), "ser_ci": bootstrap(us, mean_of("sent_err"), rng),
        "intent_acc": mean_of("intent_ok")(us), "intent_acc_ci": bootstrap(us, mean_of("intent_ok"), rng),
        "keyword_recall": sum(u["kw_hit"] for u in us) / kw_total if kw_total else None, "keywords": kw_total,
        "online_agreement": (float(np.mean([u["online_same"] for u in us if u["online_same"] is not None]))
                             if any(u["online_same"] is not None for u in us) else None),
        "decode_s_median": float(np.median([u["decode_s"] for u in us])),
        "decode_s_p90": float(np.percentile([u["decode_s"] for u in us], 90)),
        "rtf_median": float(np.median([u["rtf"] for u in us if u["rtf"] is not None])),
    }
    empty = [u for u in us if u["ref_words"] == 0]
    s["empty_ref_n"] = len(empty)   # noise-only or nothing said: any text is a false transcript
    s["false_text_rate"] = float(np.mean([bool(normalize(u["hyp"])) for u in empty])) if empty else None
    if us and "n_segments" in us[0]:
        s["no_segment_rate"] = float(np.mean([u["n_segments"] == 0 for u in us]))
        s["multi_segment_rate"] = float(np.mean([u["n_segments"] > 1 for u in us]))
        lat = [u["eos_latency_s"] for u in us if u.get("eos_latency_s") is not None]
        s["eos_latency_s_median"] = float(np.median(lat)) if lat else None
    return s


def fmt(x, ci=None, pct=True):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    f = (lambda v: f"{100 * v:.1f}") if pct else (lambda v: f"{v:.3f}")
    return f"{f(x)} [{f(ci[0])}, {f(ci[1])}]" if ci and ci[0] is not None else f(x)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--include-unverified", action="store_true",
                    help="also score clips whose reference is not checked yet (draft numbers only)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    info = json.loads((args.run / "run_info.json").read_text())
    manifest = {m["id"]: m for m in read_jsonl(SETS_DIR / info["set"] / "manifest.jsonl")}
    refs = load_refs(info["set"])
    results = read_jsonl(args.run / "results.jsonl")
    rng = np.random.default_rng(args.seed)

    groups, per_utt, skipped = defaultdict(list), [], set()
    for r in results:
        ref_row = refs.get(r["id"])
        verified = ref_row is not None and ref_row.get("verified", "0").strip() == "1"
        if ref_row is None or not (verified or args.include_unverified):
            skipped.add(r["id"])
            continue
        m = manifest[r["id"]]
        ref, hyp = ref_row["ref"], r["hyp"]
        rw, hw = normalize(ref), normalize(hyp)
        errors, sub, dele, ins = edit_distance(rw, hw)
        rc, hc = list(" ".join(rw)), list(" ".join(hw))
        state = m.get("online_state") or m.get("state") or ref_row.get("state")
        i_ref, i_hyp = intent(ref, state), intent(hyp, state)
        kw_ref, kw_hyp = keywords(ref), keywords(hyp)
        online = m.get("online_text")
        u = {**r, "ref": ref, "verified": verified, "ref_words": len(rw), "ref_chars": len(rc),
             "errors": errors, "sub": sub, "del": dele, "ins": ins,
             "char_errors": edit_distance(rc, hc)[0], "sent_err": int(rw != hw),
             "intent_ref": i_ref, "intent_hyp": i_hyp, "intent_ok": int(i_ref == i_hyp),
             "kw_ref": len(kw_ref), "kw_hit": sum(min(kw_hyp.count(k), kw_ref.count(k)) for k in set(kw_ref)),
             "online_same": (normalize(online) == hw) if online is not None else None,
             "speaker": ref_row.get("speaker", ""), "condition": ref_row.get("condition", ""),
             "category": ref_row.get("category") or m.get("category", "")}
        per_utt.append(u)
        key = r["mode"] if r["mode"] == "oracle" else f"pipeline@{r['end_silence']}s"
        groups[key].append(u)
        if u["condition"]:
            groups[f"{key} | {u['condition']}"].append(u)
        if u["category"]:
            groups[f"{key} | cat:{u['category']}"].append(u)

    summary = {k: score_group(v, rng) for k, v in sorted(groups.items())}
    n_verified = sum(1 for r in refs.values() if r.get("verified", "0").strip() == "1")
    out = {"run": args.run.name, "set": info["set"], "git_commit": info.get("git_commit"),
           "references_verified": n_verified, "references_total": len(refs),
           "include_unverified": args.include_unverified, "skipped_ids": sorted(skipped), "groups": summary}
    (args.run / "summary.json").write_text(json.dumps(out, indent=2, default=float))

    cols = ["id", "mode", "end_silence", "verified", "ref", "hyp", "errors", "ref_words", "intent_ref",
            "intent_hyp", "n_segments", "decode_s", "speaker", "condition"]
    with open(args.run / "per_utterance.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(per_utt)

    lines = [f"# VAD + ASR evaluation: `{args.run.name}`", "",
             f"- set: `{info['set']}`, commit `{(info.get('git_commit') or '')[:10]}`"
             f"{' (dirty)' if info.get('git_dirty') else ''}, sherpa-onnx {info.get('sherpa_onnx')}, "
             f"{info.get('cpu')}, {info['live_config']['ASR_THREADS']} ASR threads",
             f"- references checked by ear: {n_verified}/{len(refs)}"]
    if args.include_unverified:
        lines.append("- **DRAFT: unverified references included (pre-filled from the robot's own transcript, "
                     "so WER here is biased towards 0)**")
    lines += ["", "| group | n | WER % [95% CI] | CER % | SER % | sub/del/ins % | intent acc % [95% CI] "
                  "| keyword recall % | = online % | text on silence % | decode median s | RTF |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, s in summary.items():
        sdi = "/".join(fmt(s[x]) for x in ("sub", "del", "ins"))
        lines.append(f"| {k} | {s['n']} | {fmt(s['wer'], s['wer_ci'])} | {fmt(s['cer'])} | {fmt(s['ser'])} | {sdi} "
                     f"| {fmt(s['intent_acc'], s['intent_acc_ci'])} | {fmt(s['keyword_recall'])} "
                     f"| {fmt(s['online_agreement'])} | {fmt(s['false_text_rate'])} ({s['empty_ref_n']}) | {s['decode_s_median']:.3f} | {s['rtf_median']:.3f} |")
    vad = {k: s for k, s in summary.items() if "no_segment_rate" in s}
    if vad:
        lines += ["", "| pipeline group | no segment % | >1 segment % | end-of-speech latency median s |",
                  "|---|---|---|---|"]
        for k, s in vad.items():
            lat = s["eos_latency_s_median"]
            lines.append(f"| {k} | {fmt(s['no_segment_rate'])} | {fmt(s['multi_segment_rate'])} "
                         f"| {'–' if lat is None else f'{lat:.2f}'} |")
    errs = [u for u in per_utt if u["mode"] == "oracle" and (u["sent_err"] or not u["intent_ok"])]
    if errs:
        lines += ["", "## Oracle errors", "", "| id | reference | transcript | intent ref → hyp |", "|---|---|---|---|"]
        lines += [f"| {u['id']} | {u['ref']} | {u['hyp']} | {u['intent_ref']} → {u['intent_hyp']} |" for u in errs]
    (args.run / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if skipped:
        print(f"\n{len(skipped)} clips skipped (reference not verified); --include-unverified to score them as draft")


if __name__ == "__main__":
    main()
