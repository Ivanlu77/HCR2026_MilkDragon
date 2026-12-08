"""Run Silero VAD + Parakeet over an evaluation set, the same way the robot does, and log every result.

Modes
  oracle    the whole clip goes to Parakeet: the speech-to-text alone
  pipeline  the clip is fed to the live VAD (voice_command.make_vad) in 1280-sample blocks, as the
            microphone loop does; the first closed segment is the command and goes to Parakeet

pipeline minus oracle = what the VAD costs. --end-silence sweeps the VAD's end-of-speech silence.

    python voice/eval/run_eval.py --set existing
    python voice/eval/run_eval.py --set scripted --modes oracle pipeline --end-silence 0.5 0.8 1.2

Writes voice/eval/results/<set>_<stamp>/{run_info.json, results.jsonl}.
"""
import argparse
import json
import time
from datetime import datetime

import numpy as np
from scipy.signal import resample_poly

from common import DATA_DIR, RESULTS_DIR, SETS_DIR, provenance, read_jsonl, read_wav, sha256, write_jsonl

import voice_command as vc  # noqa: E402  (path set up by common)
from wake_test import BLOCK_SIZE, SAMPLE_RATE  # noqa: E402


def run_pipeline(recognizer, samples, end_silence):
    vc.END_SILENCE = end_silence          # make_vad reads it when called
    vad = vc.make_vad()
    segments = []
    for start in range(0, len(samples), BLOCK_SIZE):
        vad.accept_waveform(samples[start:start + BLOCK_SIZE])
        fed = min(start + BLOCK_SIZE, len(samples))
        while not vad.empty():
            seg = vad.front
            segments.append({"start_s": seg.start / SAMPLE_RATE, "end_s": (seg.start + len(seg.samples)) / SAMPLE_RATE,
                             "closed_at_s": fed / SAMPLE_RATE, "samples": np.array(seg.samples, dtype=np.float32)})
            vad.pop()
    vad.flush()   # the live loop flushes when time runs out: take whatever is left
    while not vad.empty():
        seg = vad.front
        segments.append({"start_s": seg.start / SAMPLE_RATE, "end_s": (seg.start + len(seg.samples)) / SAMPLE_RATE,
                         "closed_at_s": None, "samples": np.array(seg.samples, dtype=np.float32)})
        vad.pop()
    if not segments:
        return {"hyp": "", "n_segments": 0, "seg_start_s": None, "seg_end_s": None, "eos_latency_s": None,
                "decode_s": 0.0, "speech_s": 0.0, "all_segments_hyp": ""}
    first = segments[0]
    t = time.perf_counter()
    hyp = vc.transcribe(recognizer, first["samples"])
    decode = time.perf_counter() - t
    rest = [vc.transcribe(recognizer, s["samples"]) for s in segments[1:]]
    return {
        "hyp": hyp, "n_segments": len(segments),
        "seg_start_s": round(first["start_s"], 3), "seg_end_s": round(first["end_s"], 3),
        # From the end of speech to the segment being closed (by silence, or None if only the flush closed it).
        "eos_latency_s": round(first["closed_at_s"] - first["end_s"], 3) if first["closed_at_s"] else None,
        "decode_s": round(decode, 4), "speech_s": round(len(first["samples"]) / SAMPLE_RATE, 3),
        "all_segments_hyp": " ".join([hyp, *rest]).strip(),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True, help="a folder in voice/eval/sets/")
    ap.add_argument("--modes", nargs="+", default=["oracle", "pipeline"], choices=["oracle", "pipeline"])
    ap.add_argument("--end-silence", nargs="+", type=float, default=[vc.END_SILENCE])
    ap.add_argument("--threads", type=int, default=vc.ASR_THREADS, help="Parakeet threads (robot: 2)")
    ap.add_argument("--repeat", type=int, default=1, help="decode each clip N times, for timing")
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-verify", action="store_true", help="skip the audio sha256 check")
    args = ap.parse_args()

    manifest = read_jsonl(SETS_DIR / args.set / "manifest.jsonl")
    vc.ASR_THREADS = args.threads
    t = time.perf_counter()
    recognizer = vc.make_recognizer()
    load_s = time.perf_counter() - t
    vc.transcribe(recognizer, np.zeros(SAMPLE_RATE, dtype=np.float32))   # warm-up, not timed

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = RESULTS_DIR / f"{args.set}_{stamp}{'_' + args.tag if args.tag else ''}"
    out.mkdir(parents=True)
    info = {"set": args.set, "started": stamp, "args": vars(args), "model_load_s": round(load_s, 2),
            "live_config": {"END_SILENCE": vc.END_SILENCE, "min_speech_duration": 0.25,
                            "max_speech_duration": vc.MAX_COMMAND, "BLOCK_SIZE": BLOCK_SIZE,
                            "SAMPLE_RATE": SAMPLE_RATE, "ASR_THREADS": args.threads},
            **provenance()}
    default_end_silence = vc.END_SILENCE

    rows = []
    for i, item in enumerate(manifest):
        path = DATA_DIR / item["audio"]
        if not args.no_verify and sha256(path) != item["sha256"]:
            raise SystemExit(f"{path}: sha256 differs from the manifest; the set has changed")
        samples, rate = read_wav(path)
        if rate != SAMPLE_RATE:
            samples = resample_poly(samples, SAMPLE_RATE, rate).astype(np.float32)
        duration = len(samples) / SAMPLE_RATE
        base = {"id": item["id"], "duration_s": round(duration, 3)}
        if "oracle" in args.modes:
            times = []
            for _ in range(args.repeat):
                t = time.perf_counter()
                hyp = vc.transcribe(recognizer, samples)
                times.append(time.perf_counter() - t)
            decode = float(np.median(times))
            rows.append({**base, "mode": "oracle", "end_silence": None, "hyp": hyp,
                         "decode_s": round(decode, 4), "rtf": round(decode / duration, 4)})
        if "pipeline" in args.modes:
            for es in args.end_silence:
                r = run_pipeline(recognizer, samples, es)
                rows.append({**base, "mode": "pipeline", "end_silence": es, **r,
                             "rtf": round(r["decode_s"] / r["speech_s"], 4) if r["speech_s"] else None})
        print(f"[{i + 1}/{len(manifest)}] {item['id']}  {rows[-1]['hyp']!r}")
    vc.END_SILENCE = default_end_silence

    write_jsonl(out / "results.jsonl", rows)
    info["finished"] = datetime.now().strftime("%Y%m%d_%H%M%S")
    (out / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
