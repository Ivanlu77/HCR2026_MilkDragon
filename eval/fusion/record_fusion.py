"""Record voice + gaze together: the person looks at a region and says a command about it.

Each trial (prompts.tsv): the operator tells the person where to look and what to say, e.g.
"look at the box and say: bring me that one". The person looks there first; the operator presses Enter;
after ~1 s a beep (as the robot's) asks for the words; the person says them still looking there; the
operator presses Enter when they finish (1 s more is kept). Saved per trial: raw microphone audio
(as in voice/eval/record_testset.py) and every gaze.py /pose frame (as in gaze/eval/run_trials.py),
on one clock, so score_fusion.py can line the words up with where the person looked.

Start gaze.py first (gaze/eval/eval.sh start), stop voice_node and the microphone server, then:
    python eval/fusion/record_fusion.py --person f1
"""
import argparse
import csv
import json
import random
import sys
import threading
import time
import wave
from datetime import datetime
from pathlib import Path

import numpy as np
import sounddevice as sd

HERE = Path(__file__).resolve().parent
REPO_DIR = HERE.parent.parent
sys.path[:0] = [str(REPO_DIR / "voice" / "eval"), str(REPO_DIR / "gaze" / "eval")]
from record_testset import Recorder, dbfs  # noqa: E402  (voice/eval)
from run_trials import Gaze, Poller  # noqa: E402  (gaze/eval)
from wake_test import DEVICE_HINT, SAMPLE_RATE, find_device, make_beep  # noqa: E402  (voice/)

DATA_DIR = HERE / "data"     # recordings, kept in git
LEAD_S, TAIL_S, MAX_S = 1.0, 1.0, 12.0
WHERE = {"left": "the light switch (their left, 9 o'clock)", "table": "the table (12 o'clock, left half)",
         "box": "the box (12 o'clock, right half)", "right": "the rubbish bin (their right, 3 o'clock)",
         "robot": "the robot"}


def load_prompts():
    with open(HERE / "prompts.tsv", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--person", required=True, help="anonymous id, e.g. f1 (no names)")
    ap.add_argument("--condition", default="lab_1m")
    ap.add_argument("--reps", type=int, default=1, help="times through the prompt list")
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="gaze.py")
    ap.add_argument("--mic", default=DEVICE_HINT)
    ap.add_argument("--mic-rate", type=int, default=SAMPLE_RATE)
    ap.add_argument("--channel", type=int, default=0)
    ap.add_argument("--no-beep", action="store_true")
    ap.add_argument("--no-calibrate", action="store_true",
                    help="skip the eye calibration (each person's eyes differ: without it the last person's is used)")
    ap.add_argument("--only", nargs="*", help="only these prompt ids or kinds")
    ap.add_argument("--seed", default=None)
    args = ap.parse_args()

    gaze = Gaze(args.url)
    try:
        if gaze.get("/pose", timeout=2).get("session") != "running":
            raise RuntimeError("session not running")
    except Exception as problem:  # noqa: BLE001
        raise SystemExit(f"gaze.py not running at {args.url} ({problem}): gaze/eval/eval.sh start")
    device = int(args.mic) if args.mic.isdigit() else find_device(args.mic, "input")
    if device is None:
        raise SystemExit(f"no input device matching {args.mic!r}")

    prompts = [p for _ in range(args.reps) for p in load_prompts()
               if not args.only or p["pid"] in args.only or p["kind"] in args.only]
    rng = random.Random(args.seed if args.seed is not None else f"{args.person}/{args.condition}")
    while True:   # shuffled, never the same region twice in a row, so the person always moves
        rng.shuffle(prompts)
        if all(a["look"] != b["look"] for a, b in zip(prompts, prompts[1:])):
            break

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = DATA_DIR / f"{args.person}_{args.condition}_{stamp}"
    (out / "audio").mkdir(parents=True)
    rec = Recorder(device, args.mic_rate, args.channel)
    poller = Poller(gaze, out / "frames.jsonl")
    poller.thread.start()
    beep = make_beep(SAMPLE_RATE)
    session = {"person": args.person, "condition": args.condition, "started": stamp, "args": vars(args),
               "mic": rec.device_name, "order": [p["pid"] for p in prompts]}
    print(f"Person {args.person}: {len(prompts)} trials, about {len(prompts) * 15 / 60:.0f} min. Saving to {out}")
    print("Tell the person: for each one, I tell you where to look and what to say. Look there first, wait for "
          "the beep, then say it while still looking there.")
    input("Press Enter to start ")
    if not args.no_calibrate:
        poller.set("calibrate")
        input("   TELL THEM >>> look into the camera lens. Enter once they do: ")
        time.sleep(0.5)
        gaze.post("/calibrate")
        time.sleep(2.0)
        print("   eyes calibrated")
        session["calibrated_at"] = round(time.time(), 3)

    trials = []
    i = 0
    try:
        while i < len(prompts):
            p = prompts[i]
            n = len(trials) + 1
            poller.set("between", n, None)
            print(f"\n[{i + 1}/{len(prompts)}] {p['pid']} ({p['kind']})")
            print(f"   TELL THEM >>> look at {WHERE[p['look']].upper()}, and say: \"{p['text']}\"")
            input("   Enter once they are looking there: ")
            poller.set("trial", n, p["look"])
            rec.start()
            started = time.time()           # wall clock of (about) the first audio sample
            time.sleep(LEAD_S)
            if not args.no_beep:
                sd.play(beep, SAMPLE_RATE)
            beep_at = time.time()
            print("   ● beep: they speak now; Enter when they finish")
            done = threading.Event()
            threading.Thread(target=lambda: (input(), done.set()), daemon=True).start()
            if not done.wait(MAX_S):
                print(f"   (stopped after {MAX_S:.0f} s; press Enter to go on)")
                stop_at = time.time()
                done.wait()
            else:
                stop_at = time.time()
            time.sleep(TAIL_S)
            audio = rec.stop()
            poller.set("between", n, None)
            seen = [r["table"] for r in poller.rows if r["trial"] == n and r["phase"] == "trial"]
            share = sum(t == p["look"] for t in seen) / len(seen) if seen else 0
            peak = 20 * np.log10(max(float(np.max(np.abs(audio))) if len(audio) else 0, 1e-9))
            print(f"   {len(audio) / SAMPLE_RATE:.1f}s audio, peak {peak:.0f} dBFS; gaze {len(seen)} frames, "
                  f"{100 * share:.0f}% on {p['look']}")
            act = input("   Enter = keep, r = redo, e = they said something else: ").strip().lower()
            if act == "r":
                continue
            said = input("   what they actually said: ").strip() if act == "e" else p["text"]
            uid = f"{args.person}_{p['pid']}_t{n}"
            path = out / "audio" / f"{uid}.wav"
            with wave.open(str(path), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(SAMPLE_RATE)
                w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
            trials.append({"trial": n, "id": uid, "pid": p["pid"], "kind": p["kind"], "look": p["look"],
                           "task": p["task"], "prompt": p["text"], "said": said, "audio": f"audio/{path.name}",
                           "audio_start": round(started, 3), "beep_at": round(beep_at, 3),
                           "stop_pressed": round(stop_at, 3), "duration_s": round(len(audio) / SAMPLE_RATE, 3),
                           "peak_dbfs": round(peak, 1), "floor_dbfs": round(dbfs(audio[:int(0.8 * SAMPLE_RATE)]), 1)})
            with open(out / "trials.jsonl", "a") as f:
                f.write(json.dumps(trials[-1]) + "\n")
            i += 1
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        poller.set("end")
        time.sleep(0.2)
        poller.stop.set()
        poller.thread.join(timeout=2)
        session.update(finished=datetime.now().strftime("%Y%m%d_%H%M%S"), n_trials=len(trials),
                       poll_errors=poller.errors)
        (out / "session.json").write_text(json.dumps(session, indent=2))
        print(f"{len(trials)} trials saved in {out}. Score: python eval/fusion/score_fusion.py")


if __name__ == "__main__":
    main()
