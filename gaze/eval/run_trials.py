"""Gaze trials: the operator names a region, the person looks at it, the live answer is logged.

The person stands on the person spot of the field (6 o'clock), facing the robot. Each trial:
  1. "Robot"        look at the robot (neutral, as after its beep), NEUTRAL_S seconds
  2. "<region>"     look at that region (turn the head as you naturally would) and hold it, WINDOW_S seconds
The operator reads each cue off the screen and says it, pressing Enter as they say it (--cue voice: the laptop speaks).
Each region comes --reps times, shuffled, never twice in a row.

What is logged, per camera frame, from gaze.py's /pose: the region (target.table), the raw region, which ray
was used (eyes / head / lost), via_robot, the head yaw and the person's position. The robot's own decision rule
(mlkdrg_control/gaze_fusion.dwell: one region held 2 s without a break, counted from the cue) is applied by
score_trials.py. With --record-features (default) gaze.py's recorder also saves the full features of each hold
under the region's label, for gaze/analyze.py, as in the earlier gaze measurements.

Start gaze.py first (gaze/eval/eval.sh start), then:
    python gaze/eval/run_trials.py --person p1 --condition natural
"""
import argparse
import json
import random
import sys
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np

EVAL_DIR = Path(__file__).resolve().parent
GAZE_DIR = EVAL_DIR.parent
REPO_DIR = GAZE_DIR.parent
DATA_DIR = EVAL_DIR / "data"      # kept in git (gaze/.gitignore: !eval/data/)
VOICE_MODEL = REPO_DIR / "voice" / "models" / "vits-piper-en_US-amy-low" / "en_US-amy-low.onnx"

REGIONS = ["left", "table", "box", "right"]
# What is said for each region: the object the person looks at in the field.
SPOKEN = {"left": "Light switch.", "table": "Table.", "box": "Box.", "right": "Rubbish bin.",
          "neutral": "Robot.", "calibrate": "Look into the camera lens.", "done": "Finished. Thank you."}
# Where each region is, for the operator's screen.
HINT = {"left": "9 o'clock, their left", "table": "12 o'clock table, left half", "box": "12 o'clock table, right half",
        "right": "3 o'clock, their right", "calibrate": "press Enter once they look into the lens"}
NEUTRAL_S = 2.0
WINDOW_S = 5.0


class Gaze:
    def __init__(self, url):
        self.url = url.rstrip("/")

    def get(self, path, timeout=0.5):
        with urllib.request.urlopen(self.url + path, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")

    def post(self, path, body=None, timeout=1.0):
        req = urllib.request.Request(self.url + path, data=json.dumps(body or {}).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")


class Poller:
    """Reads /pose as fast as it changes and keeps one row per camera frame, tagged with the current phase."""

    def __init__(self, gaze, out):
        self.gaze, self.out = gaze, out
        self.phase, self.trial, self.target = "setup", None, None
        self.lock, self.stop = threading.Lock(), threading.Event()
        self.rows, self.errors = [], 0
        self.thread = threading.Thread(target=self.run, daemon=True)

    def set(self, phase, trial=None, target=None):
        with self.lock:
            self.phase, self.trial, self.target = phase, trial, target

    def run(self):
        last = None
        with open(self.out, "a") as f:
            while not self.stop.is_set():
                try:
                    pose = self.gaze.get("/pose")
                except Exception:  # noqa: BLE001
                    self.errors += 1
                    time.sleep(0.05)
                    continue
                rx = time.time()
                frame = pose.get("frame")
                if pose.get("session") != "running" or frame == last:
                    time.sleep(0.01)
                    continue
                last = frame
                t = pose.get("target") or {}
                faces = pose.get("faces") or []
                with self.lock:
                    row = {"rx": round(rx, 3), "time": pose.get("time"), "frame": frame,
                           "phase": self.phase, "trial": self.trial, "target": self.target,
                           "table": t.get("table"), "raw": t.get("raw"), "source": t.get("source"),
                           "via_robot": t.get("via_robot"), "yaw_from_camera": t.get("yaw_from_camera"),
                           "lost_s": t.get("lost_s"), "present": t.get("present"),
                           "origin_cm": t.get("origin_cm"), "n_faces": len(faces), "fps": pose.get("fps")}
                    self.rows.append(row)
                f.write(json.dumps(row) + "\n")
                f.flush()


class Voice:
    """Speaks the cues (piper, the robot's voice); prints them in large text as well."""

    def __init__(self, enabled):
        self.clips = {}
        if not enabled:
            return
        try:
            import sounddevice as sd
            from piper import PiperVoice
            voice = PiperVoice.load(str(VOICE_MODEL))
            for key, text in SPOKEN.items():
                chunks = list(voice.synthesize(text))
                audio = np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32)
                self.clips[key] = (audio, chunks[0].sample_rate)
            self.sd = sd
        except Exception as problem:  # noqa: BLE001
            print(f"(no spoken cues: {problem}; read the cues out loud from the screen)")

    def say(self, key):
        print(f"\n   >>>>>>  {SPOKEN[key].upper()}  <<<<<<", flush=True)
        if key in self.clips:
            audio, rate = self.clips[key]
            self.sd.play(audio, rate)
            return len(audio) / rate
        return 0.0


def schedule(reps, seed):
    """Each region reps times, shuffled, never the same region twice in a row."""
    rng = random.Random(seed)
    while True:
        order = [r for r in REGIONS for _ in range(reps)]
        rng.shuffle(order)
        if all(a != b for a, b in zip(order, order[1:])):
            return order


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--person", required=True, help="anonymous id, e.g. p1 (no names)")
    ap.add_argument("--condition", default="natural", help="e.g. natural, eyes_only, calibrated")
    ap.add_argument("--reps", type=int, default=5, help="trials per region (4 regions)")
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="gaze.py (on the robot, gaze_node's: :8091)")
    ap.add_argument("--window", type=float, default=WINDOW_S, help="seconds after each cue")
    ap.add_argument("--neutral", type=float, default=NEUTRAL_S, help="seconds looking at the robot between trials")
    ap.add_argument("--no-calibrate", action="store_true", help="skip the eye calibration at the start")
    ap.add_argument("--cue", choices=["operator", "voice"], default="operator",
                    help="operator: the person at the computer says each cue (default); voice: the laptop speaks")
    ap.add_argument("--no-record-features", action="store_true", help="don't ask gaze.py to record features")
    ap.add_argument("--session", action="store_true", help="gaze.py runs --on-demand: open and close a session")
    ap.add_argument("--seed", default=None)
    args = ap.parse_args()

    gaze = Gaze(args.url)
    try:
        pose = gaze.get("/pose", timeout=2)
    except Exception as problem:  # noqa: BLE001
        raise SystemExit(f"gaze.py not answering at {args.url}/pose ({problem}); start it: gaze/eval/eval.sh start")
    if args.session:
        gaze.post("/session", {"active": True})
        for _ in range(100):
            if gaze.get("/pose").get("session") == "running":
                break
            time.sleep(0.2)
    pose = gaze.get("/pose")
    if pose.get("session") != "running":
        raise SystemExit(f"gaze.py session is {pose.get('session')!r}, not running (--session for --on-demand)")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = DATA_DIR / f"{args.person}_{args.condition}_{stamp}"
    out.mkdir(parents=True)
    order = schedule(args.reps, args.seed if args.seed is not None else f"{args.person}/{args.condition}")
    voice = Voice(args.cue == "voice")
    poller = Poller(gaze, out / "frames.jsonl")
    poller.thread.start()

    field = GAZE_DIR / "field.json"
    session = {"person": args.person, "condition": args.condition, "started": stamp, "args": vars(args),
               "order": order, "spoken": SPOKEN, "field_json": json.loads(field.read_text()) if field.exists() else None,
               "first_pose_keys": sorted(pose.keys())}
    try:
        import subprocess
        session["git_commit"] = subprocess.run(["git", "-C", str(REPO_DIR), "rev-parse", "HEAD"],
                                               capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        pass

    operator = args.cue == "operator"
    print(f"Person {args.person}, condition {args.condition}: {len(order)} trials, about "
          f"{len(order) * (args.neutral + args.window + 3) / 60:.0f} min. Saving to {out}")
    print("Tell the person: stand on the spot facing the robot; when I name something, look at it and keep looking "
          "until I name the next thing; 'robot' means look back at the robot.")
    if operator:
        print("You say each cue out loud. For a region, press Enter AT THE MOMENT you say it: that is when timing "
              "starts. Typing r instead redoes the previous trial (e.g. they misheard).")
    input("Press Enter to start (Ctrl-C stops; the trials done so far are kept) ")

    def cue(key):
        """Say (or have the operator say) a cue; return when it was given and how long the audio took."""
        if not operator:
            when = time.time()
            return when, voice.say(key), ""
        hint = f"  ({HINT[key]})" if key in HINT else ""
        answer = input(f"\n   SAY  >>>  {SPOKEN[key].upper()}  <<<{hint}   [Enter as you say it] ").strip().lower()
        return time.time(), 0.0, answer

    trials = []
    try:
        if not args.no_calibrate:
            poller.set("calibrate")
            cue("calibrate")
            time.sleep(1.0)
            gaze.post("/calibrate")
            time.sleep(2.0)
        i = 0
        while i < len(order):
            target = order[i]
            n = len(trials) + 1
            poller.set("neutral", n, "robot")
            if operator:
                print("\n   SAY  >>>  ROBOT  <<<   (now)")
            else:
                voice.say("neutral")
            time.sleep(args.neutral)
            print(f"   trial {n} ({i + 1}/{len(order)}): {target}", flush=True)
            when, spoken, answer = cue(target)
            if answer == "r" and trials:
                last = trials[-1]
                last["discarded"] = True
                order.append(last["target"])     # done again at the end
                print(f"   trial {last['trial']} ({last['target']}) discarded, it will come again at the end")
                poller.set("neutral", n, "robot")
                continue
            poller.set("cue", n, target)
            cue_time = when
            if not args.no_record_features:
                try:   # gaze.py waits 1.5 s, then records the hold under this label
                    gaze.post("/record", {"label": target, "seconds": max(1.0, args.window - 1.5)})
                except Exception:  # noqa: BLE001
                    pass
            time.sleep(args.window)
            seen = [r["table"] for r in poller.rows if r["trial"] == n and r["phase"] == "cue"]
            share = sum(t == target for t in seen) / len(seen) if seen else 0
            print(f"      {len(seen)} frames, {100 * share:.0f}% on {target}", flush=True)
            trials.append({"trial": n, "target": target, "cue_time": round(cue_time, 3),
                           "cue_audio_s": round(spoken, 2), "cue_by": args.cue,
                           "window_s": args.window, "neutral_s": args.neutral})
            i += 1
        if operator:
            print("\n   SAY  >>>  FINISHED, THANK YOU  <<<")
        else:
            voice.say("done")
        time.sleep(1.5)
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        poller.set("end")
        time.sleep(0.2)
        poller.stop.set()
        poller.thread.join(timeout=2)
        if args.session:
            try:
                gaze.post("/session", {"active": False})
            except Exception:  # noqa: BLE001
                pass
        with open(out / "trials.jsonl", "w") as f:
            for t in trials:
                f.write(json.dumps(t) + "\n")
        session["finished"] = datetime.now().strftime("%Y%m%d_%H%M%S")
        session["n_trials"] = len(trials)
        session["poll_errors"] = poller.errors
        (out / "session.json").write_text(json.dumps(session, indent=2))
        print(f"{len(trials)} trials saved in {out}. Score: python gaze/eval/score_trials.py")


if __name__ == "__main__":
    sys.exit(main())
