"""Record the scripted test set: raw microphone audio (not cut by the VAD), one prompt at a time.

Each take has ~1 s of silence before the speech and ~1 s after it, as the robot hears a command
after its beep, so the VAD is tested as well as the speech-to-text.

    python voice/eval/record_testset.py --speaker s1 --condition quiet_1m
    python voice/eval/record_testset.py --speaker s1 --condition noise_1m     # lab noise / base running
    python voice/eval/record_testset.py --speaker s1 --condition quiet_2m

Per prompt: Enter starts the take; wait for "SPEAK NOW"; say the line; press Enter when done (the
script keeps 1 s more). Noise-only prompts ([stay silent], [clap twice]) record a fixed 4 s.
After a take: Enter keeps it, r redoes it, p plays it, e edits the text (if you said something else).
Quitting and running again with the same speaker and condition continues where you stopped.

Prompts: sets/scripted/prompts.tsv. Audio: data/scripted/. Manifest and refs: sets/scripted/.
Stop sound_localization/server.py and voice_node first: they hold the reSpeaker.
"""
import argparse
import csv
import json
import queue
import random
import threading
import time
import wave
from datetime import datetime
from math import gcd

import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly

from common import DATA_DIR, SETS_DIR, sha256
from wake_test import DEVICE_HINT, SAMPLE_RATE, find_device  # noqa: E402

SET = "scripted"
LEAD_S = 1.0      # silence before the speech
TAIL_S = 1.0      # silence kept after Enter
NOISE_S = 4.0     # length of a noise-only take
MAX_S = 12.0      # a take stops by itself after this
REFS_HEADER = ["id", "ref", "verified", "speaker", "condition", "category", "state", "note"]


def dbfs(x):
    return 20 * np.log10(max(float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0, 1e-9))


class Recorder:
    def __init__(self, device, mic_rate, channel):
        self.mic_rate, self.channel = mic_rate, channel
        self.blocks, self.recording = queue.Queue(), False
        info = sd.query_devices(device)
        self.device_name = info["name"]
        self.stream = sd.InputStream(samplerate=mic_rate, channels=min(2, info["max_input_channels"]),
                                     dtype="int16", device=device, blocksize=round(1280 * mic_rate / SAMPLE_RATE),
                                     callback=self._on_audio)
        self.stream.start()

    def _on_audio(self, indata, frames, time_info, status):
        if self.recording:
            self.blocks.put(indata[:, self.channel].copy())

    def start(self):
        while not self.blocks.empty():
            self.blocks.get_nowait()
        self.recording = True

    def stop(self):
        self.recording = False
        chunks = []
        while not self.blocks.empty():
            chunks.append(self.blocks.get_nowait())
        audio = np.concatenate(chunks).astype(np.float32) / 32768 if chunks else np.zeros(0, np.float32)
        if self.mic_rate != SAMPLE_RATE:
            g = gcd(SAMPLE_RATE, self.mic_rate)
            audio = resample_poly(audio, SAMPLE_RATE // g, self.mic_rate // g).astype(np.float32)
        return audio


def countdown(seconds, label):
    end = time.monotonic() + seconds
    while (left := end - time.monotonic()) > 0:
        print(f"\r   {label} {left:3.1f}s ", end="", flush=True)
        time.sleep(0.05)
    print("\r" + " " * 40 + "\r", end="")


def take(rec, prompt):
    """Record one take; return (audio, seconds from start to the SPEAK cue, seconds to Enter)."""
    rec.start()
    t0 = time.monotonic()
    countdown(LEAD_S, "quiet...")
    cue = time.monotonic() - t0
    if prompt["category"] == "noise":
        print(f"   ● NOW: {prompt['text']}")
        countdown(NOISE_S, "recording")
        stop_at = time.monotonic() - t0
    else:
        print("   ● SPEAK NOW, then press Enter")
        done = threading.Event()
        threading.Thread(target=lambda: (input(), done.set()), daemon=True).start()
        if not done.wait(MAX_S):
            print(f"   (stopped after {MAX_S:.0f} s; press Enter to go on)")
            done.wait()
        stop_at = time.monotonic() - t0
        countdown(TAIL_S, "keep quiet...")
    return rec.stop(), cue, stop_at


def load_prompts():
    with open(SETS_DIR / SET / "prompts.tsv", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def done_ids(manifest):
    if not manifest.exists():
        return set()
    return {json.loads(line)["id"] for line in open(manifest) if line.strip()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speaker", required=True, help="anonymous id, e.g. s1 (no names)")
    ap.add_argument("--condition", required=True, help="e.g. quiet_1m, noise_1m, quiet_2m")
    ap.add_argument("--mic", default=DEVICE_HINT, help="device index or name substring (robot: reSpeaker)")
    ap.add_argument("--mic-rate", type=int, default=SAMPLE_RATE)
    ap.add_argument("--channel", type=int, default=0, help="input channel (the robot uses 0)")
    ap.add_argument("--takes", type=int, default=1, help="takes per prompt")
    ap.add_argument("--only", nargs="*", help="only these prompt ids or categories")
    ap.add_argument("--seed", type=int, default=None, help="prompt order (default: from speaker+condition)")
    args = ap.parse_args()

    device = int(args.mic) if args.mic.isdigit() else find_device(args.mic, "input")
    if device is None:
        raise SystemExit(f"no input device matching {args.mic!r}; see: python -m sounddevice")
    prompts = load_prompts()
    if args.only:
        prompts = [p for p in prompts if p["pid"] in args.only or p["category"] in args.only]
    seed = args.seed if args.seed is not None else f"{args.speaker}/{args.condition}"
    random.Random(seed).shuffle(prompts)

    audio_dir = DATA_DIR / SET
    audio_dir.mkdir(parents=True, exist_ok=True)
    manifest = SETS_DIR / SET / "manifest.jsonl"
    refs = SETS_DIR / SET / "refs.tsv"
    if not refs.exists():
        with open(refs, "w", newline="") as f:
            csv.writer(f, delimiter="\t").writerow(REFS_HEADER)
    have = done_ids(manifest)
    todo = [(p, k) for p in prompts for k in range(1, args.takes + 1)
            if f"{args.speaker}_{args.condition}_{p['pid']}_t{k}" not in have]

    rec = Recorder(device, args.mic_rate, args.channel)
    print(f"Mic: {rec.device_name} @ {args.mic_rate} Hz, channel {args.channel}")
    print(f"Speaker {args.speaker}, condition {args.condition}: {len(todo)} takes to go "
          f"({len(prompts) * args.takes - len(todo)} already recorded)\n")

    for n, (p, k) in enumerate(todo, 1):
        uid = f"{args.speaker}_{args.condition}_{p['pid']}_t{k}"
        text = p["text"]
        while True:
            print(f"[{n}/{len(todo)}] {p['pid']} ({p['category']})\n   >>> {text}")
            cmd = input("   Enter = record, s = skip, q = quit: ").strip().lower()
            if cmd == "q":
                return
            if cmd == "s":
                break
            audio, cue, stop_at = take(rec, p)
            lead = audio[:int(0.8 * SAMPLE_RATE)]
            peak = 20 * np.log10(max(float(np.max(np.abs(audio))) if len(audio) else 0, 1e-9))
            frames = [dbfs(audio[i:i + 8000]) for i in range(0, max(len(audio) - 8000, 1), 1600)]
            snr = max(frames) - dbfs(lead) if len(audio) > 8000 else None
            warn = " CLIPPING" if peak > -0.5 else " TOO QUIET?" if peak < -35 else ""
            print(f"   {len(audio) / SAMPLE_RATE:.1f}s, peak {peak:.0f} dBFS, floor {dbfs(lead):.0f} dBFS"
                  f"{f', ~SNR {snr:.0f} dB' if snr is not None else ''}{warn}")
            while True:
                act = input("   Enter = keep, r = redo, p = play, e = edit text: ").strip().lower()
                if act == "p":
                    sd.play(audio, SAMPLE_RATE)
                    sd.wait()
                    continue
                if act == "e":
                    text = input("   what was actually said: ").strip()
                    continue
                break
            if act == "r":
                text = p["text"]
                continue
            path = audio_dir / f"{uid}.wav"
            with wave.open(str(path), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(SAMPLE_RATE)
                w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
            ref = "" if p["category"] == "noise" else text
            row = {"id": uid, "audio": f"{SET}/{path.name}", "sha256": sha256(path), "rate": SAMPLE_RATE,
                   "duration_s": round(len(audio) / SAMPLE_RATE, 3), "segmented_by": "raw",
                   "speaker": args.speaker, "condition": args.condition, "pid": p["pid"],
                   "category": p["category"], "state": p["state"], "prompt": p["text"],
                   "speak_cue_s": round(cue, 3), "stop_pressed_s": round(stop_at, 3),
                   "peak_dbfs": round(peak, 1), "floor_dbfs": round(dbfs(lead), 1),
                   "snr_db": round(snr, 1) if snr is not None else None,
                   "mic": rec.device_name, "mic_rate": args.mic_rate, "channel": args.channel,
                   "recorded_at": datetime.now().isoformat(timespec="seconds")}
            with open(manifest, "a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            with open(refs, "a", newline="") as f:
                # Read from the prompt and confirmed by the speaker: verified, unless edited by ear later.
                note = "edited at recording" if text != p["text"] else "read from prompt"
                csv.writer(f, delimiter="\t").writerow(
                    [uid, ref, 1, args.speaker, args.condition, p["category"], p["state"], note])
            print(f"   saved {path.name}\n")
            break
    print("All prompts done for this speaker and condition.")


if __name__ == "__main__":
    main()
