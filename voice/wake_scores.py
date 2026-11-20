"""Measure the peak scores of both wake-word models for each spoken attempt."""

import argparse
import queue
from math import ceil, gcd

import numpy as np
import sounddevice as sd
from openwakeword.model import Model
from scipy.signal import resample_poly

from wake_test import BLOCK_SIZE, DEVICE_HINT, MODEL_PATHS, SAMPLE_RATE, THRESHOLD, find_device


def score_attempt(model, mic, mic_rate, seconds):
    blocks = queue.Queue()
    model.reset()
    peaks = dict.fromkeys(model.models, 0.0)
    input_block_size = round(BLOCK_SIZE * mic_rate / SAMPLE_RATE)
    rate_divisor = gcd(mic_rate, SAMPLE_RATE)
    channels = min(2, sd.query_devices(mic, "input")["max_input_channels"])

    def on_audio(indata, frames, time_info, status):
        blocks.put(indata[:, 0].copy())

    with sd.InputStream(device=mic, samplerate=mic_rate, channels=channels,
                        dtype="int16", blocksize=input_block_size, callback=on_audio):
        print("Speak one wake phrase now.", flush=True)
        for _ in range(ceil(seconds * mic_rate / input_block_size)):
            block = blocks.get(timeout=2)
            if mic_rate != SAMPLE_RATE:
                samples = resample_poly(block.astype(np.float32), SAMPLE_RATE // rate_divisor,
                                        mic_rate // rate_divisor)
                block = np.clip(np.rint(samples), -32768, 32767).astype(np.int16)
            for name, score in model.predict(block).items():
                peaks[name] = max(peaks[name], float(score))
    return peaks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mic", help="input device index, name substring, or 'default'")
    parser.add_argument("--mic-rate", type=int, default=SAMPLE_RATE, help="input sample rate in Hz")
    parser.add_argument("--seconds", type=float, default=3.0, help="duration of each attempt")
    args = parser.parse_args()
    if args.mic_rate < 1000 or not np.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--mic-rate must be at least 1000 Hz and --seconds must be positive and finite")

    mic = None
    if args.mic != "default":
        if args.mic and args.mic.isdigit():
            mic = int(args.mic)
        else:
            mic = find_device(args.mic or DEVICE_HINT, "input")
            if mic is None and args.mic:
                parser.error(f"input device not found: {args.mic}")

    model = Model(wakeword_models=[str(path) for path in MODEL_PATHS], inference_framework="onnx")
    attempt = 1
    try:
        while True:
            input("\nPress Enter to start an attempt (Ctrl+C to exit). ")
            peaks = score_attempt(model, mic, args.mic_rate, args.seconds)
            scores = " | ".join(f"{name}: {score:.4f}" for name, score in peaks.items())
            print(f"Attempt {attempt}: {scores}  (threshold: {THRESHOLD:.2f})")
            attempt += 1
    except (KeyboardInterrupt, EOFError):
        print("\nStopped.")
    except queue.Empty:
        parser.exit(1, "\nNo audio arrived from the selected microphone.\n")
    except (sd.PortAudioError, ValueError) as error:
        parser.exit(1, f"\nCould not capture audio: {error}\n")


if __name__ == "__main__":
    main()
