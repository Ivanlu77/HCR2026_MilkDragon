import argparse
import queue
import time
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd

VOICE_DIR = Path(__file__).resolve().parent
MODEL_PATHS = [VOICE_DIR / "MilkDragon.onnx", VOICE_DIR / "hey_nailong.onnx"]
# Drop <model name>.wav here (e.g. sounds/MilkDragon.wav) to play it on wake;
# otherwise a short beep is played.
SOUND_DIR = VOICE_DIR / "sounds"
THRESHOLD = 0.20
SAMPLE_RATE = 16000
BLOCK_SIZE = 1280
DEVICE_HINT = "reSpeaker"
MUTE_TAIL = 0.3  # extra seconds to stay deaf after a wake sound ends (room echo)


def find_device(hint, kind):
    """Index of the first device whose name contains hint and has kind ('input'/'output') channels."""
    for i, d in enumerate(sd.query_devices()):
        if hint.lower() in d["name"].lower() and d[f"max_{kind}_channels"] > 0:
            return i
    return None


def output_rate(device, preferred):
    """Use preferred if the device accepts it (WDM-KS does not resample), else its native rate."""
    try:
        sd.check_output_settings(device=device, samplerate=preferred)
        return preferred
    except sd.PortAudioError:
        return int(sd.query_devices(device if device is not None else sd.default.device[1])["default_samplerate"])


def resample(audio, src, dst):
    if src == dst:
        return audio
    n = int(len(audio) * dst / src)
    return np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)


def make_beep(rate, freq=880, seconds=0.15):
    t = np.arange(int(rate * seconds)) / rate
    fade = np.minimum(1, np.minimum(t, t[-1] - t) / 0.01)
    return (0.4 * np.sin(2 * np.pi * freq * t) * fade).astype(np.float32)


def load_wav(path, rate):
    with wave.open(str(path)) as w:
        assert w.getsampwidth() == 2, f"{path}: only 16-bit PCM wav is supported"
        audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        audio = audio.reshape(-1, w.getnchannels()).mean(axis=1) / 32768
        return resample(audio.astype(np.float32), w.getframerate(), rate)


def main():
    from openwakeword.model import Model

    parser = argparse.ArgumentParser()
    parser.add_argument("--mic", help="input device index or name substring (default: reSpeaker, else system default)")
    parser.add_argument("--speaker", help="output device index or name substring, or 'default' "
                                          "(default: reSpeaker output, else system default)")
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    args = parser.parse_args()

    def resolve(arg, kind):
        if arg == "default":
            return None
        if arg is not None and arg.isdigit():
            return int(arg)
        return find_device(arg or DEVICE_HINT, kind)

    mic = resolve(args.mic, "input")
    speaker = resolve(args.speaker, "output")
    rate = output_rate(speaker, SAMPLE_RATE)
    print(f"Mic:     {sd.query_devices(mic if mic is not None else sd.default.device[0])['name']}")
    print(f"Speaker: {sd.query_devices(speaker if speaker is not None else sd.default.device[1])['name']} @ {rate} Hz")

    wake_model = Model(wakeword_models=[str(p) for p in MODEL_PATHS], inference_framework="onnx")
    beep = make_beep(rate)
    sounds = {name: load_wav(SOUND_DIR / f"{name}.wav", rate) if (SOUND_DIR / f"{name}.wav").exists() else beep
              for name in wake_model.models}

    # Callback stream: the reSpeaker only shows up under WDM-KS on Windows, which has no blocking read.
    blocks = queue.Queue()

    def on_audio(indata, frames, time, status):
        if status:
            print(status)
        blocks.put(indata[:, 0].copy())

    print(f"Listening for {', '.join(wake_model.models)}... Press Ctrl+C to stop.")
    try:
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=min(2, sd.query_devices(mic if mic is not None else sd.default.device[0])["max_input_channels"]), dtype="int16",
                            device=mic, blocksize=BLOCK_SIZE, callback=on_audio):
            muted_until = 0.0
            while True:
                block = blocks.get()
                # Ignore the mic while a wake sound plays so it can't trigger itself.
                if time.monotonic() < muted_until:
                    continue
                if muted_until:
                    wake_model.reset()
                    muted_until = 0.0
                scores = wake_model.predict(block)
                name, score = max(scores.items(), key=lambda kv: kv[1])
                if score >= args.threshold:
                    print(f"Wake word detected: {name} (score {score:.3f})")
                    sd.play(sounds[name], rate, device=speaker)
                    muted_until = time.monotonic() + len(sounds[name]) / rate + MUTE_TAIL
    except KeyboardInterrupt:
        print("\nStopped listening.")


if __name__ == "__main__":
    main()
