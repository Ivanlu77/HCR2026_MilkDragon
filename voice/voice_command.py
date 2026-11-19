"""Wake word -> record one spoken command -> English speech-to-text -> LLM plan (command_parser.py).

Run voice/download_models.py once first, then:
    python voice/voice_command.py --speaker default
"""
import argparse
import queue
import time
import wave
from datetime import datetime
from math import gcd

import numpy as np
import sherpa_onnx
import sounddevice as sd
from openwakeword.model import Model
from scipy.signal import resample_poly

import command_parser
from wake_test import (BLOCK_SIZE, DEVICE_HINT, MODEL_PATHS, MUTE_TAIL, SAMPLE_RATE, SOUND_DIR, THRESHOLD,
                       VOICE_DIR, find_device, load_wav, make_beep, output_rate)

ASR_DIR = VOICE_DIR / "models" / "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
VAD_MODEL = VOICE_DIR / "models" / "silero_vad.onnx"
RECORDINGS_DIR = VOICE_DIR / "recordings"
END_SILENCE = 0.8     # seconds of silence that ends a command
NO_SPEECH_TIMEOUT = 5.0
MAX_COMMAND = 10.0


def make_recognizer():
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(ASR_DIR / "encoder.int8.onnx"),
        decoder=str(ASR_DIR / "decoder.int8.onnx"),
        joiner=str(ASR_DIR / "joiner.int8.onnx"),
        tokens=str(ASR_DIR / "tokens.txt"),
        model_type="nemo_transducer",
        num_threads=4,
    )


def make_vad():
    config = sherpa_onnx.VadModelConfig()
    config.silero_vad.model = str(VAD_MODEL)
    config.silero_vad.min_silence_duration = END_SILENCE
    config.silero_vad.min_speech_duration = 0.25
    config.silero_vad.max_speech_duration = MAX_COMMAND
    config.sample_rate = SAMPLE_RATE
    return sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=MAX_COMMAND + 5)


def transcribe(recognizer, samples):
    stream = recognizer.create_stream()
    stream.accept_waveform(SAMPLE_RATE, samples)
    recognizer.decode_stream(stream)
    return stream.result.text.strip()


def save_recording(samples):
    RECORDINGS_DIR.mkdir(exist_ok=True)
    path = RECORDINGS_DIR / f"{datetime.now():%Y%m%d_%H%M%S}.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes((np.clip(samples, -1, 1) * 32767).astype(np.int16).tobytes())
    return path


def level_bar(block, speaking, elapsed):
    rms = float(np.sqrt(np.mean(block ** 2)))
    n = min(30, int(rms * 300))
    state = "SPEECH" if speaking else "......"
    print(f"\r  {elapsed:4.1f}s [{'#' * n:<30}] {state}", end="", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mic", help="input device index or name substring (default: reSpeaker, else system default)")
    parser.add_argument("--mic-rate", type=int, default=SAMPLE_RATE,
                        help="microphone capture rate in Hz (default: 16000)")
    parser.add_argument("--speaker", help="output device index or name substring, or 'default' "
                                          "(default: reSpeaker output, else system default)")
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    parser.add_argument("--no-save", action="store_true", help="don't keep recordings in voice/recordings/")
    parser.add_argument("--no-llm", action="store_true", help="only transcribe, don't turn the command into a plan")
    parser.add_argument("--llm", choices=command_parser.PROVIDERS, default="gemini")
    args = parser.parse_args()
    if args.mic_rate <= 0:
        parser.error("--mic-rate must be positive")
    command_parser.provider = args.llm

    def resolve(arg, kind):
        if arg == "default":
            return None
        if arg is not None and arg.isdigit():
            return int(arg)
        return find_device(arg or DEVICE_HINT, kind)

    mic = resolve(args.mic, "input")
    speaker = resolve(args.speaker, "output")
    rate = output_rate(speaker, SAMPLE_RATE)
    mic_info = sd.query_devices(mic if mic is not None else sd.default.device[0])
    print(f"Mic:     {mic_info['name']}")
    print(f"Speaker: {sd.query_devices(speaker if speaker is not None else sd.default.device[1])['name']} @ {rate} Hz")

    t = time.time()
    wake_model = Model(wakeword_models=[str(p) for p in MODEL_PATHS], inference_framework="onnx")
    recognizer = make_recognizer()
    vad = make_vad()
    print(f"Models loaded in {time.time() - t:.1f}s")

    beep = make_beep(rate)
    sounds = {name: load_wav(SOUND_DIR / f"{name}.wav", rate) if (SOUND_DIR / f"{name}.wav").exists() else beep
              for name in wake_model.models}

    blocks = queue.Queue()
    rate_divisor = gcd(SAMPLE_RATE, args.mic_rate)
    input_block_size = round(BLOCK_SIZE * args.mic_rate / SAMPLE_RATE)

    def on_audio(indata, frames, time_info, status):
        blocks.put(indata[:, 0].copy())

    print(f"\nSay a wake word ({', '.join(wake_model.models)}). Press Ctrl+C to stop.")
    mode = "wake"         # wake -> (wake sound) -> command -> wake
    muted_until = 0.0
    try:
        with sd.InputStream(samplerate=args.mic_rate, channels=min(2, mic_info["max_input_channels"]), dtype="int16",
                            device=mic, blocksize=input_block_size, callback=on_audio):
            while True:
                block = blocks.get()
                if args.mic_rate != SAMPLE_RATE:
                    samples = resample_poly(block.astype(np.float32), SAMPLE_RATE // rate_divisor,
                                            args.mic_rate // rate_divisor)
                    block = np.clip(np.rint(samples), -32768, 32767).astype(np.int16)
                now = time.monotonic()
                # Ignore the mic while a wake sound plays so it can't trigger itself or end up in the command.
                if now < muted_until:
                    continue
                if muted_until:
                    muted_until = 0.0
                    if mode == "command":
                        vad.reset()
                        command_start = now
                        heard_speech = False
                        print("Speak your command now...")

                if mode == "wake":
                    scores = wake_model.predict(block)
                    name, score = max(scores.items(), key=lambda kv: kv[1])
                    if score >= args.threshold:
                        print(f"\nWake word: {name} (score {score:.3f})")
                        sd.play(sounds[name], rate, device=speaker)
                        muted_until = now + len(sounds[name]) / rate + MUTE_TAIL
                        mode = "command"
                    continue

                samples = block.astype(np.float32) / 32768
                vad.accept_waveform(samples)
                speaking = vad.is_speech_detected()
                heard_speech = heard_speech or speaking
                elapsed = now - command_start
                level_bar(samples, speaking, elapsed)

                if vad.empty():  # VAD hasn't closed a speech segment yet
                    if elapsed < MAX_COMMAND and (heard_speech or elapsed < NO_SPEECH_TIMEOUT):
                        continue
                    vad.flush()  # out of time: take whatever was said so far
                    if vad.empty():
                        print("\nNo command heard, going back to sleep.")
                        mode = "wake"
                        wake_model.reset()
                        continue

                command = np.array(vad.front.samples, dtype=np.float32)
                vad.reset()
                t = time.time()
                text = transcribe(recognizer, command)
                print(f"\n  heard {len(command) / SAMPLE_RATE:.1f}s, transcribed in {time.time() - t:.2f}s")
                if not args.no_save:
                    print(f"  saved {save_recording(command).relative_to(VOICE_DIR.parent)}")
                print(f'  >>> "{text}"' if text else "  >>> (nothing recognised)")
                if text and not args.no_llm:
                    command_parser.handle(text)

                mode = "wake"
                wake_model.reset()
                while not blocks.empty():  # drop audio that queued up while transcribing
                    blocks.get_nowait()
                print(f"\nSay a wake word ({', '.join(wake_model.models)}).")
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
