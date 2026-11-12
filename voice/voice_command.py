"""Wake word -> answer and turn to the speaker -> record one spoken command -> English speech-to-text -> LLM plan.

Run voice/download_models.py once first, then:
    python voice/voice_command.py --speaker default                       # local mic, no direction, no turn
    python voice/voice_command.py --audio-source xvf                      # mic and direction from sound_localization/server.py
"""
import argparse
import json
import queue
import sys
import time
import wave
from datetime import datetime

import numpy as np
import sherpa_onnx
import sounddevice as sd
from openwakeword.model import Model

import command_parser
from wake_response import SimulatedTurn, WakeResponse, build_wake_event
from wake_test import (BLOCK_SIZE, DEVICE_HINT, MODEL_PATHS, MUTE_TAIL, SAMPLE_RATE, SOUND_DIR, THRESHOLD,
                       VOICE_DIR, find_device, load_wav, make_beep, output_rate)
from xvf_client import DirectionHistory, XvfClient, check_health

ASR_DIR = VOICE_DIR / "models" / "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
VAD_MODEL = VOICE_DIR / "models" / "silero_vad.onnx"
RECORDINGS_DIR = VOICE_DIR / "recordings"
END_SILENCE = 0.8     # seconds of silence that ends a command
NO_SPEECH_TIMEOUT = 5.0
MAX_COMMAND = 10.0
CUE_TAIL = 0.1        # seconds to stay deaf after the "speak now" beep; short so the first word isn't cut off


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


def build_parser():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--mic", help="input device index or name substring (default: reSpeaker, else system default)")
    parser.add_argument("--speaker", help="output device index or name substring, or 'default' "
                                          "(default: reSpeaker output, else system default)")
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    parser.add_argument("--no-save", action="store_true", help="don't keep recordings in voice/recordings/")
    parser.add_argument("--no-llm", action="store_true", help="only transcribe, don't turn the command into a plan")
    parser.add_argument("--llm", choices=command_parser.PROVIDERS, default="gemini")
    parser.add_argument("--audio-source", choices=["local", "xvf"], default="local",
                        help="xvf: audio and direction from sound_localization/server.py (--mic is then ignored)")
    parser.add_argument("--xvf-url", default="http://127.0.0.1:8765")
    parser.add_argument("--doa-sign", type=int, choices=[1, -1], default=1,
                        help="-1 if the mounted mic array's angle runs clockwise")
    parser.add_argument("--min-doa-confidence", type=float, default=0.5, help="below this the robot doesn't turn")
    parser.add_argument("--turn-speed", type=float, default=60.0, help="deg/s of the simulated turn")
    return parser


def main():
    parser = argparse.ArgumentParser(parents=[build_parser()])
    args = parser.parse_args()
    run(args, SimulatedTurn(args.turn_speed))


def run(args, turner, on_event=None):
    """The voice loop. turner.turn(yaw_rad) turns the robot. on_event(name, **data) is told what happens:
    If it returns "ask" for a "command" event, the robot asks the user to repeat and listens again.
    wake, listening, command, no_command."""
    on_event = on_event or (lambda name, **data: None)
    command_parser.provider = args.llm
    use_xvf = args.audio_source == "xvf"

    def resolve(arg, kind):
        if arg == "default":
            return None
        if arg is not None and arg.isdigit():
            return int(arg)
        return find_device(arg or DEVICE_HINT, kind)

    speaker = resolve(args.speaker, "output")
    rate = output_rate(speaker, SAMPLE_RATE)
    if use_xvf:
        try:
            status = check_health(args.xvf_url)
        except RuntimeError as e:
            sys.exit(str(e))
        print(f"Mic:     {args.xvf_url} ({status})")
        if status != "ok":
            print("         No direction telemetry right now: the robot won't turn until it comes back.")
    else:
        mic = resolve(args.mic, "input")
        mic_info = sd.query_devices(mic if mic is not None else sd.default.device[0])
        print(f"Mic:     {mic_info['name']}")
    print(f"Speaker: {sd.query_devices(speaker if speaker is not None else sd.default.device[1])['name']} @ {rate} Hz")

    t = time.time()
    wake_model = Model(wakeword_models=[str(p) for p in MODEL_PATHS], inference_framework="onnx")
    recognizer = make_recognizer()
    vad = make_vad()
    print(f"Models loaded in {time.time() - t:.1f}s")

    beep = make_beep(rate)
    # Played to ask the user to say it again. sounds/ask.wav if there is one, else two low beeps.
    ask_path = SOUND_DIR / "ask.wav"
    ask_sound = load_wav(ask_path, rate) if ask_path.exists() else np.concatenate(
        [make_beep(rate, freq=440), np.zeros(int(rate * 0.12), dtype=np.float32), make_beep(rate, freq=440)])
    sounds = {name: load_wav(SOUND_DIR / f"{name}.wav", rate) if (SOUND_DIR / f"{name}.wav").exists() else beep
              for name in wake_model.models}

    blocks = queue.Queue()

    def on_audio(indata, frames, time_info, status):
        blocks.put(indata[:, 0].copy())

    directions = DirectionHistory(sign=args.doa_sign) if use_xvf else None
    if use_xvf:
        audio = XvfClient(args.xvf_url, blocks, BLOCK_SIZE, directions)
    else:
        audio = sd.InputStream(samplerate=SAMPLE_RATE, channels=min(2, mic_info["max_input_channels"]), dtype="int16",
                               device=mic, blocksize=BLOCK_SIZE, callback=on_audio)

    print(f"\nSay a wake word ({', '.join(wake_model.models)}). Press Ctrl+C to stop.")
    mode = "wake"         # wake -> respond (answer + turn) -> (beep) -> command -> wake
    response = None

    def heard_wake_word(block, now):
        """Return the answer in progress if this block completes a wake word, else None."""
        scores = wake_model.predict(block)
        name, score = max(scores.items(), key=lambda kv: kv[1])
        if score < args.threshold:
            return None
        print(f"\nWake word: {name} (score {score:.3f})")
        direction = directions.estimate(now) if directions else None
        frame_id = directions.frame_id if directions else ""
        event = build_wake_event(name, direction, frame_id)
        print(f"  wake event: {json.dumps(event)}")
        turn_to = direction.yaw_rad if direction and direction.confidence >= args.min_doa_confidence else None
        if use_xvf and turn_to is None:
            print("  [turn] skipped: no reliable direction")
        if on_event("wake", event=event, turn_to=turn_to) == "ignore":
            # Nobody is waiting for a wake word: no answer, no beep, no recording.
            print("  [wake] ignored")
            wake_model.reset()
            return None
        sd.play(sounds[name], rate, device=speaker)
        # sd.play can take ~0.5 s to open the device, so time the answer from when it returns.
        ack_end = time.monotonic() + len(sounds[name]) / rate + MUTE_TAIL
        return WakeResponse(ack_end, turner, turn_to)

    try:
        with audio:
            while True:
                block = blocks.get()
                now = time.monotonic()
                if directions:
                    # Only the user's speech counts: not our own voice or a turn in progress. Readings during the
                    # command are kept too: the robot has stopped by then, so they show where the user is now.
                    directions.set_listening(response is None and mode in ("wake", "command"))
                # Ignore the mic during the answer, the turn and the beep so none of them can trigger the wake word
                # or end up in the command. The beep tells the user the robot has finished and is listening.
                if response is not None:
                    if not response.done(now):
                        continue
                    response = None
                    if mode == "respond":
                        sd.play(beep, rate, device=speaker)
                        response = WakeResponse(time.monotonic() + len(beep) / rate + CUE_TAIL)
                        mode = "command"
                        continue
                    if mode == "command":
                        vad.reset()
                        wake_model.reset()  # forget the wake word that started this, so it cannot count twice
                        command_start = now
                        heard_speech = False
                        print("Speak your command now...")
                        on_event("listening")

                if mode == "wake":
                    response = heard_wake_word(block, now)
                    if response is not None:
                        mode = "respond"
                    continue

                # A wake word instead of a command: the user is calling again, usually because the robot is not
                # facing them. Answer it like the first one, so the robot can turn again and then listen afresh.
                response = heard_wake_word(block, now)
                if response is not None:
                    mode = "respond"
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
                        on_event("no_command")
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
                # Where the user was while giving the command: about 0 if the turn faced them.
                spoken = len(command) / SAMPLE_RATE + END_SILENCE
                user_direction = directions.estimate(now, window=spoken) if directions else None
                plan = command_parser.handle(text) if text and not args.no_llm else None
                wanted = on_event("command", text=text, plan=plan, user_direction=user_direction)
                if wanted == "ask":
                    # Noise, or words that are not a command: ask, then beep and listen again.
                    print("  [ask] not understood: asking the user to repeat")
                    sd.play(ask_sound, rate, device=speaker)
                    response = WakeResponse(time.monotonic() + len(ask_sound) / rate + MUTE_TAIL)
                    mode = "respond"
                    while not blocks.empty():  # drop audio that queued up while transcribing
                        blocks.get_nowait()
                    continue

                mode = "wake"
                wake_model.reset()
                while not blocks.empty():  # drop audio that queued up while transcribing
                    blocks.get_nowait()
                print(f"\nSay a wake word ({', '.join(wake_model.models)}).")
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
