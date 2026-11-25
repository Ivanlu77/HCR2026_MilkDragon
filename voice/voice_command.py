"""Wake word -> answer and turn to the speaker -> record one spoken command -> English speech-to-text -> LLM plan.

openWakeWord detects Milk Dragon and Nailong. Sherpa KWS listens for Stop
and tray confirmations on the same microphone stream.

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
from math import gcd

import numpy as np
import sherpa_onnx
import sounddevice as sd
from openwakeword.model import Model

import command_parser
from keyword_spotter import create_spotter
from scipy.signal import resample_poly
from wake_clip import WakeClip
from wake_response import SimulatedTurn, WakeResponse, build_wake_event
from wake_test import (BLOCK_SIZE, DEVICE_HINT, MODEL_PATHS, MUTE_TAIL, SAMPLE_RATE, SOUND_DIR, THRESHOLD,
                       VOICE_DIR, find_device, load_wav, make_beep, output_rate)
from xvf_client import DirectionHistory, XvfClient, check_health

ASR_DIR = VOICE_DIR / "models" / "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
VAD_MODEL = VOICE_DIR / "models" / "silero_vad.onnx"
RECORDINGS_DIR = VOICE_DIR / "recordings"
# Speech-to-text threads. Two keep a short command at about a second on the
# Jetson while leaving the other cores to navigation; it runs for every
# short stretch of speech heard, noise included.
ASR_THREADS = 2
END_SILENCE = 0.8     # seconds of silence that ends a command
NO_SPEECH_TIMEOUT = 5.0
MAX_COMMAND = 10.0
CUE_TAIL = 0.1        # seconds to stay deaf after the "speak now" beep; short so the first word isn't cut off
TTS_DIR = VOICE_DIR / "models" / "vits-piper-en_US-amy-low"
KWS_MODEL = VOICE_DIR / "models" / "sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20"
HANDOVER_THRESHOLD = 0.35
HANDOVER_WORDS = {"OKAY": "okay", "FINISH": "finish", "THANK_YOU": "thank you"}
# The clip check (wake_clip.py, --no-wake-clip to leave it off) looks at each short stretch of speech heard while
# waiting for a wake word. Its words -> the openWakeWord model whose answer sound is played and whose name the wake
# event carries (so "nailong" from the clip asks for a look like hey_nailong does).
CLIP_SOUNDS = {"nailong": "hey_nailong", "milk_dragon": "MilkDragon"}
CLIP_SILENCE = 0.3    # a short stretch of speech ends sooner than a command
CLIP_MAX = 3.0        # longer speech than this is not a wake word: not checked
LIVE_WINDOW = 0.5     # seconds of direction readings behind the live direction the console shows


def make_recognizer():
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(ASR_DIR / "encoder.int8.onnx"),
        decoder=str(ASR_DIR / "decoder.int8.onnx"),
        joiner=str(ASR_DIR / "joiner.int8.onnx"),
        tokens=str(ASR_DIR / "tokens.txt"),
        model_type="nemo_transducer",
        num_threads=ASR_THREADS,
    )


def make_vad():
    config = sherpa_onnx.VadModelConfig()
    config.silero_vad.model = str(VAD_MODEL)
    config.silero_vad.min_silence_duration = END_SILENCE
    config.silero_vad.min_speech_duration = 0.25
    config.silero_vad.max_speech_duration = MAX_COMMAND
    config.sample_rate = SAMPLE_RATE
    return sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=MAX_COMMAND + 5)


def make_clip_vad():
    config = sherpa_onnx.VadModelConfig()
    config.silero_vad.model = str(VAD_MODEL)
    config.silero_vad.min_silence_duration = CLIP_SILENCE
    config.silero_vad.min_speech_duration = 0.2
    config.silero_vad.max_speech_duration = CLIP_MAX
    config.sample_rate = SAMPLE_RATE
    return sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=30)


def make_tts():
    """Return the speech synthesiser, or None when piper-tts or its voice model is not installed."""
    model = TTS_DIR / "en_US-amy-low.onnx"
    if not model.exists():
        return None
    try:
        from piper import PiperVoice
    except ImportError:
        return None
    return PiperVoice.load(str(model))


def synthesize(tts, text, rate):
    """Speech for text as float32 samples at the speaker's rate."""
    chunks = list(tts.synthesize(text))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    samples = np.concatenate([chunk.audio_float_array for chunk in chunks]).astype(np.float32)
    made_at = chunks[0].sample_rate
    if made_at != rate and len(samples):
        positions = np.arange(int(len(samples) * rate / made_at)) * made_at / rate
        samples = np.interp(positions, np.arange(len(samples)), samples).astype(np.float32)
    return samples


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
    parser.add_argument("--mic-rate", type=int, default=SAMPLE_RATE,
                        help="local microphone capture rate in Hz (default: 16000)")
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    parser.add_argument("--no-wake-clip", action="store_true",
                        help="don't check each short stretch of speech for 奶龙 / Milk Dragon (wake_clip.py)")
    parser.add_argument("--wake-clip-threshold", type=float, default=None,
                        help="probability the clip check needs (default: the one saved with its weights)")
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
    wake, listening, command, no_command. Also: "ready" gives it say(text), which speaks and returns when done;
    "stop" reports an emergency keyword in any mode; "handover" offers tray confirmations.
    "listen_check" is asked for every block while listening for a command: "stop" ends the listening (the
    command was decided another way, e.g. by gaze); "hold" keeps listening past the no-speech timeout; "look"
    waits for a look instead of words: no voice detection and no speech-to-text, so the CPU is free (on_event
    ends it with "stop")."""
    on_event = on_event or (lambda name, **data: None)
    command_parser.provider = args.llm
    use_xvf = args.audio_source == "xvf"
    mic_rate = SAMPLE_RATE if use_xvf else getattr(args, "mic_rate", SAMPLE_RATE)
    if mic_rate <= 0:
        raise ValueError("Microphone capture rate must be positive")
    rate_divisor = gcd(SAMPLE_RATE, mic_rate)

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
    wake_model = Model(wakeword_models=[str(path) for path in MODEL_PATHS],
                       inference_framework="onnx")
    spotter = create_spotter(sherpa_onnx, argparse.Namespace(
        model_dir=KWS_MODEL, keywords=VOICE_DIR / "handover_keywords.txt",
        score=1.0, threshold=HANDOVER_THRESHOLD, trailing_blanks=1,
    ))
    stream = spotter.create_stream()
    recognizer = make_recognizer()
    vad = make_vad()
    tts = make_tts()
    wake_clip = None
    if not args.no_wake_clip:
        try:
            wake_clip = WakeClip(threshold=args.wake_clip_threshold)
        except Exception as e:  # missing files or packages: the other two wake paths still work
            print(f"Wake clip check off: {e}")
    print(f"Models loaded in {time.time() - t:.1f}s" + ("" if tts else " (no speech model: the robot will not talk)"))
    clip_vad = None
    if wake_clip is not None:
        print(f"Wake clip check: {', '.join(wake_clip.words)} at probability >= {wake_clip.threshold:.2f}")
        clip_vad = make_clip_vad()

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
        on_event("audio", source=audio)  # so the caller can pause it (set_paused) while nothing is listened for
    else:
        audio = sd.InputStream(samplerate=mic_rate, channels=min(2, mic_info["max_input_channels"]), dtype="int16",
                               device=mic, blocksize=round(BLOCK_SIZE * mic_rate / SAMPLE_RATE),
                               callback=on_audio)

    def say(text):
        """Speak, and come back when it has been said. The caller drops what the mic heard meanwhile."""
        if tts is None or not text:
            return
        try:
            sd.play(synthesize(tts, text, rate), rate, device=speaker)
            sd.wait()
        except Exception as e:  # talking must never stop the robot listening
            print(f"  [say] failed: {e}")

    on_event("ready", say=say)
    print(f"\nSay an openWakeWord wake word ({', '.join(wake_model.models)}). Press Ctrl+C to stop.")
    mode = "wake"         # wake -> respond (answer + turn) -> (beep) -> command -> wake
    response = None
    deaf = False          # the last block was skipped (on_event("deaf"))
    def detect_keyword(samples):
        stream.accept_waveform(SAMPLE_RATE, samples)
        while spotter.is_ready(stream):
            spotter.decode_stream(stream)
        result = spotter.get_result(stream)
        keyword = result if isinstance(result, str) else getattr(result, "keyword", "")
        if keyword:
            spotter.reset_stream(stream)
        return keyword

    def detect_wake_word(samples, now):
        """Return (model name, score) when this block completes a wake word, else None."""
        audio = np.clip(np.rint(samples * 32768), -32768, 32767).astype(np.int16)
        scores = {word: float(value) for word, value in wake_model.predict(audio).items()}
        name = max(scores, key=scores.get)
        score = scores[name]
        # For the console's wake-word test: every score, and where the sound is coming from right now.
        on_event("score", word=name, score=score, scores=scores,
                 direction=directions.estimate(now, LIVE_WINDOW) if directions else None)
        # Each model may have its own threshold (args.thresholds, set by the voice node); the others use
        # args.threshold. Of the models past their threshold, the one furthest past it wins.
        thresholds = getattr(args, "thresholds", None) or {}
        margins = {word: value - thresholds.get(word, args.threshold) for word, value in scores.items()}
        name = max(margins, key=margins.get)
        if margins[name] >= 0:
            wake_model.reset()
            return name, round(scores[name], 3)
        return None

    def clip_wake(samples):
        """Return (model name, probability) when a short stretch of speech this block completes is a wake word
        to the clip check, else None (always None with the check off)."""
        if clip_vad is None:
            return None
        clip_vad.accept_waveform(samples)
        found = None
        while not clip_vad.empty():
            segment = np.array(clip_vad.front.samples, dtype=np.float32)
            clip_vad.pop()
            if found or len(segment) > CLIP_MAX * SAMPLE_RATE:
                continue
            try:
                word, probability = wake_clip.detect(segment)
            except Exception as e:  # a failed check must not stop the robot listening
                print(f"  [wake clip] failed: {e}")
                continue
            print(f"  [wake clip] {word or 'no wake word'} ({probability:.2f})")
            if word:
                name = CLIP_SOUNDS.get(word)
                found = (name if name in sounds else next(iter(sounds)), round(float(probability), 3))
                print(f"\nWake word by clip check: {word} (probability {probability:.3f})")
        return found

    def heard_wake_word(name, now, score=None, by="model"):
        # Audio still queued behind this block: when the CPU is busy the loop runs late, and the wake word was
        # said that long before now. Direction readings are stamped when they arrive, so look back that far.
        backlog = blocks.qsize() * BLOCK_SIZE / SAMPLE_RATE
        direction = directions.estimate(now - backlog) if directions else None
        frame_id = directions.frame_id if directions else ""
        event = build_wake_event(name, direction, frame_id)
        event.update(score=score, by=by, backlog_s=round(backlog, 2),
                     dropped_blocks=getattr(audio, "dropped", None))
        print(f"  wake event: {json.dumps(event)}")
        turn_to = direction.yaw_rad if direction and direction.confidence >= args.min_doa_confidence else None
        if use_xvf and turn_to is None:
            print("  [turn] skipped: no reliable direction")
        if on_event("wake", event=event, turn_to=turn_to, score=score, by=by,
                    samples=direction.samples if direction else 0) == "ignore":
            # Nobody is waiting for a wake word: no answer, no beep, no recording.
            print("  [wake] ignored")
            spotter.reset_stream(stream)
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
                    directions.set_listening(response is None and mode in ("wake", "command"))
                # Nothing to listen for at all (the robot drives and the stop word is off then): skip even the
                # keyword spotter. "wake" with no answer pending is the only mode this applies to.
                if mode == "wake" and response is None and on_event("deaf"):
                    if not deaf:
                        deaf = True
                        wake_model.reset()
                        spotter.reset_stream(stream)
                    continue
                deaf = False
                samples = block.astype(np.float32) / 32768
                if mic_rate != SAMPLE_RATE:
                    samples = resample_poly(samples, SAMPLE_RATE // rate_divisor,
                                            mic_rate // rate_divisor)
                keyword = detect_keyword(samples)
                if keyword == "STOP":
                    on_event("stop", text="stop")
                    sd.stop()
                    wake_model.reset()
                    response, mode = None, "wake"
                    vad.reset()
                    continue
                if response is None and keyword in HANDOVER_WORDS:
                    if on_event("handover", text=HANDOVER_WORDS[keyword]):
                        mode = "wake"
                        wake_model.reset()
                        vad.reset()
                        continue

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
                        wake_model.reset()
                        command_start = now
                        heard_speech = False
                        print("Speak your command now...")
                        on_event("listening")

                if mode == "wake":
                    if on_event("paused"):
                        wake_model.reset()
                        if clip_vad is not None:
                            clip_vad.reset()
                        continue
                    found, by = detect_wake_word(samples, now), "model"
                    clipped = clip_wake(samples) if response is None else None
                    if found is None and clipped is not None:
                        found, by = clipped, "clip"
                        wake_model.reset()
                    if found is None:
                        continue
                    if clip_vad is not None:
                        clip_vad.reset()
                    response = heard_wake_word(found[0], now, found[1], by)
                    if response is not None:
                        mode = "respond"
                    continue

                # A wake word instead of a command: the user is calling again, usually because the robot is not
                # facing them. Answer it like the first one, so the robot can turn again and then listen afresh.
                found = detect_wake_word(samples, now)
                if found and (response := heard_wake_word(found[0], now, found[1])) is not None:
                    mode = "respond"
                    continue

                check = on_event("listen_check")
                if check == "stop":
                    print("\nDecided without words: stop listening.")
                    mode = "wake"
                    vad.reset()
                    wake_model.reset()
                    spotter.reset_stream(stream)
                    continue
                if check == "look":
                    continue  # the wake word asked for a look: words are not listened to

                vad.accept_waveform(samples)
                speaking = vad.is_speech_detected()
                heard_speech = heard_speech or speaking
                elapsed = now - command_start
                level_bar(samples, speaking, elapsed)

                if vad.empty():  # VAD hasn't closed a speech segment yet
                    if elapsed < MAX_COMMAND and (heard_speech or elapsed < NO_SPEECH_TIMEOUT):
                        continue
                    if check == "hold" and not heard_speech:
                        continue
                    vad.flush()  # out of time: take whatever was said so far
                    if vad.empty():
                        print("\nNo command heard, going back to sleep.")
                        on_event("no_command")
                        mode = "wake"
                        wake_model.reset()
                        spotter.reset_stream(stream)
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
                # When the words were said, in unix seconds (what the robot saw meanwhile, e.g. gaze, lines up).
                said_end = t - END_SILENCE
                spoken_at = (said_end - len(command) / SAMPLE_RATE, said_end)
                wanted = on_event("command", text=text, plan=plan, user_direction=user_direction,
                                  spoken_at=spoken_at)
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
                spotter.reset_stream(stream)
                while not blocks.empty():  # drop audio that queued up while transcribing
                    blocks.get_nowait()
                print(f"\nSay an openWakeWord wake word ({', '.join(wake_model.models)}).")
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
