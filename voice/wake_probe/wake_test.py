import argparse
import json
from array import array
from datetime import datetime
from math import log10
from pathlib import Path
from time import monotonic
import wave


ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20"
MODEL_SUFFIX = "epoch-13-avg-2-chunk-16-left-64.onnx"


def listen():
    parser = argparse.ArgumentParser(description="Test bilingual wake words.")
    parser.add_argument("--devices", action="store_true", help="List audio devices")
    parser.add_argument("--device", type=int, help="Microphone device index")
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument("--keywords", type=Path, default=ROOT / "keywords.txt")
    parser.add_argument("--seconds", type=float, help="Stop microphone test after this duration")
    parser.add_argument("--wav", type=Path, help="Test a mono 16-bit PCM WAV file")
    parser.add_argument("--levels", action="store_true", help="Show microphone input peak once per second")
    args = parser.parse_args()

    if args.devices:
        import sounddevice as sd

        print(sd.query_devices())
        return
    if not 0 < args.threshold <= 1:
        parser.error("--threshold must be in (0, 1]")
    if args.seconds is not None and (args.seconds <= 0 or args.wav):
        parser.error("--seconds must be positive and only applies to microphone tests")
    if args.levels and args.wav:
        parser.error("--levels only applies to microphone tests")

    paths = {
        "tokens": MODEL / "tokens.txt",
        "keywords_file": args.keywords,
        **{
            part: MODEL / f"{part}-{MODEL_SUFFIX}"
            for part in ("encoder", "decoder", "joiner")
        },
    }
    for path in paths.values():
        if not path.is_file():
            parser.error(f"missing file: {path}")

    import sherpa_onnx

    spotter = sherpa_onnx.KeywordSpotter(
        **{name: str(path) for name, path in paths.items()},
        num_threads=1,
        provider="cpu",
        keywords_threshold=args.threshold,
    )
    stream = spotter.create_stream()
    counts = {}

    def decode():
        while spotter.is_ready(stream):
            spotter.decode_stream(stream)
            result = spotter.get_result(stream)
            if result:
                counts[result] = counts.get(result, 0) + 1
                timestamp = datetime.now().isoformat(timespec="milliseconds")
                print(f"{timestamp} Wake detected: {result}", flush=True)
                spotter.reset_stream(stream)

    try:
        if args.wav:
            with wave.open(str(args.wav), "rb") as wav:
                if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
                    parser.error("--wav requires mono 16-bit PCM")
                rate = wav.getframerate()
                while chunk := wav.readframes(max(1, rate // 10)):
                    stream.accept_waveform(rate, [sample / 32768 for sample in array("h", chunk)])
                    decode()
                stream.accept_waveform(rate, [0.0] * (rate // 2))
                stream.input_finished()
                decode()
        else:
            import sounddevice as sd

            try:
                device = sd.query_devices(args.device, "input")
                rate = int(device["default_samplerate"])
                with sd.RawInputStream(device=args.device, samplerate=rate, channels=1, dtype="float32") as mic:
                    print(f"Listening on {device['name']} ({rate} Hz). Press Ctrl+C to stop.", flush=True)
                    started = monotonic()
                    next_report = started + 1
                    peak = 0.0
                    while args.seconds is None or monotonic() - started < args.seconds:
                        samples, overflowed = mic.read(max(1, rate // 10))
                        if overflowed:
                            print("Microphone overflow. Repeat the affected trial.", flush=True)
                        waveform = array("f")
                        waveform.frombytes(bytes(samples))
                        if args.levels:
                            peak = max(peak, max(map(abs, waveform)))
                            now = monotonic()
                            if now >= next_report:
                                level = 20 * log10(max(peak, 1e-6))
                                print(f"Mic peak: {level:.0f} dBFS", flush=True)
                                next_report = now + 1
                                peak = 0.0
                        stream.accept_waveform(rate, waveform.tolist())
                        decode()
            except (sd.PortAudioError, ValueError) as error:
                parser.exit(1, f"Microphone error: {error}\nUse --devices to list inputs, then select one with --device.\n")
    except KeyboardInterrupt:
        pass

    print("Detections:", json.dumps(counts, ensure_ascii=False))


if __name__ == "__main__":
    listen()
