
#!/usr/bin/env python3
"""
HCR Voice Node - sherpa-onnx Keyword Spotting

Windows / NVIDIA Jetson compatible.

Commands:
    python voice_node.py --simulate
    python voice_node.py --list-devices
    python voice_node.py --device reSpeaker
    python voice_node.py --device 1

Outputs JSON events to stdout.
Does NOT directly control robot motors.
"""

import argparse
import json
import queue
import sys
import threading

from pathlib import Path
from datetime import datetime, timezone


# ============================================================
# Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_NAME = (
    "sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20"
)

MODEL_DIR = BASE_DIR / "models" / MODEL_NAME
KEYWORDS_FILE = BASE_DIR / "keywords.txt"

SAMPLE_RATE = 16000
CHUNK_SIZE = 1600

STATES = {
    "IDLE",
    "LISTENING",
    "EXECUTING",
    "PAUSED",
}

WAKE_WORDS = {
    "NAILONG",
    "MILK_DRAGON",
}

END_WORDS = {
    "FINISH",
    "THANK_YOU",
}


# ============================================================
# Logging and events
# ============================================================

def log(message):
    print(message, file=sys.stderr, flush=True)


def emit(event, keyword, state):
    message = {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "source": "voice_kws",
        "event": event,
        "keyword": keyword,
        "state": state,
    }

    print(
        json.dumps(message, ensure_ascii=False),
        flush=True,
    )


# ============================================================
# Voice state machine
# ============================================================

class VoiceController:

    def __init__(self):
        self.state = "IDLE"

    def set_state(self, new_state):
        new_state = new_state.strip().upper()

        if new_state not in STATES:
            raise ValueError(
                f"Invalid state: {new_state}"
            )

        self.state = new_state
        log(f"[STATE] {self.state}")

    def on_keyword(self, keyword):
        keyword = (
            keyword.strip()
            .upper()
            .replace(" ", "_")
        )

        log(
            f"[KWS] {keyword} "
            f"(state={self.state})"
        )

        # Wake word
        if keyword in WAKE_WORDS:
            if self.state == "IDLE":
                self.state = "LISTENING"

                emit(
                    "WAKE",
                    keyword,
                    self.state,
                )
            return

        # Stop request
        if keyword == "STOP":
            if self.state == "EXECUTING":
                emit(
                    "STOP_REQUEST",
                    keyword,
                    self.state,
                )

            elif self.state == "LISTENING":
                emit(
                    "CANCEL_INTERACTION_REQUEST",
                    keyword,
                    self.state,
                )
            return

        # Listening for commands
        if self.state == "LISTENING":

            if keyword == "OKAY":
                emit(
                    "CONFIRM",
                    keyword,
                    self.state,
                )

            elif keyword in END_WORDS:
                emit(
                    "END_INTERACTION_REQUEST",
                    keyword,
                    self.state,
                )
            return

        # Robot paused
        if self.state == "PAUSED":

            if keyword == "OKAY":
                emit(
                    "RESUME_REQUEST",
                    keyword,
                    self.state,
                )

            elif keyword in END_WORDS:
                emit(
                    "CANCEL_TASK_REQUEST",
                    keyword,
                    self.state,
                )
            return


# ============================================================
# Microphone selection
# ============================================================

def choose_device(sd, device_arg, sample_rate):
    devices = sd.query_devices()

    if device_arg is None:
        index = sd.default.device[0]

        if index is None or index < 0:
            raise RuntimeError(
                "No default input microphone found"
            )

    elif str(device_arg).isdigit():
        index = int(device_arg)

    else:
        matches = []

        for i, device in enumerate(devices):
            if (
                device["max_input_channels"] > 0
                and device_arg.lower()
                in device["name"].lower()
            ):
                matches.append(i)

        if len(matches) != 1:
            raise RuntimeError(
                f"Matching devices: {matches}. "
                "Use --list-devices and specify an index."
            )

        index = matches[0]

    if (
        index < 0
        or index >= len(devices)
        or devices[index]["max_input_channels"] < 1
    ):
        raise RuntimeError(
            f"Invalid input device: {index}"
        )

    sd.check_input_settings(
        device=index,
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
    )

    return index, devices[index]["name"]


# ============================================================
# Console commands
# ============================================================

def console_worker(commands, stop_event):
    try:
        for line in sys.stdin:
            commands.put(line.strip())

            if stop_event.is_set():
                break

    except (OSError, ValueError):
        pass


def handle_command(
    command,
    controller,
    stop_event,
    simulate=False,
):
    if not command:
        return

    if command == ":quit":
        stop_event.set()
        return

    if command == ":help":
        log(
            "Commands: :state IDLE|LISTENING|"
            "EXECUTING|PAUSED, :quit"
        )
        return

    if command.lower().startswith(":state "):
        state = command.split(None, 1)[1]

        try:
            controller.set_state(state)
        except ValueError as error:
            log(str(error))

        return

    if simulate:
        controller.on_keyword(command)

    else:
        log(f"Unknown command: {command}")


# ============================================================
# KWS model initialization
# ============================================================

def create_spotter(sherpa_onnx, args):

    model_dir = args.model_dir.resolve()
    keywords_file = args.keywords.resolve()

    model_files = {
        "tokens": model_dir / "tokens.txt",
        "encoder": model_dir /
        "encoder-epoch-13-avg-2-chunk-16-left-64.onnx",
        "decoder": model_dir /
        "decoder-epoch-13-avg-2-chunk-16-left-64.onnx",
        "joiner": model_dir /
        "joiner-epoch-13-avg-2-chunk-16-left-64.onnx",
    }

    for path in [
        *model_files.values(),
        keywords_file,
    ]:
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing file: {path}"
            )

    return sherpa_onnx.KeywordSpotter(
        **{
            name: str(path)
            for name, path in model_files.items()
        },
        keywords_file=str(keywords_file),
        num_threads=2,
        max_active_paths=4,
        keywords_score=args.score,
        keywords_threshold=args.threshold,
        num_trailing_blanks=args.trailing_blanks,
        provider="cpu",
    )


# ============================================================
# Real-time KWS
# ============================================================

def run_kws(args):

    import numpy as np
    import sounddevice as sd
    import sherpa_onnx

    device_index, device_name = choose_device(
        sd,
        args.device,
        args.sample_rate,
    )

    log(f"[MIC] {device_index}: {device_name}")

    spotter = create_spotter(
        sherpa_onnx,
        args,
    )

    stream = spotter.create_stream()

    controller = VoiceController()

    commands = queue.Queue()
    stop_event = threading.Event()

    thread = threading.Thread(
        target=console_worker,
        args=(commands, stop_event),
        daemon=True,
    )
    thread.start()

    log("[READY] HCR Voice Node running")
    log("[INFO] Listening for keywords")
    log("[INFO] Press Ctrl+C to exit")
    log("[SAFETY] No motor commands are sent")

    try:
        with sd.InputStream(
            device=device_index,
            samplerate=args.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=args.chunk_size,
        ) as mic:

            while not stop_event.is_set():

                # Handle console input
                while not commands.empty():
                    command = commands.get_nowait()

                    handle_command(
                        command,
                        controller,
                        stop_event,
                    )

                if stop_event.is_set():
                    break

                # Read microphone audio
                samples, overflowed = mic.read(
                    args.chunk_size
                )

                if overflowed:
                    log("[WARN] Audio overflow")

                audio = np.asarray(
                    samples[:, 0],
                    dtype=np.float32,
                ).copy()

                # Feed KWS model
                stream.accept_waveform(
                    args.sample_rate,
                    audio,
                )

                while spotter.is_ready(stream):
                    spotter.decode_stream(stream)

                result = spotter.get_result(stream)

                # Support sherpa-onnx API versions
                if isinstance(result, str):
                    keyword = result
                else:
                    keyword = getattr(
                        result,
                        "keyword",
                        "",
                    )

                if keyword:
                    controller.on_keyword(keyword)
                    spotter.reset_stream(stream)

    except KeyboardInterrupt:
        log("[EXIT] Keyboard interrupt")

    finally:
        stop_event.set()
        log("[EXIT] Voice Node stopped")


# ============================================================
# Simulation
# ============================================================

def run_simulation():
    controller = VoiceController()
    stop_event = threading.Event()

    log("[SIMULATION] Started")
    log("Type MILK_DRAGON, STOP, OKAY, FINISH")
    log("Use :state EXECUTING to simulate movement")

    for line in sys.stdin:
        handle_command(
            line.strip(),
            controller,
            stop_event,
            simulate=True,
        )

        if stop_event.is_set():
            break


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="HCR KWS Voice Node"
    )

    parser.add_argument(
        "--simulate",
        action="store_true",
    )

    parser.add_argument(
        "--list-devices",
        action="store_true",
    )

    parser.add_argument(
        "--device",
        default=None,
    )

    parser.add_argument(
        "--sample-rate",
        type=int,
        default=SAMPLE_RATE,
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=CHUNK_SIZE,
    )

    parser.add_argument(
        "--model-dir",
        type=Path,
        default=MODEL_DIR,
    )

    parser.add_argument(
        "--keywords",
        type=Path,
        default=KEYWORDS_FILE,
    )

    parser.add_argument(
        "--score",
        type=float,
        default=2.0,
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.10,
    )

    parser.add_argument(
        "--trailing-blanks",
        type=int,
        default=1,
    )

    args = parser.parse_args()

    if args.list_devices:
        import sounddevice as sd

        print(sd.query_devices())
        print(
            "Default device:",
            sd.default.device,
        )
        return

    if args.simulate:
        run_simulation()
        return

    if args.sample_rate <= 0 or args.chunk_size <= 0:
        raise ValueError(
            "Sample rate and chunk size must be positive"
        )

    run_kws(args)


if __name__ == "__main__":

    try:
        main()

    except Exception as error:
        log(f"[ERROR] {error}")
        sys.exit(1)
