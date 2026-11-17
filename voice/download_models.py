"""Download the models voice/ needs (not kept in git: the ASR model is ~650 MB).

    pip install openwakeword sounddevice numpy onnxruntime sherpa-onnx
    python voice/download_models.py
"""
import tarfile
import urllib.request
from pathlib import Path

import openwakeword.utils

MODELS_DIR = Path(__file__).resolve().parent / "models"
RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"
VAD = "silero_vad.onnx"
ASR = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
TTS_RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models"
TTS = "vits-piper-en_US-amy-low"   # the robot's voice (~65 MB)


def download(url, dest):
    print(f"Downloading {url}")
    urllib.request.urlretrieve(url, dest)


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    # openWakeWord's shared feature models (melspectrogram/embedding), no built-in wake words
    openwakeword.utils.download_models(model_names=["__none__"])

    if not (MODELS_DIR / VAD).exists():
        download(f"{RELEASES}/{VAD}", MODELS_DIR / VAD)

    if not (MODELS_DIR / ASR).exists():
        archive = MODELS_DIR / f"{ASR}.tar.bz2"
        download(f"{RELEASES}/{ASR}.tar.bz2", archive)
        with tarfile.open(archive) as tar:
            tar.extractall(MODELS_DIR, filter="data")
        archive.unlink()

    if not (MODELS_DIR / TTS).exists():
        archive = MODELS_DIR / f"{TTS}.tar.bz2"
        download(f"{TTS_RELEASES}/{TTS}.tar.bz2", archive)
        with tarfile.open(archive) as tar:
            tar.extractall(MODELS_DIR, filter="data")
        archive.unlink()

    print(f"Models ready in {MODELS_DIR}")


if __name__ == "__main__":
    main()
