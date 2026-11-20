
from pathlib import Path

import numpy as np
import sounddevice as sd
import sherpa_onnx

# Paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = (
    BASE_DIR
    / "models"
    / "sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20"
)

KEYWORDS_FILE = BASE_DIR / "keywords.txt"

# Model configuration
spotter = sherpa_onnx.KeywordSpotter(
    tokens=str(MODEL_DIR / "tokens.txt"),
    encoder=str(
        MODEL_DIR / "encoder-epoch-13-avg-2-chunk-16-left-64.onnx"
    ),
    decoder=str(
        MODEL_DIR / "decoder-epoch-13-avg-2-chunk-16-left-64.onnx"
    ),
    joiner=str(
        MODEL_DIR / "joiner-epoch-13-avg-2-chunk-16-left-64.onnx"
    ),
    keywords_file=str(KEYWORDS_FILE),
    num_threads=2,
    max_active_paths=4,
    keywords_score=2.0,
    keywords_threshold=0.10,
    num_trailing_blanks=1,
    provider="cpu",
)

SAMPLE_RATE = 16000
CHUNK_SIZE = 1600  # 100 ms

stream = spotter.create_stream()

print("KWS ready!")
print("Listening for:")
print("  Nailong / Milk Dragon")
print("  Stop / Okay / Finish / Thank You")
print("Press Ctrl+C to exit.\n")

try:
    with sd.InputStream(
        device=1,
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=CHUNK_SIZE,
    ) as mic:

        while True:
            samples, overflowed = mic.read(CHUNK_SIZE)

            if overflowed:
                print("Warning: audio overflow")

            audio = np.asarray(samples[:, 0]).copy()
            rms = np.sqrt(np.mean(audio ** 2))

            stream.accept_waveform(SAMPLE_RATE, audio)

            while spotter.is_ready(stream):
                spotter.decode_stream(stream)

            result = spotter.get_result(stream)

            if result:
                print(f"Detected: {result}", flush=True)
                spotter.reset_stream(stream)

except KeyboardInterrupt:
    print("\nKWS stopped.")

except Exception as e:
    print(f"Error: {e}")
    raise
