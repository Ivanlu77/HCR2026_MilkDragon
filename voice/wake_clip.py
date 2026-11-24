"""Wake-word check on a finished stretch of speech: 奶龙 / Milk Dragon or neither.

The bilingual KWS Zipformer's encoder (frozen) turns the clip into features, and two logistic-regression heads
(wake_heads.npz, trained by train_wake_heads.py in the 2026-11-23 wake pilot) score 奶龙 and Milk Dragon. It looks
at a whole clip, so it runs on the short stretches of speech the voice loop's VAD cuts out, not on every block.

Feature extraction is the pilot's ZipformerFeatures, taking samples instead of a file path. It has to stay exactly
the same as in training, or the heads no longer fit.
"""
from pathlib import Path

import numpy as np

VOICE_DIR = Path(__file__).resolve().parent
MODEL_DIR = VOICE_DIR / "models" / "sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20"
MODEL_SUFFIX = "epoch-13-avg-2-chunk-16-left-64.onnx"
WEIGHTS = VOICE_DIR / "wake_heads.npz"
KEYWORDS = VOICE_DIR / "wake_clip_keywords.txt"
RATE = 16000


def speech_region(samples):
    """Cut the clip down to where it is loud, with 1/8 s either side (as in training)."""
    frame = RATE // 50
    count = samples.size // frame
    if not count:
        return samples
    blocks = samples[: count * frame].reshape(count, frame)
    rms = np.sqrt(np.mean(blocks ** 2, axis=1))
    active = np.flatnonzero(rms >= max(0.002, 0.15 * rms.max()))
    if not active.size:
        return samples
    start = max(0, int(active[0]) * frame - RATE // 8)
    end = (int(active[-1]) + 1) * frame + RATE // 8
    return samples[start:end]


class WakeClip:
    """Score a float32 16 kHz clip for each wake word."""

    def __init__(self, weights=WEIGHTS, model_dir=MODEL_DIR, threshold=None):
        import onnxruntime as ort
        import sherpa_onnx

        encoder = model_dir / f"encoder-{MODEL_SUFFIX}"
        for path in (weights, encoder, model_dir / "tokens.txt", KEYWORDS):
            if not Path(path).is_file():
                raise FileNotFoundError(f"wake clip check: missing {path}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(encoder), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        metadata = self.session.get_modelmeta().custom_metadata_map
        self.window = int(metadata["T"])
        self.advance = int(metadata["decode_chunk_len"])
        features, *state_inputs = self.session.get_inputs()
        self.input_name = features.name
        self.feature_dim = int(features.shape[2])
        self.initial_state = {
            item.name: np.zeros([dim if isinstance(dim, int) else 1 for dim in item.shape],
                                dtype=np.int64 if item.type == "tensor(int64)" else np.float32)
            for item in state_inputs
        }
        # Only its feature frontend (fbank) is used, the same one as in training.
        self.frontend = sherpa_onnx.KeywordSpotter(
            tokens=str(model_dir / "tokens.txt"), encoder=str(encoder),
            decoder=str(model_dir / f"decoder-{MODEL_SUFFIX}"), joiner=str(model_dir / f"joiner-{MODEL_SUFFIX}"),
            keywords_file=str(KEYWORDS), num_threads=1, provider="cpu")
        with np.load(weights, allow_pickle=False) as heads:
            self.mean = heads["mean"]
            self.scale = heads["scale"]
            self.coefficients = heads["coefficients"]
            self.intercepts = heads["intercepts"]
            self.words = tuple(str(word) for word in heads["words"])
            self.threshold = float(heads["threshold"]) if threshold is None else threshold

    def features(self, samples):
        samples = speech_region(np.asarray(samples, dtype=np.float32))
        padded = np.pad(samples, (RATE // 10, RATE // 5))
        frame_shift = RATE // 100
        frame_count = (padded.size + frame_shift // 2) // frame_shift
        offsets = range(0, frame_count, self.advance)
        # Right context for the last encoder chunk.
        minimum = (offsets[-1] + self.window + 2) * frame_shift
        padded = np.pad(padded, (0, max(0, minimum - padded.size)))
        stream = self.frontend.create_stream()
        stream.accept_waveform(RATE, padded.tolist())
        stream.input_finished()
        state = self.initial_state
        encoded = []
        for offset in offsets:
            segment = np.asarray(stream.get_frames(offset, self.window), dtype=np.float32)
            segment = segment.reshape(1, self.window, self.feature_dim)
            output, *updated = self.session.run(None, {self.input_name: segment, **state})
            state = dict(zip(self.initial_state, updated))
            encoded.append(output[0])
        sequence = np.concatenate(encoded)
        sections = np.array_split(sequence, 4, axis=0)
        return np.concatenate([*(part.mean(axis=0) for part in sections), sequence.std(axis=0)])

    def scores(self, samples):
        """Return {word: probability} for the clip."""
        normalized = (self.features(samples) - self.mean) / self.scale
        logits = normalized @ self.coefficients.T + self.intercepts
        probabilities = 1 / (1 + np.exp(-np.clip(logits, -60, 60)))
        return dict(zip(self.words, probabilities.tolist()))

    def detect(self, samples):
        """Return (word, probability) if the clip is a wake word, else (None, best probability)."""
        scores = self.scores(samples)
        word = max(scores, key=scores.get)
        return (word if scores[word] >= self.threshold else None), scores[word]


if __name__ == "__main__":
    import sys
    import time
    import wave

    clip = WakeClip()
    for path in sys.argv[1:]:
        with wave.open(path, "rb") as w:
            assert w.getnchannels() == 1 and w.getsampwidth() == 2 and w.getframerate() == RATE, path
            audio = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
        t = time.monotonic()
        print(path, clip.scores(audio), f"{(time.monotonic() - t) * 1000:.0f} ms")
