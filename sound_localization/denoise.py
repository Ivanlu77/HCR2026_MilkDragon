"""Small causal STFT suppressor for a low-latency mono speech stream.

This is a conservative spectral gate, not a speaker-separation model. It uses
only the XVF capture channel selected by the caller and keeps the input phase.
"""
from __future__ import annotations

import cmath
import math


def _fft(values: list[complex], inverse: bool = False) -> list[complex]:
    n = len(values)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            values[i], values[j] = values[j], values[i]
    length = 2
    sign = 1 if inverse else -1
    while length <= n:
        root = cmath.exp(sign * 2j * math.pi / length)
        half = length >> 1
        for start in range(0, n, length):
            factor = 1 + 0j
            for offset in range(half):
                even = values[start + offset]
                odd = factor * values[start + offset + half]
                values[start + offset] = even + odd
                values[start + offset + half] = even - odd
                factor *= root
        length <<= 1
    if inverse:
        scale = 1.0 / n
        return [value * scale for value in values]
    return values


class StreamingSpectralDenoiser:
    """Causal 512-point, 50%-overlap spectral gate at the device's 16 kHz rate."""

    def __init__(self, frame_size: int = 512, strength: float = 1.45,
                 minimum_gain: float = 0.16):
        if frame_size != 512:
            raise ValueError("The real-time visualizer expects a 512-sample frame")
        self.size = frame_size
        self.hop = frame_size // 2
        self.strength = strength
        self.minimum_gain = minimum_gain
        self.window = [math.sqrt(0.5 - 0.5 * math.cos(2 * math.pi * i / frame_size))
                       for i in range(frame_size)]
        self.input = [0.0] * self.hop
        self.overlap = [0.0] * frame_size
        self.norm = [0.0] * frame_size
        self.noise = [None] * (frame_size // 2 + 1)
        self.gains = [1.0] * (frame_size // 2 + 1)
        self.bands = 48

    def _band_view(self, values):
        result = []
        bins = len(values)
        for band in range(self.bands):
            low = max(1, int((bins - 1) * (band / self.bands) ** 2))
            high = max(low + 1, int((bins - 1) * ((band + 1) / self.bands) ** 2) + 1)
            magnitude = sum(values[low:min(high, bins)]) / max(1, min(high, bins) - low)
            magnitude /= self.size
            result.append(min(1.0, math.log1p(magnitude) / math.log(32769.0)))
        return result

    def _frame(self, active_speech: bool):
        spectrum = _fft([complex(self.input[i] * self.window[i], 0.0)
                         for i in range(self.size)])
        magnitudes = [abs(spectrum[i]) for i in range(self.size // 2 + 1)]
        raw_bands = self._band_view(magnitudes)
        proposed = []
        for i, magnitude in enumerate(magnitudes):
            estimate = self.noise[i]
            if estimate is None:
                # Start gently even if a speaker is already active on startup.
                estimate = magnitude * 0.18
                self.noise[i] = estimate
            elif not active_speech:
                # Adapt only during device-reported non-speech periods.
                estimate = 0.94 * estimate + 0.06 * magnitude
                self.noise[i] = estimate
            ratio = estimate / max(magnitude, 1.0)
            proposed.append(max(self.minimum_gain, min(1.0, 1.0 - self.strength * ratio)))
        smooth = []
        for i in range(len(proposed)):
            local = sum(proposed[max(0, i - 1):min(len(proposed), i + 2)]) / len(proposed[max(0, i - 1):min(len(proposed), i + 2)])
            gain = 0.72 * self.gains[i] + 0.28 * local
            smooth.append(gain)
        self.gains = smooth
        for i in range(self.size // 2 + 1):
            spectrum[i] *= smooth[i]
            if i and i < self.size // 2:
                spectrum[self.size - i] = spectrum[i].conjugate()
        filtered = _fft(spectrum, inverse=True)
        for i in range(self.size):
            self.overlap[i] += filtered[i].real * self.window[i]
            self.norm[i] += self.window[i] * self.window[i]
        output = [self.overlap[i] / max(self.norm[i], 1e-5) for i in range(self.hop)]
        self.overlap = self.overlap[self.hop:] + [0.0] * self.hop
        self.norm = self.norm[self.hop:] + [0.0] * self.hop
        return output, raw_bands, self._band_view(magnitudes_with_gain(magnitudes, smooth))

    def process(self, samples, active_speech: bool = False):
        """Return one delayed mono output of equal length plus input/output spectrogram columns."""
        self.input.extend(float(sample) for sample in samples)
        output, raw_columns, enhanced_columns = [], [], []
        while len(self.input) >= self.size:
            frame_out, raw_spec, enhanced_spec = self._frame(active_speech)
            output.extend(frame_out)
            raw_columns.append(raw_spec)
            enhanced_columns.append(enhanced_spec)
            del self.input[:self.hop]
        # With the initial half-frame of padding, every input sample produces
        # exactly one output sample after a fixed 16 ms algorithmic delay.
        if len(output) != len(samples):
            raise RuntimeError(f"Denoiser framing mismatch ({len(output)} output, {len(samples)} input)")
        clipped = [max(-32768, min(32767, int(round(value)))) for value in output]
        return clipped, raw_columns, enhanced_columns


def magnitudes_with_gain(magnitudes, gains):
    return [value * gains[index] for index, value in enumerate(magnitudes)]
