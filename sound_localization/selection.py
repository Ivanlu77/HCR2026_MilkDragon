"""Host-side direction filtering and safe single-channel selection."""
from __future__ import annotations

import math
import time


def wrap_degrees(value: float) -> float:
    return value % 360.0


def angular_delta(target: float, current: float) -> float:
    return (target - current + 180.0) % 360.0 - 180.0


class CircularFilter:
    def __init__(self, alpha: float = 0.24, max_speed_deg_s: float = 120.0):
        self.alpha = alpha
        self.max_speed_deg_s = max_speed_deg_s
        self.value: float | None = None
        self.updated: float | None = None

    def update(self, degrees: float, now: float | None = None) -> float:
        now = time.monotonic() if now is None else now
        if not math.isfinite(degrees):
            return self.value if self.value is not None else float("nan")
        degrees = wrap_degrees(degrees)
        if self.value is None:
            self.value, self.updated = degrees, now
            return degrees
        dt = max(0.01, min(1.0, now - (self.updated or now)))
        difference = angular_delta(degrees, self.value)
        step = max(-self.max_speed_deg_s * dt,
                   min(self.max_speed_deg_s * dt, difference * self.alpha))
        self.value = wrap_degrees(self.value + step)
        self.updated = now
        return self.value


def channel_quality(rms: float, clipped_fraction: float) -> float:
    """Simple host heuristic; never treats device speech-energy as a probability."""
    return max(0.0, rms) * max(0.0, 1.0 - 2.0 * min(0.5, clipped_fraction))


def choose_channel(rms_values: list[float], clipped: list[float], mode: str = "auto") -> int:
    if mode == "left":
        return 0
    if mode == "right":
        return 1
    if len(rms_values) != 2 or len(clipped) != 2:
        return 0
    return 0 if channel_quality(rms_values[0], clipped[0]) >= channel_quality(rms_values[1], clipped[1]) else 1


def target_matches(target: float | None, direction: float | None,
                   tolerance: float = 45.0) -> bool:
    if target is None or direction is None:
        return True
    return abs(angular_delta(target, direction)) <= tolerance


def confidence_from_energy(energy: float) -> float:
    """Map vendor speech-energy to a bounded display heuristic (not a probability)."""
    energy = max(0.0, energy)
    return energy / (energy + 1000.0)
