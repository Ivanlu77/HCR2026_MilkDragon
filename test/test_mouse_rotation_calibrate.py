import math

import pytest

from mlkdrg_control.mouse_rotation_calibrate import (
    fit_rotation, fit_steps, reject_outliers, step_changes, unwrap,
)


def test_unwrap_keeps_counting_past_half_turn():
    assert unwrap(-3.1, 3.1) == pytest.approx(math.tau - 3.1)
    assert unwrap(0.2, 0.1) == pytest.approx(0.2)


def test_fit_recovers_slope_direction_and_offset():
    # Mouse 2 beside mouse 1 to the left: rotation sweeps it along -forward.
    k = 1850.0
    stops = [(a, -k * a + 40, 3.0) for a in (0.0, 1.5, 3.1, 4.7, 6.3)]
    result = fit_rotation(stops)
    assert result['k'] == pytest.approx(-k)
    assert result['k_left'] == pytest.approx(0.0, abs=1e-9)
    assert abs(result['sweep_deg']) == pytest.approx(180.0)
    assert result['rms_deg'] == pytest.approx(0.0, abs=1e-9)


def test_fit_reports_noise_in_degrees():
    k = 1000.0
    noise = [0, 10, -10, 10, -10]
    stops = [(a, k * a + n, 0.0)
             for a, n in zip((0.0, 1.0, 2.0, 3.0, 4.0), noise)]
    result = fit_rotation(stops)
    assert result['k'] == pytest.approx(k, rel=0.02)
    assert 0.1 < result['rms_deg'] < 1.0


def test_step_fit_survives_one_compass_jump():
    k, step = 2600.0, math.radians(97.7)
    angles = [i * step for i in range(9)]
    angles[1] -= math.radians(170)  # compass glitch on the first stop
    stops = [(a, k * i * step, -0.13 * k * i * step)
             for i, a in enumerate(angles)]
    wheel = [i * math.radians(90.4) for i in range(9)]
    kept, rejected, ratio = reject_outliers(step_changes(stops, wheel))
    assert len(rejected) == 2 and len(kept) == 6
    assert ratio == pytest.approx(97.7 / 90.4)
    result = fit_steps(kept)
    assert abs(result['k']) == pytest.approx(math.hypot(k, 0.13 * k))
    assert result['rms_deg'] == pytest.approx(0.0, abs=1e-6)
