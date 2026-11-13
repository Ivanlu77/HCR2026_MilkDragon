"""Unit tests for the speaker_turn helpers (no ROS graph needed)."""

import math

from mlkdrg_control.speaker_turn import speaker_yaw, turn_rate, wrap
import pytest


def test_wrap_range():
    """Angles wrap into (-pi, pi]."""
    assert wrap(0.0) == 0.0
    assert wrap(math.pi) == pytest.approx(math.pi)
    assert wrap(-math.pi) == pytest.approx(math.pi)
    assert wrap(3 * math.pi / 2) == pytest.approx(-math.pi / 2)


def test_speaker_yaw_maps_service_azimuth_to_ros_yaw():
    """Service azimuth [0, 2pi) becomes anticlockwise ROS yaw."""
    left = {'valid': True, 'azimuth_rad': math.radians(90)}
    right = {'valid': True, 'azimuth_rad': math.radians(270)}
    assert speaker_yaw(left) == pytest.approx(math.radians(90))
    # 270 degrees in the service is 90 degrees to the right: turn clockwise.
    assert speaker_yaw(right) == pytest.approx(math.radians(-90))


def test_speaker_yaw_sign_flips_a_mirrored_array():
    """doa_sign=-1 corrects an array whose angle runs clockwise."""
    left_on_mirrored = {'valid': True, 'azimuth_rad': math.radians(270)}
    assert speaker_yaw(left_on_mirrored, sign=-1) == pytest.approx(
        math.radians(90))


@pytest.mark.parametrize('tracking', [
    None,
    {},
    {'valid': False, 'azimuth_rad': 1.0},
    {'valid': True, 'azimuth_rad': None},
    {'valid': True, 'azimuth_rad': 'x'},
    {'valid': True, 'azimuth_rad': float('nan')},
])
def test_speaker_yaw_rejects_unusable_replies(tracking):
    """Invalid or missing directions never produce a turn."""
    assert speaker_yaw(tracking) is None


def test_turn_rate_direction_limits_and_stop():
    """Rate has the error's sign, is clamped, floored, and stops."""
    args = {'kp': 1.5, 'max_rate': 0.6, 'min_rate': 0.15,
            'tolerance': math.radians(4)}
    assert turn_rate(math.radians(90), **args) == pytest.approx(0.6)
    assert turn_rate(math.radians(-90), **args) == pytest.approx(-0.6)
    # Near the target the floor keeps it moving instead of stalling.
    assert turn_rate(math.radians(5), **args) == pytest.approx(0.15)
    assert turn_rate(math.radians(3), **args) == 0.0


def test_stable_direction_accepts_a_steady_talker():
    """Readings clustered around one bearing give their circular mean."""
    from mlkdrg_control.speaker_turn import stable_direction
    yaws = [math.radians(d) for d in (175, 178, -179, 180, -177)]
    mean = stable_direction(yaws, math.radians(20))
    assert abs(wrap(mean - math.pi)) < math.radians(2)


def test_stable_direction_rejects_scattered_noise():
    """Noise flagged as speech jumps around and must not trigger a turn."""
    from mlkdrg_control.speaker_turn import stable_direction
    yaws = [math.radians(d) for d in (-157, -114, -86, 168, 164)]
    assert stable_direction(yaws, math.radians(20)) is None
    assert stable_direction([], math.radians(20)) is None


def test_speaker_yaw_energy_gate():
    """A speech flag with too little vendor speech energy is ignored."""
    quiet = {'valid': True, 'azimuth_rad': 1.0, 'speech_energy': 1000.0}
    loud = {'valid': True, 'azimuth_rad': 1.0, 'speech_energy': 5e5}
    assert speaker_yaw(quiet, min_energy=2e5) is None
    assert speaker_yaw({'valid': True, 'azimuth_rad': 1.0},
                       min_energy=2e5) is None
    assert speaker_yaw(loud, min_energy=2e5) == pytest.approx(1.0)
    assert speaker_yaw(quiet) == pytest.approx(1.0)


def test_speaker_yaw_scale_stretches_bearing():
    """doa_scale corrects an array that under-reports off-axis angles."""
    left = {'valid': True, 'azimuth_rad': math.radians(60)}
    assert speaker_yaw(left, scale=1.5) == pytest.approx(math.radians(90))
    behind = {'valid': True, 'azimuth_rad': math.radians(150)}
    # 150 * 1.5 = 225 wraps to -135.
    assert speaker_yaw(behind, scale=1.5) == pytest.approx(math.radians(-135))
