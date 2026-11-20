"""Tests for turn control and heading estimation."""

import math

from mlkdrg_control import base_turn

import pytest


def test_turn_rate_is_capped_and_floored():
    """The rate stays between the minimum and maximum."""
    assert base_turn.turn_rate(math.pi) == pytest.approx(base_turn.MAX_RATE)
    assert base_turn.turn_rate(-0.01) == pytest.approx(-base_turn.MIN_RATE)


def test_turn_rate_sign_follows_the_error():
    """A positive error turns left, a negative one right."""
    assert base_turn.turn_rate(0.2) > 0
    assert base_turn.turn_rate(-0.2) < 0


def simulate_turn(target_deg, start_deg=0.0, rate_scale=1.0, period=0.02):
    """Run the turn loop against an ideal base; return (turned, seconds)."""
    heading = math.radians(start_deg)
    target = math.radians(target_deg)
    progress = base_turn.TurnProgress(heading, target)
    limit = base_turn.turn_timeout(target)
    elapsed = 0.0
    while elapsed < limit:
        error = progress.update(heading)
        if abs(error) <= base_turn.TOLERANCE:
            break
        rate = base_turn.turn_rate(error) * rate_scale
        heading = base_turn.wrap(heading + rate * period)
        elapsed += period
    return math.degrees(progress.turned), elapsed


def test_left_turn_reaches_the_target():
    """A 90 degree turn ends within tolerance."""
    turned, _ = simulate_turn(90)
    assert turned == pytest.approx(90, abs=2.5)


def test_right_turn_across_plus_minus_180():
    """Crossing the wrap point does not confuse the turn."""
    turned, _ = simulate_turn(-60, start_deg=-170)
    assert turned == pytest.approx(-60, abs=2.5)


def test_turn_beyond_half_a_revolution():
    """A 270 degree turn goes the long way round as asked."""
    turned, _ = simulate_turn(270)
    assert turned == pytest.approx(270, abs=2.5)


def test_slow_base_still_gets_there():
    """A base turning at half the commanded rate still arrives."""
    turned, _ = simulate_turn(45, rate_scale=0.5)
    assert turned == pytest.approx(45, abs=2.5)


def test_stuck_base_runs_out_of_time():
    """A base that does not move uses the whole time allowance."""
    turned, elapsed = simulate_turn(90, rate_scale=0.0)
    assert turned == pytest.approx(0.0)
    assert elapsed >= base_turn.turn_timeout(math.radians(90)) - 0.05


def test_rebase_does_not_count_a_heading_jump():
    """A jump of the heading reference is not rotation."""
    progress = base_turn.TurnProgress(0.0, math.radians(90))
    progress.update(math.radians(10))
    progress.rebase(math.radians(130))
    progress.update(math.radians(140))
    assert math.degrees(progress.turned) == pytest.approx(20)


def test_estimator_uses_wheels_alone_without_a_compass():
    """With no compass the heading is the wheel heading."""
    estimator = base_turn.HeadingEstimator()
    assert estimator.heading() is None
    estimator.add_wheel(0.0, 0.0)
    estimator.add_wheel(0.1, 0.3)
    assert estimator.heading() == pytest.approx(0.3)
    assert estimator.source(0.1) == 'wheels'


def test_estimator_carries_a_late_compass_reading_forward():
    """A compass reading 200 ms old is advanced by the wheel turn since."""
    estimator = base_turn.HeadingEstimator()
    # Wheels turn at 1 rad/s; their zero is 0.5 rad off the compass.
    for step in range(11):
        estimator.add_wheel(step * 0.1, step * 0.1)
    # Compass measured at t=0.8 (wheels read 0.8), received at t=1.0.
    estimator.add_compass(0.8, 1.3, now=1.0)
    assert estimator.heading() == pytest.approx(1.5)
    assert estimator.source(1.0) == 'compass+wheels'
    assert estimator.epoch == 1


def test_estimator_corrects_wheel_slip_gradually():
    """Later compass readings pull the heading without a jump."""
    estimator = base_turn.HeadingEstimator(blend=0.5)
    estimator.add_wheel(0.0, 0.0)
    estimator.add_compass(0.0, 0.0, now=0.0)
    # The wheels claim 0.2 rad but the compass says the robot is at 0.1.
    estimator.add_wheel(0.1, 0.2)
    estimator.add_compass(0.1, 0.1, now=0.1)
    assert estimator.heading() == pytest.approx(0.15)
    assert estimator.epoch == 1


def test_estimator_falls_back_when_the_compass_stops():
    """A silent compass leaves the wheels driving the heading."""
    estimator = base_turn.HeadingEstimator(compass_timeout_s=1.0)
    estimator.add_wheel(0.0, 0.0)
    estimator.add_compass(0.0, 1.0, now=0.0)
    estimator.add_wheel(5.0, 0.5)
    assert estimator.source(5.0) == 'wheels'
    # The last offset is kept, so the heading does not jump back.
    assert estimator.heading() == pytest.approx(1.5)
    # When the compass returns it is taken outright and counted.
    estimator.add_compass(5.0, 2.0, now=5.0)
    assert estimator.heading() == pytest.approx(2.0)
    assert estimator.epoch == 2


def test_estimator_takes_another_compass_outright():
    """After forget_compass the next reading sets the offset, no blend."""
    estimator = base_turn.HeadingEstimator(blend=0.3)
    estimator.add_wheel(0.0, 0.0)
    estimator.add_compass(0.0, 1.0, now=0.0)
    estimator.forget_compass()
    assert estimator.source(0.0) == 'wheels'
    # The heading keeps the old offset until the new compass speaks.
    assert estimator.heading() == pytest.approx(1.0)
    estimator.add_compass(0.1, -0.5, now=0.1)
    assert estimator.heading() == pytest.approx(-0.5)
    assert estimator.epoch == 2
