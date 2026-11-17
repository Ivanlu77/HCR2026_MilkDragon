"""The per-source odometry tracks integrate body velocity correctly."""
import math

from mlkdrg_control.odom_paths import integrate


def test_straight_ahead_keeps_heading():
    x, y, yaw = integrate((0.0, 0.0, 0.0), 0.2, 0.0, 0.0, 5.0)
    assert math.isclose(x, 1.0)
    assert math.isclose(y, 0.0, abs_tol=1e-12)
    assert yaw == 0.0


def test_sideways_velocity_follows_the_heading():
    # Facing +y, moving to the robot's left goes towards -x.
    x, y, _ = integrate((0.0, 0.0, math.pi / 2), 0.0, 0.1, 0.0, 1.0)
    assert math.isclose(x, -0.1)
    assert math.isclose(y, 0.0, abs_tol=1e-12)


def test_full_circle_returns_to_the_start():
    pose = (0.0, 0.0, 0.0)
    steps = 2000
    for _ in range(steps):
        pose = integrate(pose, 0.3, 0.0, 2 * math.pi / 10, 10 / steps)
    assert math.hypot(pose[0], pose[1]) < 1e-3
    assert math.isclose(pose[2], 2 * math.pi)
