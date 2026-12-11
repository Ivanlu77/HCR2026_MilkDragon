"""
Three-wheel omnidirectional kinematics and planar pose integration.

The robot has three tangentially mounted wheels. Each wheel contributes a
tangential speed that depends on the body velocity ``(vx, vy, wz)``:

``v_i = cos(a_i) * vx + sin(a_i) * vy + R * wz``

where ``a_i`` is the wheel's mounting angle and ``R`` is the base radius.
Stacking the three rows gives a square matrix, so forward kinematics for
odometry is the matrix inverse of the drive's inverse kinematics. Keeping
both directions in one module guarantees they stay consistent.

Angles are radians, distances metres, and wheel speeds are *tangential*
ground speeds in metres per second unless a name says otherwise.
"""

import math

import numpy as np

# STS3215 magnetic encoder counts per output-shaft revolution.
TICKS_PER_REVOLUTION = 4096

# Below this |dtheta| the closed-form SE(2) terms lose precision to
# cancellation, so the Taylor expansions are used instead.
_SMALL_ANGLE = 1e-9


def wheel_matrix(angles, base_radius):
    """
    Build the body-velocity to wheel-speed matrix for the given layout.

    :param angles: three wheel mounting angles in radians.
    :param base_radius: distance from the base centre to each wheel, metres.
    :returns: a ``(3, 3)`` array whose rows map ``(vx, vy, wz)`` to the
        tangential speed of one wheel.
    :raises ValueError: if the layout is degenerate or not invertible.
    """
    angles = [float(angle) for angle in angles]
    if len(angles) != 3 or not all(math.isfinite(a) for a in angles):
        raise ValueError('Exactly three finite wheel angles are required')
    if not math.isfinite(base_radius) or base_radius <= 0:
        raise ValueError('base_radius must be positive and finite')

    matrix = np.array(
        [[math.cos(a), math.sin(a), base_radius] for a in angles],
        dtype=float,
    )

    # A singular (or near-singular) layout cannot be inverted for odometry,
    # and would also mean the drive cannot produce every body velocity.
    if not math.isfinite(np.linalg.cond(matrix)) or \
            np.linalg.cond(matrix) > 1e6:
        raise ValueError('Wheel layout is degenerate; check angles')
    return matrix


def body_to_wheel(matrix, velocity):
    """Return the three wheel tangential speeds for a body velocity."""
    twist = np.asarray(velocity, dtype=float)
    if twist.shape != (3,) or not np.isfinite(twist).all():
        raise ValueError('velocity must be a finite (vx, vy, wz)')
    return matrix @ twist


def wheel_to_body(inverse_matrix, wheel_speeds):
    """Return the body velocity ``(vx, vy, wz)`` implied by wheel speeds."""
    speeds = np.asarray(wheel_speeds, dtype=float)
    if speeds.shape != (3,) or not np.isfinite(speeds).all():
        raise ValueError('wheel_speeds must be three finite values')
    return inverse_matrix @ speeds


def ticks_to_raw_speed(angular_speed):
    """Convert a wheel angular speed (rad/s) to an STS3215 speed register."""
    return angular_speed * TICKS_PER_REVOLUTION / (2.0 * math.pi)


def raw_speed_to_angular(raw_speed):
    """Convert an STS3215 speed register value to rad/s."""
    return raw_speed * 2.0 * math.pi / TICKS_PER_REVOLUTION


def tick_delta(previous, current, resolution=TICKS_PER_REVOLUTION):
    """
    Return the signed tick change, resolving the encoder wrap.

    The STS3215 reports an absolute 0..4095 angle even in wheel mode, so a
    wheel turning continuously wraps. Assuming the wheel moved less than
    half a revolution between samples, the shortest signed difference is
    the true motion. At 50 Hz this holds until roughly 25 revolutions per
    second, far above what the drive can command.
    """
    half = resolution // 2
    return (int(current) - int(previous) + half) % resolution - half


def normalize_angle(angle):
    """Wrap an angle into ``[-pi, pi)``."""
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def integrate_pose(pose, velocity, dt):
    """
    Advance a planar pose by a constant body twist held over ``dt``.

    This is the closed-form SE(2) exponential map, not the first-order
    Euler step. For a robot turning while translating, Euler integration
    accumulates a systematic error proportional to the turn rate; the
    exponential map is exact for a constant twist, which is the standard
    assumption between two odometry samples.

    :param pose: current ``(x, y, theta)`` in the odometry frame.
    :param velocity: body-frame ``(vx, vy, wz)`` held constant over ``dt``.
    :param dt: elapsed seconds, must be finite and non-negative.
    :returns: the new ``(x, y, theta)`` tuple with ``theta`` normalized.
    """
    x, y, theta = (float(value) for value in pose)
    vx, vy, wz = (float(value) for value in velocity)
    dt = float(dt)
    if not math.isfinite(dt) or dt < 0:
        raise ValueError('dt must be finite and non-negative')
    if not all(math.isfinite(v) for v in (x, y, theta, vx, vy, wz)):
        raise ValueError('pose and velocity must be finite')

    dtheta = wz * dt
    if abs(dtheta) < _SMALL_ANGLE:
        # Taylor expansions of sin(d)/d and (1 - cos(d))/d about zero.
        sin_term = 1.0 - dtheta * dtheta / 6.0
        cos_term = dtheta / 2.0
    else:
        sin_term = math.sin(dtheta) / dtheta
        cos_term = (1.0 - math.cos(dtheta)) / dtheta

    # Left Jacobian of SE(2) applied to the body-frame displacement.
    local_x = sin_term * vx * dt - cos_term * vy * dt
    local_y = cos_term * vx * dt + sin_term * vy * dt

    cos_theta = math.cos(theta)
    sin_theta = math.sin(theta)
    return (
        x + cos_theta * local_x - sin_theta * local_y,
        y + sin_theta * local_x + cos_theta * local_y,
        normalize_angle(theta + dtheta),
    )


def yaw_to_quaternion(theta):
    """Return ``(x, y, z, w)`` for a rotation of ``theta`` about +Z."""
    return (0.0, 0.0, math.sin(theta / 2.0), math.cos(theta / 2.0))


def velocity_covariance(velocity, linear_stddev, angular_stddev,
                        static_fraction=0.1):
    """
    Scale twist covariance with speed, keeping a nonzero floor.

    Wheel odometry error grows with distance travelled, so a fixed
    covariance either over-trusts fast motion or under-trusts a stationary
    robot. The returned variances are ``(stddev * (static_fraction +
    |v|)) ** 2``, which keeps the filter from locking onto a perfectly
    confident zero velocity while standing still.
    """
    vx, vy, wz = (abs(float(value)) for value in velocity)
    linear = float(linear_stddev)
    angular = float(angular_stddev)
    if linear <= 0 or angular <= 0:
        raise ValueError('standard deviations must be positive')
    return (
        (linear * (static_fraction + vx)) ** 2,
        (linear * (static_fraction + vy)) ** 2,
        (angular * (static_fraction + wz)) ** 2,
    )
