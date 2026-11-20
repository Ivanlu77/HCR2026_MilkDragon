"""
Turn-in-place control and heading estimation, with no ROS imports.

Ported from the Windows task manager (``task_manager/base_turn.py`` and
``odometry/base.py`` on the ``feature/task-manager`` branch).

Angles are radians, counter-clockwise positive, so a user on the robot's
left (positive yaw) makes the robot turn left.

Heading comes from two sources. The wheel encoders are fast and smooth
but drift with wheel slip. The phone compass does not drift but arrives
50 to 250 ms late over Wi-Fi. :class:`HeadingEstimator` carries each late
compass reading forward by the turn the wheels measured since it was
taken, and falls back to the wheels alone while there is no compass.
"""

import collections
import math

MAX_RATE = 0.6        # rad/s, about 34 deg/s
MIN_RATE = 0.2        # rad/s: slower than this the wheels may not move
GAIN = 2.0            # rad/s per rad of heading error
TOLERANCE = math.radians(1.5)
TIMEOUT_MARGIN = 3.0  # s allowed on top of the time the turn should take


def wrap(angle):
    """Wrap an angle to (-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def turn_rate(error, gain=GAIN, max_rate=MAX_RATE, min_rate=MIN_RATE):
    """
    Return the yaw rate for a heading error in radians.

    Proportional to the error, but at least ``min_rate`` and at most
    ``max_rate``, with the sign of the error.
    """
    rate = min(max(abs(error) * gain, min_rate), max_rate)
    return math.copysign(rate, error)


def turn_timeout(yaw, max_rate=MAX_RATE, margin=TIMEOUT_MARGIN):
    """Return the seconds a turn of ``yaw`` radians is allowed to take."""
    return abs(yaw) / max_rate + margin


class TurnProgress:
    """
    Track a relative turn so that it may exceed half a revolution.

    Feed every new heading to :meth:`update`; the turn so far is summed
    from the small steps between readings, so it does not wrap at 180 deg.
    """

    def __init__(self, start_heading, target):
        self.last = start_heading
        self.target = target
        self.turned = 0.0

    def update(self, heading):
        """Add the step to ``heading`` and return the remaining error."""
        self.turned += wrap(heading - self.last)
        self.last = heading
        return self.target - self.turned

    def rebase(self, heading):
        """Continue from ``heading`` without counting the jump to it."""
        self.last = heading


class HeadingEstimator:
    """
    Fuse wheel-encoder heading with late compass readings.

    The estimate is the wheel heading plus an offset. Each compass
    reading moves the offset towards ``compass - wheel heading at the
    moment the compass was measured``, so a compass reading that arrives
    late is still applied at the right place in the turn.
    """

    def __init__(self, horizon_s=2.0, compass_timeout_s=1.0, blend=0.3):
        self.horizon = horizon_s
        self.compass_timeout = compass_timeout_s
        self.blend = blend
        self.cum = 0.0                       # unwrapped wheel heading
        self.last_wheel_yaw = None
        self.wheel_time = None
        self.history = collections.deque()   # (time, cum)
        self.offset = 0.0
        self.compass_time = None             # arrival time of the last one
        # Counts the times the heading jumped to a new reference (the
        # compass appearing or returning). A turn in progress must not
        # count such a jump as rotation.
        self.epoch = 0

    def add_wheel(self, stamp, yaw):
        """Add a wheel heading (wrapped radians) measured at ``stamp``."""
        if self.last_wheel_yaw is not None:
            self.cum += wrap(yaw - self.last_wheel_yaw)
        self.last_wheel_yaw = yaw
        self.wheel_time = stamp
        self.history.append((stamp, self.cum))
        while self.history and self.history[0][0] < stamp - self.horizon:
            self.history.popleft()

    def _cum_at(self, stamp):
        history = self.history
        if not history or stamp >= history[-1][0]:
            return self.cum
        if stamp <= history[0][0]:
            return history[0][1]
        low, high = 0, len(history) - 1
        while high - low > 1:
            middle = (low + high) // 2
            if history[middle][0] <= stamp:
                low = middle
            else:
                high = middle
        (t0, c0), (t1, c1) = history[low], history[high]
        if t1 <= t0:
            return c1
        return c0 + (c1 - c0) * (stamp - t0) / (t1 - t0)

    def add_compass(self, measured_at, yaw, now):
        """Add a compass yaw measured at ``measured_at``, received ``now``."""
        if self.wheel_time is None:
            return
        offset = yaw - self._cum_at(measured_at)
        stale = (self.compass_time is None
                 or now - self.compass_time > self.compass_timeout)
        if stale:
            # First reading, or the compass came back after a gap: the
            # old offset is out of date, so take the new one outright.
            self.offset = offset
            self.epoch += 1
        else:
            self.offset += self.blend * wrap(offset - self.offset)
        self.compass_time = now

    def forget_compass(self):
        """
        Stop following the compass, as when switching to another one.

        The offset is kept, so the heading does not jump; the next
        reading (of whichever compass) is taken outright, as after a gap.
        """
        self.compass_time = None

    def compass_active(self, now):
        """Return whether a compass reading arrived recently."""
        return (self.compass_time is not None
                and now - self.compass_time <= self.compass_timeout)

    def source(self, now):
        """Return ``'compass+wheels'`` or ``'wheels'``."""
        return 'compass+wheels' if self.compass_active(now) else 'wheels'

    def wheel_age(self, now):
        """Return seconds since the last wheel reading, or None."""
        return None if self.wheel_time is None else now - self.wheel_time

    def heading(self):
        """Return the estimate in wrapped radians, or None without data."""
        if self.wheel_time is None:
            return None
        return wrap(self.cum + self.offset)
