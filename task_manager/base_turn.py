"""Turn the omni base in place by a relative angle, closed-loop on the odometry heading.

Heading comes from odometry/base.py's Controller: wheel encoders, or the phone compass if one is connected. It is
counter-clockwise positive, the same as the voice module's direction, so a user on the left (+yaw) makes the robot
turn left.
"""
import math
import time

MAX_RATE = 0.6        # rad/s (about 34 deg/s)
MIN_RATE = 0.2        # rad/s: slower than this the wheels may not move the base at all
GAIN = 2.0            # rad/s per rad of heading error
TOLERANCE = math.radians(1.5)
PERIOD = 0.02         # s, the controller runs at 50 Hz
TIMEOUT_MARGIN = 3.0  # s allowed on top of the time the turn should take


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def turn_rate(error, gain=GAIN, max_rate=MAX_RATE, min_rate=MIN_RATE):
    """Yaw rate for a heading error (rad): proportional, at least min_rate, at most max_rate."""
    rate = min(max(abs(error) * gain, min_rate), max_rate)
    return math.copysign(rate, error)


class TurnTimeout(RuntimeError):
    pass


class BaseTurner:
    """turn(yaw_rad) blocks until the base faces yaw_rad from where it started, then returns the measured turn."""

    def __init__(self, controller, max_rate=MAX_RATE, tolerance=TOLERANCE, clock=time.monotonic, sleep=time.sleep):
        self.controller = controller
        self.max_rate = max_rate
        self.tolerance = tolerance
        self.clock, self.sleep = clock, sleep

    def heading(self):
        return self.controller.snapshot()["theta"]

    def turn(self, yaw_rad):
        start = self.heading()
        target = start + yaw_rad
        deadline = self.clock() + abs(yaw_rad) / self.max_rate + TIMEOUT_MARGIN
        try:
            while True:
                error = wrap(target - self.heading())
                if abs(error) <= self.tolerance:
                    break
                if self.clock() > deadline:
                    raise TurnTimeout(f"turn not finished: {math.degrees(error):+.0f} deg left")
                self.controller.command(0.0, 0.0, turn_rate(error, max_rate=self.max_rate))
                self.sleep(PERIOD)
        finally:
            self.controller.command(0.0, 0.0, 0.0)
        return wrap(self.heading() - start)


class SimulatedController:
    """Stands in for odometry/base.py's Controller: integrates the commanded yaw rate, moves nothing."""

    def __init__(self, clock=time.monotonic, rate_scale=1.0):
        self.clock = clock
        self.rate_scale = rate_scale  # <1 models a base that turns slower than commanded
        self.theta, self.w, self.updated = 0.0, 0.0, clock()

    def _advance(self):
        now = self.clock()
        self.theta = wrap(self.theta + self.w * self.rate_scale * (now - self.updated))
        self.updated = now

    def command(self, vx, vy, w):
        self._advance()
        self.w = w

    def snapshot(self):
        self._advance()
        return {"theta": self.theta, "heading_src": "simulated"}

    def shutdown(self):
        self.w = 0.0
