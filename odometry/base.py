"""LeKiwi-style 3-omniwheel base: kinematics + odometry in metres.

Heading: phone IMU (absolute, ENU) when available, else integrated from the wheels.
Translation: odometry mouse (plus a wheels-only estimate for comparison).
Robot frame: x forward, y left, theta CCW.
World frame: origin = robot position at start/reset; axes ENU (x east, y north) while the phone
heading is used, otherwise x = robot heading at start/reset.
"""
import collections, json, math, threading, time
from pathlib import Path
import numpy as np
from feetech import FeetechBus, encode_signed, decode_signed, TORQUE_ENABLE, GOAL_SPEED, PRESENT_SPEED

PORT = "COM5"
WHEEL_IDS = (7, 8, 9)                # left, back, right
WHEEL_ANGLES_DEG = (240, 0, 120)     # LeRobot LeKiwi convention (minus 90 deg below)
WHEEL_RADIUS = 0.05                  # m
BASE_RADIUS = 0.125                  # m, centre to wheel contact
STEPS_PER_RAD = 4096 / (2 * math.pi)
MAX_RAW_SPEED = 3000                 # steps/s, per wheel
STILL_DEADBAND = 100                 # steps/s: ignore measured speed below this while commanded to stop

# Odometry mouse mounting, in the robot frame. Calibrate these.
MOUSE_CPI = 1000.0                   # counts per inch
MOUSE_POS = (0.0, 0.0)               # (x, y) m of the sensor relative to base centre
MOUSE_YAW_DEG = 0.0                  # 0 = mouse's front points along robot +x
MOUSE_LOST_SPEED = 0.05              # m/s wheel translation that should produce mouse counts
MOUSE_LOST_TICKS = 15                # ~0.3 s at 50 Hz of silence -> mouse considered lost
FUSE_WHEEL_FALLBACK = False          # True: wheels stand in for the mouse's translation while it is lost

# Values measured by calibrate.py override the defaults above.
CALIBRATION_FILE = Path(__file__).with_name("calibration.json")
if CALIBRATION_FILE.exists():
    _cal = json.loads(CALIBRATION_FILE.read_text())
    WHEEL_RADIUS = _cal.get("WHEEL_RADIUS", WHEEL_RADIUS)
    BASE_RADIUS = _cal.get("BASE_RADIUS", BASE_RADIUS)
    MOUSE_CPI = _cal.get("MOUSE_CPI", MOUSE_CPI)
    MOUSE_YAW_DEG = _cal.get("MOUSE_YAW_DEG", MOUSE_YAW_DEG)
    MOUSE_POS = tuple(_cal.get("MOUSE_POS", MOUSE_POS))


_a = np.radians(np.array(WHEEL_ANGLES_DEG) - 90)
# wheel linear speed = M @ [vx, vy, w]
M = np.column_stack([np.cos(_a), np.sin(_a), np.full(3, BASE_RADIUS)])
M_INV = np.linalg.inv(M)


def body_to_wheel_raw(vx, vy, w):
    raw = M @ np.array([vx, vy, w]) / WHEEL_RADIUS * STEPS_PER_RAD
    peak = np.abs(raw).max()
    if peak > MAX_RAW_SPEED:              # scale all wheels together to keep the direction
        raw *= MAX_RAW_SPEED / peak
    return raw


def wheel_raw_to_body(raw):
    return M_INV @ (np.asarray(raw, float) / STEPS_PER_RAD * WHEEL_RADIUS)


class HeadingPredictor:
    """Brings a delayed phone heading up to now: phone yaw at its measurement time plus the turn the
    wheels have measured since then. Wheel heading drifts, but over ~0.25 s the error is negligible."""

    def __init__(self, horizon_s=2.0):
        self.horizon = horizon_s
        self.cum = 0.0                      # integrated wheel yaw, arbitrary zero
        self.hist = collections.deque()     # (t, cum)

    def add_wheel(self, t, dth):
        self.cum += dth
        self.hist.append((t, self.cum))
        while self.hist and self.hist[0][0] < t - self.horizon:
            self.hist.popleft()

    def _cum_at(self, t):
        h = self.hist
        if not h or t >= h[-1][0]:
            return self.cum
        if t <= h[0][0]:
            return h[0][1]
        lo, hi = 0, len(h) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if h[mid][0] <= t:
                lo = mid
            else:
                hi = mid
        (t0, c0), (t1, c1) = h[lo], h[hi]
        return c0 + (c1 - c0) * (t - t0) / (t1 - t0) if t1 > t0 else c1

    def predict(self, sample):
        """sample = (measured_at, yaw) or None -> yaw now, or None."""
        if sample is None:
            return None
        t_s, yaw = sample
        d = yaw + self.cum - self._cum_at(t_s)
        return math.atan2(math.sin(d), math.cos(d))


class Odometry:
    def __init__(self):
        self.reset()

    def reset(self):
        self.theta = 0.0
        self.heading_abs = False      # theta currently comes from the phone (ENU)
        self.fused_xy = np.zeros(2)   # fused world position: mouse translation, wheels while the mouse is lost
        self.mouse_xy = np.zeros(2)   # world position from the mouse only (for comparison)
        self.wheel_xy = np.zeros(2)   # world position from wheels only (for comparison)
        self.body_vel = np.zeros(3)
        self.mouse_silent = 0         # consecutive updates with wheels moving but no mouse counts
        self.silent_wheel = np.zeros(2)  # wheel travel accumulated during that silence
        self.mouse_ok = True

    def update(self, wheel_raw, mouse_dcounts, dt, heading=None):
        vx, vy, w = self.body_vel = wheel_raw_to_body(wheel_raw)
        if heading is None:
            dth = w * dt
        elif not self.heading_abs:    # first phone sample: snap into the ENU frame
            self.theta, self.heading_abs, dth = heading, True, 0.0
        else:
            dth = math.atan2(math.sin(heading - self.theta), math.cos(heading - self.theta))
        th_mid = self.theta + dth / 2
        rot = np.array([[math.cos(th_mid), -math.sin(th_mid)], [math.sin(th_mid), math.cos(th_mid)]])

        d_wheel = rot @ np.array([vx, vy]) * dt
        self.wheel_xy += d_wheel
        d_mouse = None

        if mouse_dcounts is not None:
            mx, my = mouse_dcounts
            m_per_count = 0.0254 / MOUSE_CPI
            # Mouse raw: +x right, +y toward the user. Facing forward: forward = -dy, left = -dx.
            fwd, left = -my * m_per_count, -mx * m_per_count
            c, s = math.cos(math.radians(MOUSE_YAW_DEG)), math.sin(math.radians(MOUSE_YAW_DEG))
            d = np.array([c * fwd - s * left, s * fwd + c * left])
            # Remove the arc the off-centre sensor sweeps while the base turns: v_mouse = v + w x p
            px, py = MOUSE_POS
            d -= np.array([-dth * py, dth * px])
            d_mouse = rot @ d
            self.mouse_xy += d_mouse

        # Mouse is trusted unless it stays silent while the wheels say the base is translating
        # (sensor lifted / lost the surface). Then fall back to wheel translation until it reports again.
        was_ok = self.mouse_ok
        if mouse_dcounts is None:
            self.mouse_ok = False
        elif mouse_dcounts != (0, 0):
            self.mouse_silent, self.mouse_ok, self.silent_wheel = 0, True, np.zeros(2)
        elif math.hypot(vx, vy) > MOUSE_LOST_SPEED:
            self.mouse_silent += 1
            self.silent_wheel += d_wheel
            self.mouse_ok = self.mouse_silent < MOUSE_LOST_TICKS
        if not FUSE_WHEEL_FALLBACK:
            if d_mouse is not None:   # path = mouse translation only; mouse_ok is just a warning
                self.fused_xy += d_mouse
        elif self.mouse_ok:
            self.fused_xy += d_mouse
        elif was_ok and mouse_dcounts is not None:
            # Just declared lost: back-fill the wheel travel from the silent window the mouse missed.
            self.fused_xy += self.silent_wheel
        else:
            self.fused_xy += d_wheel

        self.theta = math.atan2(math.sin(self.theta + dth), math.cos(self.theta + dth))


class Base:
    def __init__(self, port=PORT):
        self.bus = FeetechBus(port)
        missing = [i for i in WHEEL_IDS if not self.bus.ping(i)]
        if missing:
            raise RuntimeError(f"wheel servos not responding on {port}: {missing}")
        self.cmd_raw = np.zeros(3)

    def enable(self, on=True):
        # Goal speed is RAM that survives torque-off (e.g. a killed process); enabling torque would
        # immediately run the wheels at that stale speed, so zero it first.
        if on:
            self.stop()
        for i in WHEEL_IDS:
            self.bus.write(i, TORQUE_ENABLE, [1 if on else 0])

    def set_body_velocity(self, vx, vy, w):
        self.cmd_raw = body_to_wheel_raw(vx, vy, w)
        self.bus.sync_write(GOAL_SPEED, {
            i: encode_signed(r).to_bytes(2, "little") for i, r in zip(WHEEL_IDS, self.cmd_raw)})

    def stop(self):
        self.set_body_velocity(0, 0, 0)

    def read_wheel_raw(self):
        out = []
        for i, cmd in zip(WHEEL_IDS, self.cmd_raw):
            v = self.bus.read_u16(i, PRESENT_SPEED)
            v = 0 if v is None else decode_signed(v)
            if cmd == 0 and abs(v) < STILL_DEADBAND:
                v = 0
            out.append(v)
        return out

    def close(self):
        try:
            self.stop()
            self.enable(False)
        finally:
            self.bus.close()


class Controller:
    """50 Hz loop: send the commanded body velocity, read wheels + mouse, integrate odometry."""

    def __init__(self, base, mouse, imu=None, rate=50):
        self.base, self.mouse, self.imu, self.period = base, mouse, imu, 1 / rate
        self.odom = Odometry()
        self.predictor = HeadingPredictor()
        self.cmd = (0.0, 0.0, 0.0)
        self.lock = threading.Lock()
        self.running = True
        self.last_cmd_time = 0.0
        self._mouse_prev = mouse.read()[:2] if mouse else None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def command(self, vx, vy, w):
        with self.lock:
            self.cmd = (vx, vy, w)
            self.last_cmd_time = time.time()

    def reset(self):
        with self.lock:
            self.odom.reset()

    def _run(self):
        try:
            self._loop()
        finally:  # never leave the wheels spinning, even on an exception
            self.running = False
            self.base.close()

    def _loop(self):
        t_prev = time.time()
        while self.running:
            t = time.time()
            dt, t_prev = t - t_prev, t
            with self.lock:
                cmd = self.cmd if t - self.last_cmd_time < 0.25 else (0.0, 0.0, 0.0)  # watchdog
            self.base.set_body_velocity(*cmd)
            wheel = self.base.read_wheel_raw()
            dm = None
            if self.mouse and not self.mouse.error:
                cur = self.mouse.read()[:2]
                dm = (cur[0] - self._mouse_prev[0], cur[1] - self._mouse_prev[1])
                self._mouse_prev = cur
            self.predictor.add_wheel(t, wheel_raw_to_body(wheel)[2] * dt)
            heading = self.predictor.predict(self.imu.heading_sample()) if self.imu else None
            with self.lock:
                self.odom.update(wheel, dm, dt, heading)
                self.heading_src = "phone" if heading is not None else "wheels"
                self.wheel_raw = wheel
            time.sleep(max(0.0, self.period - (time.time() - t)))

    def snapshot(self):
        with self.lock:
            o = self.odom
            return dict(theta=o.theta, heading_src=getattr(self, "heading_src", "wheels"), enu=o.heading_abs,
                        fused_xy=o.fused_xy.copy(), mouse_ok=o.mouse_ok,
                        mouse_xy=o.mouse_xy.copy(), wheel_xy=o.wheel_xy.copy(),
                        vel=o.body_vel.copy(), cmd=self.cmd, wheel_raw=list(getattr(self, "wheel_raw", [0, 0, 0])))

    def shutdown(self):
        self.running = False
        self.thread.join(1.0)
