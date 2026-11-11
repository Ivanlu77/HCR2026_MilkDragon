"""Receive the Phone IMU app's UDP stream and fuse it into an absolute (north-referenced) robot heading.

heading = gyro yaw (smooth, drifts) + north offset, where the offset is pulled slowly toward
(magnetometer yaw - gyro yaw) only while the magnetometer looks trustworthy. Motor/battery
fields therefore can't yank the heading; they only pause the north correction.

Angles: ENU, radians CCW from east (0 = east, pi/2 = north). Compass bearing = 90 deg - theta.
Usage: python phone_imu.py   (prints the live heading)
"""
import collections, json, math, socket, threading, time

PORT = 5005
# "compass": Android rotation vector (magnetometer-referenced, absolute) used directly.
# "fused":   gyro-only yaw + slowly learned north offset. On this phone the gyro-only yaw misses slow
#            turns while driving, so compass is the default.
HEADING_SOURCE = "compass"
PHONE_MOUNT_YAW_DEG = 0.0     # direction of the phone's top edge in the robot frame (0 = points at robot front)
DECLINATION_DEG = 0.0         # magnetic -> true north correction (east positive; e.g. Beijing ~ -7)
OFFSET_GAIN = 0.005           # per packet (~4 s time constant at 50 Hz)
FIELD_RANGE_UT = (25.0, 65.0) # plausible Earth field magnitude
MAX_TRUST_GZ = 0.6            # rad/s: don't learn north while spinning fast
MAX_TRUST_TILT_DEG = 25.0
REANCHOR_DEG, REANCHOR_PACKETS = 30.0, 100  # large disagreement must persist ~2 s before it is believed
STALE_S = 0.5
CLOCK_WINDOW_S = 10.0         # sliding window for the phone->PC clock offset


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class PhoneImu:
    def __init__(self, port=PORT):
        self.lock = threading.Lock()
        self.offset = None          # north offset added to gyro yaw
        self.north_ok = False       # offset has been learned from a trusted magnetometer sample
        self.disagree = 0
        self.last_rx = 0.0
        self.packets = 0
        self.sender = None
        self.last = {}
        self.trusted = False
        self.error = None
        # Phone clock -> PC clock: the smallest (receive - send) over a window is offset + minimum
        # network delay; packets queued by Wi-Fi only ever arrive later, never earlier.
        self._clock = collections.deque()
        self.clock_off = None
        self.sample_t = 0.0         # PC time at which the latest gyro yaw was measured
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.sock.bind(("0.0.0.0", port))
        except OSError as e:
            self.error = f"UDP bind {port}: {e}"
            return
        self.sock.settimeout(0.5)
        threading.Thread(target=self._run, daemon=True).start()

    def _trust(self, p):
        bx, by, bz = p.get("mag") or (0, 0, 0)
        field = math.sqrt(bx * bx + by * by + bz * bz)
        tilt = p.get("tilt")
        return (p.get("mag_acc", -1) >= 2
                and FIELD_RANGE_UT[0] <= field <= FIELD_RANGE_UT[1]
                and abs(p.get("gz") or 0) < MAX_TRUST_GZ
                and (tilt is None or tilt < MAX_TRUST_TILT_DEG)), field

    def _run(self):
        while True:
            try:
                data, addr = self.sock.recvfrom(2048)
                p = json.loads(data)
            except socket.timeout:
                continue
            except (OSError, ValueError):
                continue
            rv, grv = p.get("yaw_rv"), p.get("yaw_grv")
            trusted, field = self._trust(p)
            now = time.time()
            with self.lock:
                if p.get("t") is not None:
                    self._clock.append((now, now - p["t"]))
                    while self._clock[0][0] < now - CLOCK_WINDOW_S:
                        self._clock.popleft()
                    self.clock_off = min(o for _, o in self._clock)
                    t_meas = p.get("t_grv") or p["t"]      # older app builds only send t
                    self.sample_t = min(now, t_meas + self.clock_off)
                else:
                    self.sample_t = now
                self.sender, self.last_rx, self.packets = addr[0], now, self.packets + 1
                self.last, self.trusted, self.field = p, trusted, field
                if grv is None:           # phone without a gyro: magnetometer heading only
                    continue
                if rv is None:
                    continue
                target = wrap(rv - grv)
                if self.offset is None or (trusted and not self.north_ok):
                    self.offset, self.north_ok = target, trusted
                elif trusted:
                    innov = wrap(target - self.offset)
                    if abs(innov) > math.radians(REANCHOR_DEG):
                        self.disagree += 1
                        if self.disagree >= REANCHOR_PACKETS:
                            self.offset, self.disagree = target, 0
                    else:
                        self.disagree = 0
                        self.offset = wrap(self.offset + OFFSET_GAIN * innov)

    def gyro_sample(self):
        """(PC time it was measured, raw gyro-only yaw) or None if stale. Best for measuring turns."""
        with self.lock:
            if time.time() - self.last_rx > STALE_S or self.last.get("yaw_grv") is None:
                return None
            return self.sample_t, self.last["yaw_grv"]

    def gyro_yaw(self):
        s = self.gyro_sample()
        return None if s is None else s[1]

    def compass_sample(self):
        """(PC time it was measured, compass yaw of the phone top, ENU) or None if stale."""
        with self.lock:
            if time.time() - self.last_rx > STALE_S or self.last.get("yaw_rv") is None:
                return None
            return self.sample_t, self.last["yaw_rv"]

    def heading_sample(self):
        """(PC time it was measured, robot heading theta in ENU rad CCW from east) or None.
        The value is ~0.05-0.25 s old; base.HeadingPredictor brings it up to now with the wheels."""
        with self.lock:
            if time.time() - self.last_rx > STALE_S:
                return None
            p = self.last
            if HEADING_SOURCE == "compass" and p.get("yaw_rv") is not None:
                yaw = p["yaw_rv"]
            elif p.get("yaw_grv") is not None and self.offset is not None:
                yaw = p["yaw_grv"] + self.offset
            elif p.get("yaw_rv") is not None:
                yaw = p["yaw_rv"]
            else:
                return None
            t = self.sample_t
        return t, wrap(yaw + math.radians(DECLINATION_DEG) - math.radians(PHONE_MOUNT_YAW_DEG))

    def heading(self):
        """Robot heading theta (ENU), not latency-compensated, or None."""
        s = self.heading_sample()
        return None if s is None else s[1]

    def age(self):
        """Seconds between the latest measurement and now (network + buffering latency)."""
        with self.lock:
            return time.time() - self.sample_t

    def status(self):
        with self.lock:
            fresh = time.time() - self.last_rx <= STALE_S
            return dict(fresh=fresh, sender=self.sender, packets=self.packets, north_ok=self.north_ok,
                        trusted=self.trusted, field=getattr(self, "field", float("nan")),
                        mag_acc=self.last.get("mag_acc"), tilt=self.last.get("tilt"), error=self.error)


def compass_deg(theta):
    """ENU theta -> compass bearing, degrees clockwise from north."""
    return (90 - math.degrees(theta)) % 360


def main():
    imu = PhoneImu()
    if imu.error:
        raise SystemExit(imu.error)
    print(f"Listening on UDP {PORT} ...")
    while True:
        time.sleep(0.5)
        s, th = imu.status(), imu.heading()
        if not s["fresh"]:
            print(f"no data (packets so far {s['packets']})")
            continue
        print(f"robot bearing {compass_deg(th):6.1f}°  theta_enu {math.degrees(th):+7.1f}°  "
              f"north {'OK' if s['north_ok'] else 'unverified'}  mag {'trusted' if s['trusted'] else 'IGNORED'}  "
              f"|B|={s['field']:.1f}uT acc={s['mag_acc']} tilt={s['tilt'] or 0:.1f}  from {s['sender']}  n={s['packets']}")


if __name__ == "__main__":
    main()
