"""Hardware layer: Feetech STS3215 arm + base over lerobot FeetechMotorsBus.

Safe by construction:
- never enables torque on connect
- clamps joint targets to [POS_MIN, POS_MAX] and per-command step
- a single lock serializes all bus access
- estop() disables torque on every bus immediately
A missing/unpowered bus is tolerated (marked unavailable), never fatal.
"""
import os
import glob
import threading
import time

from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech.feetech import FeetechMotorsBus

# --- hardware map (identify adapters by stable serial, not ttyACM number) ---
ARM_SERIAL = "58CD176748"
BASE_SERIAL = "58CD176774"
ARM_IDS = [1, 2, 3, 4, 5, 6]
BASE_IDS = [7, 8, 9]

POS_MIN, POS_MAX = 200, 3900     # safe absolute joint range (ticks, 0..4095)
MAX_STEP = 500                   # max ticks a single joint command may jump
BASE_MAX_VEL = 1500              # max wheel velocity magnitude


def _port_for_serial(serial):
    """Resolve a CH340 adapter serial to its current /dev/ttyACM* path."""
    for link in glob.glob("/dev/serial/by-id/*"):
        if serial in link:
            return os.path.realpath(link)
    return None


class Bus:
    def __init__(self, name, serial, ids):
        self.name = name
        self.serial = serial
        self.ids = ids
        self.bus = None
        self.port = None
        self.available = False
        self.torque_on = False
        self.error = None

    def connect(self):
        port = _port_for_serial(self.serial)
        if not port:
            self.available = False
            self.port = None
            self.error = f"adapter {self.serial} not found"
            return
        # close any stale handle first
        if self.bus is not None:
            try:
                self.bus.disconnect()
            except Exception:  # noqa: BLE001
                pass
            self.bus = None
        motors = {f"m{i}": Motor(i, "sts3215", MotorNormMode.RANGE_M100_100) for i in self.ids}
        try:
            b = FeetechMotorsBus(port=port, motors=motors)
            b.connect(handshake=False)
            self.bus = b
            self.port = port
            self.available = True
            self.torque_on = False
            self.error = None
        except Exception as e:  # noqa: BLE001
            self.available = False
            self.error = str(e)

    def needs_reconnect(self):
        """True if the adapter re-enumerated to a new port or we have no handle."""
        p = _port_for_serial(self.serial)
        if p is None:
            return False  # device not present; nothing to do
        return self.bus is None or p != self.port

    def read_all(self):
        out = {}
        if not self.available:
            return out
        for i in self.ids:
            m = f"m{i}"
            try:
                out[i] = {
                    "pos": self.bus.read("Present_Position", m, normalize=False),
                    "volt": self.bus.read("Present_Voltage", m, normalize=False) / 10.0,
                    "temp": self.bus.read("Present_Temperature", m, normalize=False),
                    "mode": self.bus.read("Operating_Mode", m, normalize=False),
                }
            except Exception as e:  # noqa: BLE001
                out[i] = {"error": type(e).__name__}
        return out

    def enable_torque(self):
        if not self.available:
            return
        for i in self.ids:
            self.bus.enable_torque(f"m{i}")
        self.torque_on = True

    def disable_torque(self):
        if not self.available:
            return
        for i in self.ids:
            try:
                self.bus.disable_torque(f"m{i}")
            except Exception:  # noqa: BLE001
                pass
        self.torque_on = False


class Robot:
    def __init__(self):
        self.lock = threading.RLock()
        self.arm = Bus("arm", ARM_SERIAL, ARM_IDS)
        self.base = Bus("base", BASE_SERIAL, BASE_IDS)
        self._last_cmd_ts = time.time()

    def connect(self):
        with self.lock:
            self.arm.connect()
            self.base.connect()

    def maintain(self):
        """Re-resolve ports and reconnect any bus that re-enumerated."""
        with self.lock:
            for b in (self.arm, self.base):
                try:
                    if b.needs_reconnect():
                        b.connect()
                except Exception:  # noqa: BLE001
                    pass

    def touch(self):
        self._last_cmd_ts = time.time()

    @property
    def idle_seconds(self):
        return time.time() - self._last_cmd_ts

    # ---- read ----
    def state(self):
        with self.lock:
            return {
                "arm": {
                    "available": self.arm.available,
                    "torque": self.arm.torque_on,
                    "error": self.arm.error,
                    "motors": self.arm.read_all(),
                },
                "base": {
                    "available": self.base.available,
                    "torque": self.base.torque_on,
                    "error": self.base.error,
                    "motors": self.base.read_all(),
                },
            }

    # ---- arm ----
    def set_joint(self, jid, target):
        if jid not in ARM_IDS:
            raise ValueError("bad joint id")
        with self.lock:
            if not self.arm.available:
                raise RuntimeError("arm bus unavailable")
            if not self.arm.torque_on:
                self.arm.enable_torque()
            m = f"m{jid}"
            cur = self.arm.bus.read("Present_Position", m, normalize=False)
            target = max(POS_MIN, min(POS_MAX, int(target)))
            # clamp jump relative to current position
            if target > cur + MAX_STEP:
                target = cur + MAX_STEP
            elif target < cur - MAX_STEP:
                target = cur - MAX_STEP
            self.arm.bus.write("Goal_Position", m, target, normalize=False)
            self.touch()
            return target

    # ---- base ----
    def set_wheels(self, speeds):
        """speeds: {id: velocity}. Clamped to +/- BASE_MAX_VEL."""
        with self.lock:
            if not self.base.available:
                raise RuntimeError("base bus unavailable")
            if not self.base.torque_on:
                self.base.enable_torque()
            for i, v in speeds.items():
                i = int(i)
                if i not in BASE_IDS:
                    continue
                v = max(-BASE_MAX_VEL, min(BASE_MAX_VEL, int(v)))
                self.base.bus.write("Goal_Velocity", f"m{i}", v, normalize=False)
            self.touch()

    def base_drive(self, vx, vy, wz, scale=BASE_MAX_VEL):
        """Simple 3-omni holonomic mixing (wheels at 0/120/240 deg).

        Directions are tunable; speeds are intentionally gentle. Caller is
        expected to send 0,0,0 (or call stop_base) on button release.
        """
        import math
        angles = [math.radians(a) for a in (0, 120, 240)]
        speeds = {}
        for idx, i in enumerate(BASE_IDS):
            a = angles[idx]
            s = (-math.sin(a) * vx + math.cos(a) * vy + wz)
            speeds[i] = int(max(-1.0, min(1.0, s)) * scale)
        self.set_wheels(speeds)

    def stop_base(self):
        with self.lock:
            if self.base.available:
                for i in BASE_IDS:
                    try:
                        self.base.bus.write("Goal_Velocity", f"m{i}", 0, normalize=False)
                    except Exception:  # noqa: BLE001
                        pass

    # ---- torque / estop ----
    def set_torque(self, bus_name, on):
        with self.lock:
            b = self.arm if bus_name == "arm" else self.base
            if on:
                b.enable_torque()
            else:
                if bus_name == "base":
                    self.stop_base()
                b.disable_torque()

    def estop(self):
        """Immediately stop the base and cut torque everywhere."""
        with self.lock:
            self.stop_base()
            self.arm.disable_torque()
            self.base.disable_torque()
            self.touch()

    def close(self):
        with self.lock:
            try:
                self.stop_base()
            except Exception:  # noqa: BLE001
                pass
            for b in (self.arm, self.base):
                try:
                    if b.available:
                        b.disable_torque()
                        b.bus.disconnect()
                except Exception:  # noqa: BLE001
                    pass
