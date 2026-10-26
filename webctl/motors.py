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

# teleop streaming limits
MAX_STEP_STREAM = 60             # max ticks per streamed update, per joint
ENGAGE_TOLERANCE = 150           # follower must start within this of the leader pose
GOAL_MATCH_TOLERANCE = 15        # goal/present agreement required before torque on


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
        live_torque = []
        for i in self.ids:
            m = f"m{i}"
            try:
                te = self.bus.read("Torque_Enable", m, normalize=False)
                live_torque.append(bool(te))
                out[i] = {
                    "pos": self.bus.read("Present_Position", m, normalize=False),
                    "volt": self.bus.read("Present_Voltage", m, normalize=False) / 10.0,
                    "temp": self.bus.read("Present_Temperature", m, normalize=False),
                    "mode": self.bus.read("Operating_Mode", m, normalize=False),
                    "torque": bool(te),
                }
            except Exception as e:  # noqa: BLE001
                out[i] = {"error": type(e).__name__}
        # trust the hardware, not a flag we set earlier
        if live_torque:
            self.torque_on = any(live_torque)
        return out

    def torque_preflight(self, tolerance=GOAL_MATCH_TOLERANCE):
        """Report, without enabling anything, where each joint WOULD go.

        A Feetech servo drives to its stored Goal_Position the instant torque is
        enabled, and that value can be stale from an earlier session. This reads
        present position and stored goal so the gap is visible first.
        """
        rep = {}
        if not self.available:
            return False, {"error": "bus unavailable"}
        for i in self.ids:
            m = f"m{i}"
            try:
                cur = self.bus.read("Present_Position", m, normalize=False)
                goal = self.bus.read("Goal_Position", m, normalize=False)
                te = self.bus.read("Torque_Enable", m, normalize=False)
                rep[i] = {"present": cur, "stored_goal": goal,
                          "torque_enable": bool(te),
                          "would_move": goal - cur,
                          "safe": abs(goal - cur) <= tolerance}
            except Exception as e:  # noqa: BLE001
                rep[i] = {"error": type(e).__name__, "safe": False}
        return all(r.get("safe") for r in rep.values()), rep

    def hold_current_pose(self, tolerance=GOAL_MATCH_TOLERANCE):
        """Set goal=present and VERIFY by reading it back. Returns (ok, report).

        Never trust the write: if the read-back does not match, the servo did
        not take the new goal (they can ignore goal writes while torque is off)
        and enabling torque would make it lunge to the old value.
        """
        rep = {}
        if not self.available:
            return False, {"error": "bus unavailable"}
        for i in self.ids:
            m = f"m{i}"
            try:
                cur = self.bus.read("Present_Position", m, normalize=False)
                self.bus.write("Goal_Position", m, cur, normalize=False)
                back = self.bus.read("Goal_Position", m, normalize=False)
                rep[i] = {"present": cur, "goal_readback": back,
                          "ok": abs(back - cur) <= tolerance}
            except Exception as e:  # noqa: BLE001
                rep[i] = {"error": type(e).__name__, "ok": False}
        return all(r.get("ok") for r in rep.values()), rep

    def enable_torque_verified(self, only=None):
        """Enable torque one joint at a time, each only after goal==present.

        Refuses any joint whose goal could not be pinned, so a stale target can
        never swing the arm. Returns (ok, report).
        """
        ok, rep = self.hold_current_pose()
        ids = [int(only)] if only is not None else list(self.ids)
        enabled = []
        for i in ids:
            if rep.get(i, {}).get("ok"):
                try:
                    self.bus.enable_torque(f"m{i}")
                    enabled.append(i)
                except Exception as e:  # noqa: BLE001
                    rep[i]["enable_error"] = type(e).__name__
            else:
                rep.setdefault(i, {})["skipped"] = "goal not pinned; torque left off"
        if enabled:
            self.torque_on = True
        return (len(enabled) == len(ids)), {"enabled": enabled, "joints": rep}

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
        self._last_targets = {}   # joint id -> last commanded tick (teleop step limiter)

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
            m = f"m{jid}"
            cur = self.arm.bus.read("Present_Position", m, normalize=False)
            target = max(POS_MIN, min(POS_MAX, int(target)))
            # clamp jump relative to current position
            if target > cur + MAX_STEP:
                target = cur + MAX_STEP
            elif target < cur - MAX_STEP:
                target = cur - MAX_STEP
            if not self.arm.torque_on:
                raise RuntimeError("torque is off - switch it on first (verified)")
            self.arm.bus.write("Goal_Position", m, target, normalize=False)
            self.touch()
            return target

    # ---- teleop: stream a whole arm pose ----
    def teleop_engage(self, targets, tolerance=ENGAGE_TOLERANCE):
        """Check the follower is already close to the first commanded pose.

        Prevents the arm snapping across its workspace when teleop starts.
        Returns (ok, detail). On success the step limiter is seeded.
        """
        with self.lock:
            if not self.arm.available:
                return False, "arm bus unavailable"
            bad = {}
            for jid, t in targets.items():
                m = f"m{int(jid)}"
                try:
                    cur = self.arm.bus.read("Present_Position", m, normalize=False)
                except Exception as e:  # noqa: BLE001
                    return False, f"cannot read joint {jid}: {type(e).__name__}"
                if abs(int(t) - cur) > tolerance:
                    bad[int(jid)] = {"follower": cur, "target": int(t)}
            if bad:
                return False, {"too_far": bad, "tolerance": tolerance}
            # the pose is confirmed close, so pinning goals and enabling torque
            # here cannot produce a large motion - and it is verified per joint
            ok, rep = self.arm.enable_torque_verified()
            if not ok:
                return False, {"torque_refused": rep}
            self._last_targets = {int(j): int(t) for j, t in targets.items()}
            return True, {"engaged": True, "torque": rep}

    def teleop_write(self, targets):
        """Apply a streamed pose: absolute clamp + per-update step limit.

        The step limit is applied against the previously *commanded* target, so
        a laggy or jumpy stream cannot translate into a large sudden motion.
        """
        with self.lock:
            if not self.arm.available:
                raise RuntimeError("arm bus unavailable")
            if not self._last_targets:
                raise RuntimeError("not engaged")
            out = {}
            for jid, t in targets.items():
                jid = int(jid)
                if jid not in ARM_IDS:
                    continue
                prev = self._last_targets.get(jid)
                if prev is None:
                    continue
                t = max(POS_MIN, min(POS_MAX, int(t)))
                t = max(prev - MAX_STEP_STREAM, min(prev + MAX_STEP_STREAM, t))
                out[f"m{jid}"] = t
                self._last_targets[jid] = t
            if not self.arm.torque_on:
                raise RuntimeError("torque is off - re-engage before streaming")
            if out:
                self.arm.bus.sync_write("Goal_Position", out, normalize=False)
            self.touch()
            return {int(k[1:]): v for k, v in out.items()}

    def teleop_release(self):
        with self.lock:
            self._last_targets = {}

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
                if bus_name == "arm":
                    # verified: pin each goal to the present position and read it
                    # back; any joint that will not pin keeps its torque off
                    ok, rep = b.enable_torque_verified()
                    if not ok:
                        raise RuntimeError(f"refused to enable torque: {rep}")
                    return rep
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
            self._last_targets = {}   # force teleop to re-engage deliberately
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
