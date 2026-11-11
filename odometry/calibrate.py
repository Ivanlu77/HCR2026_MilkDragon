"""Calibration of the base odometry. Raw data of every run -> logs/calib_*.csv, results -> calibration.json.

Straight runs give the mouse CPI and mounting yaw (and WHEEL_RADIUS when a tape is used):
  python calibrate.py --runs 5     tape mode: drives forward with heading hold until you press Enter,
                                   you type the measured distance, it backs up; repeated, averaged.
  python calibrate.py              no tape: drives --distance out and back, wheels are the reference.
Then a spin +360/-360 (phone compass = angle reference) gives BASE_RADIUS and the mouse offset.

Options: --distance 1.0  --runs N  --no-spin
Close robot_teleop.py first. Ctrl+C stops the wheels at any time.
"""
import argparse, csv, json, math, msvcrt, time
from datetime import datetime
from pathlib import Path
import numpy as np
import base as B
from mouse_usb import UsbMouseReader
from phone_imu import PhoneImu, wrap

HERE = Path(__file__).resolve().parent
RATE = 50
LIN_SPEED = 0.10                 # m/s (0.10 held heading better than 0.05 in tests)
SPIN_SPEED = math.radians(30)    # rad/s, below phone_imu's trust threshold either way
RAMP_S = 0.8                     # soft start/stop to keep the wheels from slipping
HOLD_KP = 2.0                    # rad/s of correction per rad of heading error (phone compass)
HOLD_KI = 1.5                    # integral term: cancels a constant veer of the wheels
HOLD_MAX_W = math.radians(30)    # cap on the heading-hold correction
LATENCY_COMP = True              # bridge the compass delay with the wheels; False = raw compass only
TAPE_MAX_DIST = 2.5              # m (wheel estimate): safety stop if Enter is never pressed


class Recorder:
    """Drives one motion segment and integrates wheels, mouse and phone compass."""

    def __init__(self, base, mouse, imu, writer):
        self.base, self.mouse, self.imu, self.w = base, mouse, imu, writer
        self.t0 = time.time()

    def segment(self, name, cmd, done, timeout, hold_yaw=None):
        """cmd = body velocity (vx, vy, w) at full speed; done(acc) -> True ends the segment.
        hold_yaw: phone compass yaw to keep while driving (PI control on w), or None."""
        acc = dict(dist=0.0, lat=0.0, th_wheel=0.0, th_phone=0.0, counts=np.zeros(2), phone_ok=True)
        m_prev = np.array(self.mouse.read()[:2], float)
        g_prev = compass_yaw(self.imu)
        t_start = t_prev = time.time()
        stopping_at = None
        err_i = 0.0
        pred = B.HeadingPredictor()   # phone yaw is 0.05-0.25 s old; wheels fill in the gap
        while True:
            t = time.time()
            dt, t_prev = t - t_prev, t
            if stopping_at is None and (done(acc) or t - t_start > timeout):
                stopping_at = t
            ramp = min(1.0, (t - t_start) / RAMP_S)
            if stopping_at is not None:
                ramp = max(0.0, 1 - (t - stopping_at) / RAMP_S)
            vx_c, vy_c, w_c = (c * ramp for c in cmd)
            sample = self.imu.compass_sample() if self.imu else None
            g = None if sample is None else sample[1]
            gyro = self.imu.gyro_yaw() if self.imu else None
            g_now = pred.predict(sample) if LATENCY_COMP else g
            if hold_yaw is not None and g_now is not None:
                err = wrap(hold_yaw - g_now)
                # The veer being cancelled scales with wheel speed, so the integral learns it per unit
                # of speed and is applied scaled by the ramp; it then fades out cleanly while stopping.
                corr = HOLD_KP * err + HOLD_KI * err_i * ramp
                if ramp > 0.5 and abs(corr) < HOLD_MAX_W:   # anti-windup, learn only while cruising
                    err_i += err * dt
                w_c += max(-HOLD_MAX_W, min(HOLD_MAX_W, corr))
            self.base.set_body_velocity(vx_c, vy_c, w_c)

            raw = self.base.read_wheel_raw()
            vx, vy, w = B.wheel_raw_to_body(raw)
            pred.add_wheel(t, w * dt)
            acc["dist"] += vx * dt
            acc["lat"] += vy * dt
            acc["th_wheel"] += w * dt
            m = np.array(self.mouse.read()[:2], float)
            dm, m_prev = m - m_prev, m
            acc["counts"] += dm
            if g is None or g_prev is None:
                acc["phone_ok"] = False
            else:
                acc["th_phone"] += wrap(g - g_prev)
            g_prev = g
            self.w.writerow([f"{t - self.t0:.3f}", name, f"{vx_c:.4f}", f"{vy_c:.4f}", f"{w_c:.4f}", *raw,
                             int(dm[0]), int(dm[1]), "" if g is None else f"{g:.5f}",
                             "" if gyro is None else f"{gyro:.5f}",
                             "" if sample is None else f"{t - sample[0]:.3f}"])
            if stopping_at is not None and t - stopping_at > RAMP_S + 0.5:   # ramp down + settle
                self.base.stop()
                return acc
            time.sleep(max(0.0, 1 / RATE - (time.time() - t)))


def compass_yaw(imu):
    s = imu.compass_sample() if imu else None
    return None if s is None else s[1]


def mouse_body(counts, cpi, yaw_deg):
    """Raw summed counts -> robot-frame displacement (m), same convention as base.Odometry."""
    mpc = 0.0254 / cpi
    fwd, left = -counts[1] * mpc, -counts[0] * mpc
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    return np.array([c * fwd - s * left, s * fwd + c * left])


def cpi_and_yaw(counts, true_dist):
    """Summed raw counts of a straight forward move of true_dist metres -> (cpi, mounting yaw deg)."""
    fwd, left = -counts[1], -counts[0]
    if math.hypot(fwd, left) < 100:
        print("  WARNING: the mouse barely registered motion - check its height above the floor.")
    return math.hypot(fwd, left) / (true_dist / 0.0254), -math.degrees(math.atan2(left, fwd))


def ask(msg):
    input(f"\n{msg}\n  [Enter] to start, Ctrl+C to abort ")


def ask_float(msg):
    while True:
        s = input(msg).strip()
        try:
            v = float(s)
            if v > 0:
                return v
        except ValueError:
            pass
        print("  please type a positive number in metres, e.g. 1.003")


def enter_pressed():
    hit = False
    while msvcrt.kbhit():
        hit |= msvcrt.getwch() in "\r\n"
    return hit


def tape_runs(rec, base, imu, n):
    """Forward until Enter, tape-measured; n times. Returns averaged (cpi, yaw_deg, k_wheel)."""
    results = []
    for k in range(1, n + 1):
        ask(f"RUN {k}/{n}: mark a reference point on the robot at the tape's zero. The robot drives\n"
            f"  FORWARD (heading held) until you press Enter again.")
        base.enable(True)
        hold = compass_yaw(imu)
        print("  driving...  press [Enter] to stop", "" if hold is not None else "(heading hold OFF: no phone data)")
        while msvcrt.kbhit():          # drop keys typed before the start
            msvcrt.getwch()
        out = rec.segment(f"tape{k}_fwd", (LIN_SPEED, 0, 0),
                          lambda s: enter_pressed() or s["dist"] >= TAPE_MAX_DIST,
                          TAPE_MAX_DIST / LIN_SPEED * 2, hold_yaw=hold)
        tape = ask_float(f"  stopped. wheels say {out['dist']:.3f} m.  Tape-measured distance (m): ")
        cpi, yaw = cpi_and_yaw(out["counts"], tape)
        results.append((cpi, yaw, tape / out["dist"]))
        print(f"  run {k}: tape {tape:.3f} m  wheels {out['dist']:.3f} m  CPI {cpi:.1f}  yaw {yaw:+.2f} deg"
              f"  heading change {math.degrees(out['th_phone']):+.1f} deg")
        print("  backing up to the start...")
        rec.segment(f"tape{k}_back", (-LIN_SPEED, 0, 0), lambda s: s["dist"] <= -out["dist"],
                    out["dist"] / LIN_SPEED * 3, hold_yaw=hold)
        base.enable(False)
        print("  wheels released - nudge the robot back onto the start mark if needed.")

    r = np.array(results)
    mean, std = r.mean(axis=0), r.std(axis=0, ddof=1) if n > 1 else np.zeros(3)
    print(f"\n  {'run':>3} {'CPI':>8} {'yaw deg':>8} {'tape/wheel':>10}")
    for i, (c, y, kw) in enumerate(results, 1):
        print(f"  {i:>3} {c:8.1f} {y:+8.2f} {kw:10.4f}")
    print(f"  avg {mean[0]:8.1f} {mean[1]:+8.2f} {mean[2]:10.4f}")
    print(f"  std {std[0]:8.1f} {std[1]:8.2f} {std[2]:10.4f}   (CPI spread {100 * std[0] / mean[0]:.1f}%)")
    print(f"  -> MOUSE_CPI={mean[0]:.1f}  MOUSE_YAW_DEG={mean[1]:.2f}  WHEEL_RADIUS={B.WHEEL_RADIUS * mean[2]:.5f} m")
    return mean[0], mean[1], mean[2]


def auto_run(rec, imu, distance):
    """Out-and-back by wheel distance, wheels as reference. Returns (cpi, yaw_deg, k_wheel=1)."""
    ask(f"STEP 1: robot drives {distance:.2f} m FORWARD, then back. Clear the path.")
    hold = compass_yaw(imu)   # keep this heading on both legs (None -> open loop)
    print("  heading hold:", "phone compass" if hold is not None else "OFF (no phone data)")
    out = rec.segment("forward", (LIN_SPEED, 0, 0), lambda s: s["dist"] >= distance,
                      distance / LIN_SPEED * 3, hold_yaw=hold)
    print(f"  forward: wheels {out['dist']:.3f} m, mouse counts {out['counts']}, "
          f"heading change {math.degrees(out['th_phone']):+.1f} deg")
    back = rec.segment("back", (-LIN_SPEED, 0, 0), lambda s: s["dist"] <= -out["dist"],
                       distance / LIN_SPEED * 3, hold_yaw=hold)
    print(f"  back:    wheels {back['dist']:.3f} m, mouse counts {back['counts']}, "
          f"heading change {math.degrees(back['th_phone']):+.1f} deg")
    # both legs combined: the back leg's counts point the other way
    cpi, yaw = cpi_and_yaw(out["counts"] - back["counts"], out["dist"] - back["dist"])
    print(f"  -> MOUSE_CPI={cpi:.1f}  MOUSE_YAW_DEG={yaw:.2f}")
    return cpi, yaw, 1.0


def spin(rec, cpi, yaw, k_wheel):
    """Spin +360/-360 by phone compass. Returns (BASE_RADIUS, MOUSE_POS) or None."""
    ask("STEP 2: robot spins 360 deg LEFT, then 360 deg RIGHT in place. Keep 0.5 m clear around it.")
    spins = []
    for name, sgn in (("spin_left", 1), ("spin_right", -1)):
        s = rec.segment(name, (0, 0, sgn * SPIN_SPEED),
                        lambda s, sgn=sgn: sgn * s["th_phone"] >= 2 * math.pi, 2 * math.pi / SPIN_SPEED * 3)
        if not s["phone_ok"]:
            print("  phone dropped out during the spin - result skipped")
            continue
        spins.append(s)
        print(f"  {name}: phone {math.degrees(s['th_phone']):.1f} deg, wheels {math.degrees(s['th_wheel']):.1f} deg")
    if not spins:
        return None
    th_p = sum(abs(s["th_phone"]) for s in spins)
    th_w = sum(abs(s["th_wheel"]) for s in spins)
    # wheel-estimated turn scales with WHEEL_RADIUS / BASE_RADIUS
    base_r = B.BASE_RADIUS * k_wheel * th_w / th_p
    # off-centre sensor sweeps d = dtheta * (-py, px) in the body frame
    p = [mouse_body(s["counts"], cpi, yaw) / s["th_phone"] for s in spins]
    px = float(np.mean([v[1] for v in p]))
    py = float(np.mean([-v[0] for v in p]))
    print(f"  -> BASE_RADIUS={base_r:.4f} m  MOUSE_POS=({px:+.3f}, {py:+.3f}) m")
    return base_r, (px, py)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--distance", type=float, default=1.0)
    ap.add_argument("--runs", type=int, default=0, help="tape mode: number of forward runs to average")
    ap.add_argument("--no-spin", action="store_true")
    a = ap.parse_args()

    mouse = UsbMouseReader()
    if mouse.error:
        raise SystemExit(f"mouse: {mouse.error}")
    imu = PhoneImu()
    if imu.error:
        raise SystemExit(f"phone: {imu.error} (is robot_teleop.py or phone_imu.py still running?)")
    time.sleep(1.0)
    if compass_yaw(imu) is None:
        print("WARNING: no phone data - heading hold and the spin calibration are disabled.")
    base = B.Base()

    logs = HERE / "logs"
    logs.mkdir(exist_ok=True)
    log_path = logs / f"calib_{datetime.now():%Y%m%d_%H%M%S}.csv"
    cal = json.loads(B.CALIBRATION_FILE.read_text()) if B.CALIBRATION_FILE.exists() else {}
    print(f"current: WHEEL_RADIUS={B.WHEEL_RADIUS} BASE_RADIUS={B.BASE_RADIUS} MOUSE_CPI={B.MOUSE_CPI} "
          f"MOUSE_YAW_DEG={B.MOUSE_YAW_DEG} MOUSE_POS={B.MOUSE_POS}")

    try:
        with open(log_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "segment", "cmd_vx", "cmd_vy", "cmd_w", "wheel7", "wheel8", "wheel9",
                        "mouse_dx", "mouse_dy", "phone_compass_yaw", "phone_gyro_yaw", "phone_age_s"])
            rec = Recorder(base, mouse, imu, w)

            if a.runs:
                cpi, yaw, k_wheel = tape_runs(rec, base, imu, a.runs)
                cal["WHEEL_RADIUS"] = round(B.WHEEL_RADIUS * k_wheel, 5)
            else:
                base.enable(True)
                cpi, yaw, k_wheel = auto_run(rec, imu, a.distance)
            cal.update(MOUSE_CPI=round(cpi, 1), MOUSE_YAW_DEG=round(yaw, 2))

            if not a.no_spin and compass_yaw(imu) is not None:
                base.enable(True)
                r = spin(rec, cpi, yaw, k_wheel)
                if r:
                    cal.update(BASE_RADIUS=round(r[0], 5), MOUSE_POS=[round(r[1][0], 4), round(r[1][1], 4)])
    except KeyboardInterrupt:
        print("\naborted - nothing saved")
        return
    finally:
        base.close()   # stop + torque off
        print(f"raw log: {log_path}")

    B.CALIBRATION_FILE.write_text(json.dumps(cal, indent=2))
    print(f"\nsaved {B.CALIBRATION_FILE}:\n{json.dumps(cal, indent=2)}")


if __name__ == "__main__":
    main()
