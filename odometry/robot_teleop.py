"""Keyboard teleop for the base with a live world-frame map (metres).

Hold keys to move (release = stop):
  W/S forward/back   A/D strafe left/right   Q/E rotate left/right
  Z/X slower/faster  Space = stop   R = reset world origin (= home)   F = fit view   wheel = zoom
  H = drive back home (origin + heading it had there); any move key or Space cancels
World frame: origin = robot position at start/reset; with the phone IMU the axes are ENU
(x east, y north), otherwise x = robot heading at start. Drawn with +x right, +y up.
Blue = mouse-based position, orange = wheels-only odometry. Heading from phone, else wheels.
"""
import math, time, tkinter as tk
import base as B
from base import Base, Controller
from mouse_usb import UsbMouseReader
from phone_imu import PhoneImu, compass_deg

KEYS = {"w": (1, 0, 0), "s": (-1, 0, 0), "a": (0, 1, 0), "d": (0, -1, 0), "q": (0, 0, 1), "e": (0, 0, -1)}
SPEED_LEVELS = [(0.05, 20), (0.10, 30), (0.15, 45), (0.25, 60), (0.35, 90)]  # (m/s, deg/s)
TRAIL_MAX = 20000
HOME_POS_TOL, HOME_YAW_TOL = 0.02, math.radians(2)   # m, rad: close enough to stop
HOME_KP, HOME_KW = 1.0, 1.5                          # 1/s: speed per metre / rad of error
HOME_MIN_V = 0.02                                    # m/s floor so the last centimetres still move


class App:
    def __init__(self, root):
        self.root = root
        root.title("Base teleop - world frame (m)")
        self.canvas = tk.Canvas(root, width=1000, height=750, bg="#111418", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.status = tk.Label(root, font=("Consolas", 11), anchor="w", justify="left",
                               bg="#1c2128", fg="#d0d7de", padx=8)
        self.status.pack(fill="x")

        self.mouse = UsbMouseReader()
        self.imu = PhoneImu()
        self.base = Base()
        self.base.enable(True)
        self.ctrl = Controller(self.base, self.mouse, self.imu)

        self.level = 1
        self.held, self.released_at = set(), {}
        self.scale = 300.0          # px per metre
        self.trail_f, self.trail_m, self.trail_w = [(0.0, 0.0)], [(0.0, 0.0)], [(0.0, 0.0)]
        self.homing = False
        self.home_theta = None      # heading at the origin, captured on the first pose after start/reset

        root.bind("<KeyPress>", self.on_press)
        root.bind("<KeyRelease>", self.on_release)
        root.bind("<FocusOut>", lambda e: self.held.clear())
        root.bind("<MouseWheel>", lambda e: self.zoom(1.15 if e.delta > 0 else 1 / 1.15))
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.tick()

    # --- input -------------------------------------------------------------
    def on_press(self, e):
        k = e.keysym.lower()
        self.released_at.pop(k, None)
        if k in KEYS:
            self.held.add(k)
            self.homing = False
        elif k == "space":
            self.held.clear()
            self.homing = False
        elif k == "h":
            self.homing = not self.homing
        elif k == "z":
            self.level = max(0, self.level - 1)
        elif k == "x":
            self.level = min(len(SPEED_LEVELS) - 1, self.level + 1)
        elif k == "r":
            self.ctrl.reset()
            self.trail_f, self.trail_m, self.trail_w = [(0.0, 0.0)], [(0.0, 0.0)], [(0.0, 0.0)]
            self.homing, self.home_theta = False, None
        elif k == "f":
            self.fit()

    def on_release(self, e):
        # Windows key auto-repeat can emit release/press pairs; only drop the key if no press follows.
        k = e.keysym.lower()
        self.released_at[k] = t = time.time()
        self.root.after(40, lambda: self.released_at.get(k) == t and self.held.discard(k))

    def zoom(self, k):
        self.scale = min(max(self.scale * k, 5), 5000)

    def fit(self):
        pts = self.trail_f + self.trail_m + self.trail_w
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        span = max(max(xs) - min(xs), max(ys) - min(ys), 0.5)
        self.scale = 0.8 * min(self.canvas.winfo_width(), self.canvas.winfo_height()) / span

    def command(self):
        v, w = SPEED_LEVELS[self.level]
        vx = vy = wz = 0.0
        for k in self.held:
            a, b, c = KEYS[k]
            vx += a * v; vy += b * v; wz += c * math.radians(w)
        return vx, vy, wz

    def home_command(self, s):
        """Body velocity that drives the fused pose to the origin and the home heading; None when there."""
        v_max, w_max = SPEED_LEVELS[self.level]
        x, y = s["fused_xy"]
        th = s["theta"]
        dist = math.hypot(x, y)
        yaw_err = math.atan2(math.sin(self.home_theta - th), math.cos(self.home_theta - th))
        if dist < HOME_POS_TOL and abs(yaw_err) < HOME_YAW_TOL:
            return None
        vx = vy = 0.0
        if dist >= HOME_POS_TOL:
            speed = min(v_max, max(HOME_MIN_V, HOME_KP * dist))
            ex, ey = -x / dist * speed, -y / dist * speed          # world-frame velocity toward origin
            vx = math.cos(th) * ex + math.sin(th) * ey             # rotate into the robot frame
            vy = -math.sin(th) * ex + math.cos(th) * ey
        w_lim = math.radians(w_max)
        wz = max(-w_lim, min(w_lim, HOME_KW * yaw_err)) if abs(yaw_err) >= HOME_YAW_TOL else 0.0
        return vx, vy, wz

    # --- drawing -----------------------------------------------------------
    def draw_grid(self, w, h, ox, oy):
        target = 80 / self.scale
        step = 10 ** math.floor(math.log10(target))
        for m in (1, 2, 5, 10):
            if step * m >= target:
                step *= m; break
        sp = step * self.scale
        c = self.canvas
        for k in range(-int(ox / sp) - 1, int((w - ox) / sp) + 2):
            x = ox + k * sp
            c.create_line(x, 0, x, h, fill="#57606a" if k == 0 else "#2d333b")
        for k in range(-int(oy / sp) - 1, int((h - oy) / sp) + 2):
            y = oy + k * sp
            c.create_line(0, y, w, y, fill="#57606a" if k == 0 else "#2d333b")
        c.create_text(10, 10, anchor="nw", fill="#8b949e", font=("Consolas", 10), text=f"grid {step:g} m")
        c.create_text(ox + 6, oy - 6, anchor="sw", fill="#57606a", font=("Consolas", 9), text="origin")

    def tick(self):
        if not self.ctrl.running:
            self.status.config(text="Control loop stopped (servo error?) - motors stopped. Close and restart.",
                               fg="#ff7b72")
            return
        s = self.ctrl.snapshot()
        if self.home_theta is None:
            self.home_theta = s["theta"]
        cmd = self.command()
        if self.homing:
            hc = self.home_command(s)
            if hc is None:
                self.homing = False      # arrived
            else:
                cmd = hc
        self.ctrl.command(*cmd)
        fx, fy = s["fused_xy"]; mx, my = s["mouse_xy"]; wx, wy = s["wheel_xy"]; th = s["theta"]
        for trail, p in ((self.trail_f, (fx, fy)), (self.trail_m, (mx, my)), (self.trail_w, (wx, wy))):
            if math.dist(trail[-1], p) > 0.002:
                trail.append(p)
                del trail[:-TRAIL_MAX]

        c = self.canvas
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        ox, oy = w / 2 - fx * self.scale, h / 2 + fy * self.scale   # follow the robot
        px = lambda x, y: (ox + x * self.scale, oy - y * self.scale)
        self.draw_grid(w, h, ox, oy)

        for trail, col, width in ((self.trail_w, "#d29922", 1), (self.trail_m, "#58a6ff", 1),
                                  (self.trail_f, "#e6edf3", 3)):
            if len(trail) > 1:
                c.create_line(*[v for p in trail for v in px(*p)], fill=col, width=width)
        c.create_text(10, 28, anchor="nw", font=("Consolas", 10), fill="#e6edf3", text="━ fused")
        c.create_text(10, 44, anchor="nw", font=("Consolas", 10), fill="#58a6ff", text="━ mouse only")
        c.create_text(10, 60, anchor="nw", font=("Consolas", 10), fill="#d29922", text="━ wheels only")

        # robot body, heading arrow and wheel positions
        cx, cy = px(fx, fy)
        r = B.BASE_RADIUS * self.scale
        c.create_oval(cx - r, cy - r, cx + r, cy + r, outline="#8b949e" if s["mouse_ok"] else "#ff7b72", width=2)
        hx, hy = px(fx + 1.3 * B.BASE_RADIUS * math.cos(th), fy + 1.3 * B.BASE_RADIUS * math.sin(th))
        c.create_line(cx, cy, hx, hy, fill="#f78166", width=3, arrow="last")
        for a in B.WHEEL_ANGLES_DEG:
            ang = th + math.radians(a - 90) - math.pi / 2  # CCW spin drives a wheel along position + 90 deg
            wx_, wy_ = px(fx + B.BASE_RADIUS * math.cos(ang), fy + B.BASE_RADIUS * math.sin(ang))
            c.create_oval(wx_ - 4, wy_ - 4, wx_ + 4, wy_ + 4, fill="#3fb950", outline="")

        if s["enu"]:  # north arrow, top right
            nx, ny = w - 40, 60
            c.create_line(nx, ny + 25, nx, ny - 25, fill="#d0d7de", width=2, arrow="last")
            c.create_text(nx, ny - 35, text="N", fill="#d0d7de", font=("Consolas", 12, "bold"))

        v, wd = SPEED_LEVELS[self.level]
        vx, vy, wz = s["vel"]
        mouse_state = self.mouse.error or ("tracking" if s["mouse_ok"] else
                                           "LOST -> using wheels" if B.FUSE_WHEEL_FALLBACK else
                                           "LOST? no counts while wheels move")
        st = self.imu.status()
        if s["heading_src"] == "phone":
            imu_txt = (f"heading: PHONE  bearing {compass_deg(th):5.1f}°  north {'OK' if st['north_ok'] else 'unverified'}"
                       f"  mag {'trusted' if st['trusted'] else 'ignored'} |B|={st['field']:.0f}µT")
        else:
            imu_txt = f"heading: WHEELS (phone {st['error'] or 'no data'}, packets {st['packets']})"
        frame = "ENU (x east, y north)" if s["enu"] else "start-pose frame"
        homing_txt = ""
        if self.homing and self.home_theta is not None:
            yaw_left = math.degrees(math.atan2(math.sin(self.home_theta - th), math.cos(self.home_theta - th)))
            homing_txt = f"     >>> HOMING  {math.hypot(fx, fy):.3f} m, {yaw_left:+.1f}° to go"
        self.status.config(fg="#3fb950" if self.homing else "#d0d7de", text=(
            f"{imu_txt}     world: {frame}{homing_txt}\n"
            f"FUSED  x={fx:+7.3f} m  y={fy:+7.3f} m  θ={math.degrees(th):+7.1f}°   |   "
            f"mouse only ({mx:+.3f}, {my:+.3f})   wheels only ({wx:+.3f}, {wy:+.3f})\n"
            f"vel  vx={vx:+.3f} m/s  vy={vy:+.3f} m/s  ω={math.degrees(wz):+6.1f}°/s   "
            f"wheels raw {s['wheel_raw']}   speed level {self.level + 1}: {v} m/s, {wd}°/s   mouse: {mouse_state}\n"
            f"[W/S] fwd/back  [A/D] strafe  [Q/E] turn  [Z/X] speed  [Space] stop  [R] reset origin/home  [H] go home  [F] fit"))
        self.root.after(33, self.tick)

    def close(self):
        self.ctrl.shutdown()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
