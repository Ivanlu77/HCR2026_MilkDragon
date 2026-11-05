"""Live trajectory window for the chassis odometry mouse.

Usage: python mouse_viz.py [device_substring] [cpi]
Uses the direct USB reader (WinUSB via Zadig, cursor unaffected) when available, else Raw Input.
Keys:  R = reset origin/trail   C = clear trail   +/- or wheel = zoom   F = fit view
"""
import math, sys, time, tkinter as tk
from mouse_odom import RawMouseReader, DEFAULT_MATCH
from mouse_usb import UsbMouseReader

MATCH = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MATCH
CPI = float(sys.argv[2]) if len(sys.argv) > 2 else 1000.0  # counts per inch, for mm display
MM_PER_COUNT = 25.4 / CPI
W, H = 900, 700
TRAIL_MAX = 20000


class App:
    def __init__(self, root):
        self.reader = UsbMouseReader()
        if self.reader.error:
            print(f"USB reader unavailable ({self.reader.error}); falling back to Raw Input")
            self.reader = RawMouseReader(MATCH)
        self.root = root
        root.title(f"Mouse odometry - {self.reader.match}")
        self.canvas = tk.Canvas(root, width=W, height=H, bg="#111418", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.status = tk.Label(root, font=("Consolas", 11), anchor="w", bg="#1c2128", fg="#d0d7de", padx=8)
        self.status.pack(fill="x")

        self.scale = 0.5           # pixels per count
        self.trail = [(0, 0)]
        self.prev_events = 0
        self.rate = 0.0
        self.last_rate_t = time.time()

        root.bind("<Key-r>", lambda e: self.reset())
        root.bind("<Key-c>", lambda e: self.clear())
        root.bind("<Key-f>", lambda e: self.fit())
        root.bind("<Key-plus>", lambda e: self.zoom(1.25))
        root.bind("<Key-equal>", lambda e: self.zoom(1.25))
        root.bind("<Key-minus>", lambda e: self.zoom(0.8))
        root.bind("<MouseWheel>", lambda e: self.zoom(1.15 if e.delta > 0 else 1 / 1.15))
        if self.reader.error:
            self.status.config(text=self.reader.error, fg="#ff7b72")
        self.tick()

    def reset(self):
        self.reader.reset()
        self.trail = [(0, 0)]

    def clear(self):
        self.trail = [self.trail[-1]]

    def zoom(self, k):
        self.scale = min(max(self.scale * k, 0.001), 50)

    def fit(self):
        xs = [p[0] for p in self.trail]; ys = [p[1] for p in self.trail]
        span = max(max(xs) - min(xs), max(ys) - min(ys), 1)
        self.scale = 0.8 * min(self.canvas.winfo_width(), self.canvas.winfo_height()) / span

    def to_px(self, x, y, cx, cy):
        # Raw mouse convention: +x right, +y toward the user (screen down), so it maps directly.
        return cx + x * self.scale, cy + y * self.scale

    def draw_grid(self, w, h, cx, cy):
        # Pick a grid step (in mm) that lands ~80 px apart.
        target_mm = 80 / self.scale * MM_PER_COUNT
        step_mm = 10 ** math.floor(math.log10(target_mm))
        for m in (1, 2, 5, 10):
            if step_mm * m >= target_mm:
                step_mm *= m; break
        step_px = step_mm / MM_PER_COUNT * self.scale
        c = self.canvas
        k0 = -int(cx / step_px) - 1
        for k in range(k0, k0 + int(w / step_px) + 3):
            x = cx + k * step_px
            c.create_line(x, 0, x, h, fill="#2d333b" if k else "#57606a")
        k0 = -int(cy / step_px) - 1
        for k in range(k0, k0 + int(h / step_px) + 3):
            y = cy + k * step_px
            c.create_line(0, y, w, y, fill="#2d333b" if k else "#57606a")
        c.create_text(10, 10, anchor="nw", fill="#8b949e", font=("Consolas", 10),
                      text=f"grid {step_mm:g} mm  (CPI {CPI:g})")

    def tick(self):
        x, y, events = self.reader.read()
        if (x, y) != self.trail[-1]:
            self.trail.append((x, y))
            if len(self.trail) > TRAIL_MAX:
                self.trail = self.trail[-TRAIL_MAX:]

        now = time.time()
        if now - self.last_rate_t >= 0.5:
            self.rate = (events - self.prev_events) / (now - self.last_rate_t)
            self.prev_events, self.last_rate_t = events, now

        c = self.canvas
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        cx, cy = w / 2 - x * self.scale, h / 2 - y * self.scale  # keep current position centred
        self.draw_grid(w, h, cx, cy)

        ox, oy = self.to_px(0, 0, cx, cy)
        c.create_oval(ox - 5, oy - 5, ox + 5, oy + 5, outline="#3fb950", width=2)
        if len(self.trail) > 1:
            pts = [v for p in self.trail for v in self.to_px(*p, cx, cy)]
            c.create_line(*pts, fill="#58a6ff", width=2)
        px, py = self.to_px(x, y, cx, cy)
        live = now - self.reader.last_event_time < 0.3
        c.create_oval(px - 7, py - 7, px + 7, py + 7, fill="#f78166" if live else "#6e7681", outline="")

        dist = math.hypot(x, y) * MM_PER_COUNT
        self.status.config(text=(
            f"x={x:+7d} cnt ({x * MM_PER_COUNT:+8.1f} mm)   y={y:+7d} cnt ({y * MM_PER_COUNT:+8.1f} mm)   "
            f"|d|={dist:7.1f} mm   events={events}  {self.rate:5.0f}/s   "
            f"{'MOVING' if live else 'idle'}   [R]eset [C]lear [F]it [+/-]zoom"))
        self.root.after(16, self.tick)


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
