#!/usr/bin/env python3
"""Small live compass for the robot's ESP32-C3/BNO08x IMU.

Uses the ROS status topic when the robot is running; otherwise reads the
ESP32 serial stream directly. The firmware's game rotation vector has an
arbitrary yaw origin, so the dial shows relative heading, not magnetic north.
"""

import argparse
import glob
import json
import math
from pathlib import Path
import queue
import sys
import threading
import time
import tkinter as tk

import serial
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlkdrg_control import esp32_imu as imu  # noqa: E402


def config():
    path = Path(__file__).resolve().parents[1] / 'config/odometry_sensors.yaml'
    return yaml.safe_load(path.read_text())['esp32_imu']['ros__parameters']


def serial_port(setting):
    if setting != 'auto':
        return setting
    ports = sorted(glob.glob(imu.PORT_PATTERN))
    return ports[0] if ports else None


def put_latest(events, item):
    try:
        events.put_nowait(item)
    except queue.Full:
        try:
            events.get_nowait()
        except queue.Empty:
            pass
        events.put_nowait(item)


def read_serial(events, stop, port_setting):
    params = config()
    axis = imu.AXES[str(params.get('heading_axis', 'x')).lower()]
    mount_yaw = math.radians(float(params.get('mount_yaw_deg', 0)))
    declination = math.radians(float(params.get('declination_deg', 0)))
    level_up = [float(v) for v in params.get('level_up', [0, 0, 0])]
    axes = imu.base_axes(axis, mount_yaw, level_up) if any(level_up) else None
    port_setting = port_setting or params.get('port', 'auto')
    while not stop.is_set():
        port = serial_port(port_setting)
        if not port:
            put_latest(events, ('status', '未找到 Espressif USB 串口'))
            stop.wait(1)
            continue
        try:
            # Exclusive access avoids silently sharing one byte stream with a ROS node.
            with serial.Serial(port, 115200, timeout=0.5, exclusive=True) as link:
                put_latest(events, ('status', f'串口 {Path(port).resolve().name} · 等待数据'))
                settle_until = time.monotonic() + 0.5
                while not stop.is_set():
                    line = link.readline().decode('ascii', errors='replace').strip()
                    if line.startswith('#'):
                        settle_until = time.monotonic() + 0.5
                        continue
                    if time.monotonic() < settle_until:
                        continue
                    reading = imu.parse_line(line)
                    if reading is None:
                        continue
                    if axes is None:
                        yaw, horizontal, _ = imu.heading_of(reading, axis)
                        yaw += declination - mount_yaw
                    else:
                        yaw, _, _, horizontal, _ = imu.robot_attitude(reading, axes)
                        yaw += declination
                    if horizontal < 0.2:
                        put_latest(events, ('status', '朝向轴接近竖直，无法计算方向'))
                        continue
                    bearing = (90 - math.degrees(yaw)) % 360
                    put_latest(events, ('reading', bearing, f'串口 {Path(port).resolve().name}'))
        except (OSError, serial.SerialException) as exc:
            put_latest(events, ('status', f'无法读取 {port}：{exc}'))
            stop.wait(1)


def read_ros(events, stop, received):
    import rclpy
    from std_msgs.msg import String

    rclpy.init()
    node = rclpy.create_node('imu_compass_view')

    def on_status(message):
        try:
            report = json.loads(message.data)
            if not report.get('open'):
                return
            bearing = report.get('bearing_deg')
            age = report.get('reading_age_s')
            if bearing is None or age is None or age > 2:
                return
            received.set()
            put_latest(events, ('reading', float(bearing), 'ROS /bno/compass_status'))
        except (ValueError, TypeError, KeyError):
            pass

    node.create_subscription(String, '/bno/compass_status', on_status, 10)
    try:
        while not stop.is_set():
            rclpy.spin_once(node, timeout_sec=0.2)
    finally:
        node.destroy_node()
        rclpy.shutdown()


class Compass:
    def __init__(self, root, source, port):
        self.root = root
        self.events = queue.Queue(maxsize=8)
        self.stop = threading.Event()
        self.received_ros = threading.Event()
        self.heading = None
        self.zero = 0.0
        self.last_reading = 0.0
        self.source = source
        root.title('ESP32 IMU 罗盘')
        root.configure(bg='#101827')
        root.minsize(360, 470)
        root.geometry('440x540')
        self.canvas = tk.Canvas(root, bg='#101827', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True, padx=12, pady=(12, 0))
        self.status = tk.StringVar(value='正在连接…')
        tk.Label(root, textvariable=self.status, bg='#101827', fg='#9fb1c9',
                 font=('DejaVu Sans', 10), wraplength=400).pack(pady=(0, 4))
        tk.Button(root, text='以当前方向为 0°', command=self.reset_zero,
                  bg='#27364d', fg='white', activebackground='#395779',
                  relief='flat', padx=18, pady=8).pack(pady=(0, 12))
        self.canvas.bind('<Configure>', lambda _: self.draw())
        root.protocol('WM_DELETE_WINDOW', self.close)
        if source in ('auto', 'ros'):
            threading.Thread(target=read_ros, args=(self.events, self.stop, self.received_ros),
                             daemon=True).start()
        if source == 'serial':
            self.start_serial(port)
        elif source == 'auto':
            root.after(2500, lambda: self.fallback_serial(port))
        root.after(50, self.poll)

    def start_serial(self, port):
        threading.Thread(target=read_serial, args=(self.events, self.stop, port),
                         daemon=True).start()

    def fallback_serial(self, port):
        if not self.received_ros.is_set() and not self.stop.is_set():
            self.start_serial(port)

    def reset_zero(self):
        if self.heading is not None:
            self.zero = self.heading
            self.draw()

    def poll(self):
        try:
            while True:
                item = self.events.get_nowait()
                if item[0] == 'reading':
                    self.heading = item[1]
                    self.last_reading = time.monotonic()
                    self.status.set(f'已连接 · {item[2]}')
                else:
                    self.status.set(item[1])
        except queue.Empty:
            pass
        if self.last_reading and time.monotonic() - self.last_reading > 2:
            self.status.set('数据已中断，正在等待 ESP32…')
        self.draw()
        if not self.stop.is_set():
            self.root.after(100, self.poll)

    def draw(self):
        c = self.canvas
        c.delete('all')
        width, height = c.winfo_width(), c.winfo_height()
        x = width / 2
        radius = min(width * 0.37, height * 0.30)
        y = radius + 16
        if radius < 40:
            return
        c.create_oval(x-radius, y-radius, x+radius, y+radius,
                      fill='#18253a', outline='#52708f', width=3)
        for deg in range(0, 360, 10):
            angle = math.radians(deg - 90)
            inner = radius * (0.84 if deg % 30 == 0 else 0.91)
            c.create_line(x+inner*math.cos(angle), y+inner*math.sin(angle),
                          x+radius*0.96*math.cos(angle), y+radius*0.96*math.sin(angle),
                          fill='#89a4c2' if deg % 30 == 0 else '#4d647e',
                          width=2 if deg % 30 == 0 else 1)
        for label, deg in [('0', 0), ('90', 90), ('180', 180), ('270', 270)]:
            angle = math.radians(deg - 90)
            c.create_text(x+radius*.71*math.cos(angle),
                          y+radius*.71*math.sin(angle), text=label,
                          fill='#d6e6fa', font=('DejaVu Sans', 13, 'bold'))
        fresh = self.heading is not None and time.monotonic() - self.last_reading <= 2
        if fresh:
            value = (self.heading - self.zero) % 360
            angle = math.radians(value - 90)
            dx, dy = math.cos(angle), math.sin(angle)
            c.create_line(x-radius*.2*dx, y-radius*.2*dy,
                          x+radius*.43*dx, y+radius*.43*dy,
                          fill='#ff674f', width=8, arrow=tk.LAST, arrowshape=(13, 16, 7))
            c.create_oval(x-7, y-7, x+7, y+7, fill='#f3f8ff', outline='')
        else:
            value = None
        c.create_text(x, y+radius+34,
                      text='—' if value is None else f'{value:05.1f}°',
                      fill='#f3f8ff', font=('DejaVu Sans', 30, 'bold'))
        c.create_text(x, y+radius+100, text='相对朝向 · 非磁北',
                      fill='#95aac5', font=('DejaVu Sans', 10))

    def close(self):
        self.stop.set()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', choices=('auto', 'ros', 'serial'), default='auto',
                        help='auto prefers the running ROS node, then opens USB serial')
    parser.add_argument('--port', default=None,
                        help='serial device, default from config/odometry_sensors.yaml')
    args = parser.parse_args()
    root = tk.Tk()
    app = Compass(root, args.source, args.port)
    try:
        root.mainloop()
    except KeyboardInterrupt:
        app.close()


if __name__ == '__main__':
    main()
