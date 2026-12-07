#!/usr/bin/env python3
"""Print the robot's heading from the BNO08x (ESP32-C3), averaged over a few seconds.

Reads the ESP32 serial stream directly, the same way scripts/imu_compass.py
does, so the ROS stack must NOT be running (it holds the port).

The game rotation vector has an arbitrary yaw origin that resets whenever
the ESP32 restarts (power or a USB drop). Headings are only comparable
between readings taken without a restart in between.

    python3 read_heading.py [--seconds 2] [--label "after trial 3"]

Each reading is appended to experiments/navigation/data/headings.csv.
"""

import argparse
import csv
import glob
import math
import sys
import time
from pathlib import Path

import serial
import yaml

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from mlkdrg_control import esp32_imu as imu  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seconds', type=float, default=2.0)
    ap.add_argument('--label', default='')
    args = ap.parse_args()

    params = yaml.safe_load((REPO / 'config/odometry_sensors.yaml').read_text())
    params = params['esp32_imu']['ros__parameters']
    axis = imu.AXES[str(params.get('heading_axis', 'x')).lower()]
    mount_yaw = math.radians(float(params.get('mount_yaw_deg', 0)))
    level_up = [float(v) for v in params.get('level_up', [0, 0, 0])]
    axes = imu.base_axes(axis, mount_yaw, level_up) if any(level_up) else None

    ports = sorted(glob.glob(imu.PORT_PATTERN))
    if not ports:
        sys.exit('No ESP32 serial port found')
    yaws = []
    with serial.Serial(ports[0], 115200, timeout=0.5, exclusive=True) as link:
        settle = time.monotonic() + 0.5
        end = settle + args.seconds
        while time.monotonic() < end:
            line = link.readline().decode('ascii', errors='replace').strip()
            if line.startswith('#') or time.monotonic() < settle:
                continue
            reading = imu.parse_line(line)
            if reading is None:
                continue
            if axes is None:
                yaw, horizontal, _ = imu.heading_of(reading, axis)
                yaw -= mount_yaw
            else:
                yaw, _, _, horizontal, _ = imu.robot_attitude(reading, axes)
            if horizontal >= 0.2:
                yaws.append(yaw)
    if not yaws:
        sys.exit('No usable readings')
    # Circular mean and spread.
    s = sum(math.sin(y) for y in yaws) / len(yaws)
    c = sum(math.cos(y) for y in yaws) / len(yaws)
    mean = math.degrees(math.atan2(s, c))
    spread = math.degrees(math.sqrt(max(0.0, -2 * math.log(math.hypot(s, c)))))
    print(f'heading {mean:+.2f} deg (CCW positive, arbitrary origin), '
          f'sd {spread:.2f} deg, {len(yaws)} readings')

    out = REPO / 'experiments/navigation/data/headings.csv'
    new = not out.exists()
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'a', newline='') as f:
        w = csv.writer(f)
        if new:
            w.writerow(['wall_time', 'label', 'heading_deg', 'sd_deg', 'n'])
        w.writerow([time.strftime('%Y-%m-%d %H:%M:%S'), args.label,
                    round(mean, 2), round(spread, 2), len(yaws)])


if __name__ == '__main__':
    main()
