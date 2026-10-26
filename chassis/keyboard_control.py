#!/usr/bin/env python3
"""Terminal control for XLeRobot's three STS3215 omniwheels (IDs 7, 8, 9).

The wheel order, geometry and velocity units follow
XLeRobot/software/src/robots/xlerobot/xlerobot.py. Each key press refreshes a
short drive pulse; if the terminal stops producing keys, the wheels stop.
Run this on the computer connected to the base motor bus, not alongside another
process controlling that bus.
"""

import argparse
import glob
import math
import os
import select
import sys
import termios
import time
import tty
from contextlib import contextmanager


WHEELS = ("base_left_wheel", "base_back_wheel", "base_right_wheel")
WHEEL_IDS = (7, 8, 9)
ZERO = dict.fromkeys(WHEELS, 0)
DEFAULT_SERIAL = "58CD176774"
KEY_MOTION = {
    "i": (1, 0, 0),   # forward
    "k": (-1, 0, 0),  # backward
    "j": (0, 1, 0),   # left
    "l": (0, -1, 0),  # right
    "u": (0, 0, 1),   # counterclockwise
    "o": (0, 0, -1),  # clockwise
}


def wheel_velocities(vx, vy, omega_deg, *, wheel_radius=0.05, base_radius=0.125, max_raw=1500):
    """Map body m/s and deg/s to raw wheel velocity, preserving direction at the limit."""
    if wheel_radius <= 0 or base_radius <= 0 or max_raw <= 0:
        raise ValueError("wheel_radius, base_radius and max_raw must be positive")

    omega = math.radians(omega_deg)
    # XLeRobot's left/back/right wheel angles: [240, 0, 120] - 90 degrees.
    angles = (150, -90, 30)
    raw = [
        (math.cos(math.radians(angle)) * vx
         + math.sin(math.radians(angle)) * vy
         + base_radius * omega) / wheel_radius * 4096 / (2 * math.pi)
        for angle in angles
    ]
    peak = max(abs(value) for value in raw)
    scale = min(1.0, max_raw / peak) if peak else 1.0
    return {name: round(value * scale) for name, value in zip(WHEELS, raw)}


def drive_loop(bus, read_key, *, speed=0.1, turn_speed=30.0, pulse_seconds=0.2,
               clock=time.monotonic):
    """Send short velocity pulses; stop on idle, quit, or any input failure."""
    deadline = 0.0
    moving = False
    try:
        while True:
            key = read_key(0.05)
            now = clock()
            if key in ("q", ""):
                break
            if key == " ":
                bus.sync_write("Goal_Velocity", ZERO, normalize=False)
                moving = False
                deadline = 0.0
            elif key in KEY_MOTION:
                x, y, theta = KEY_MOTION[key]
                command = wheel_velocities(x * speed, y * speed, theta * turn_speed)
                bus.sync_write("Goal_Velocity", command, normalize=False)
                moving = True
                deadline = now + pulse_seconds
            elif moving and now >= deadline:
                bus.sync_write("Goal_Velocity", ZERO, normalize=False)
                moving = False
    finally:
        bus.sync_write("Goal_Velocity", ZERO, normalize=False)


@contextmanager
def terminal_keys():
    fd = sys.stdin.fileno()
    settings = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)

        def read_key(timeout):
            if select.select([sys.stdin], [], [], timeout)[0]:
                return sys.stdin.read(1).lower()
            return None

        yield read_key
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, settings)


def resolve_port(serial):
    for path in glob.glob("/dev/serial/by-id/*"):
        if serial in os.path.basename(path):
            return os.path.realpath(path)
    raise FileNotFoundError(f"base adapter serial {serial} not found; pass --port if needed")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", help="base bus path; defaults to adapter serial lookup")
    parser.add_argument("--serial", default=DEFAULT_SERIAL, help="base USB adapter serial")
    parser.add_argument("--speed", type=float, default=0.1, help="translation speed in m/s (default: 0.1)")
    parser.add_argument("--turn-speed", type=float, default=30.0, help="rotation speed in deg/s (default: 30)")
    args = parser.parse_args(argv)
    if args.speed <= 0 or args.turn_speed <= 0:
        parser.error("--speed and --turn-speed must be positive")
    if not sys.stdin.isatty():
        parser.error("keyboard control requires an interactive terminal")

    from lerobot.motors import Motor, MotorNormMode
    from lerobot.motors.feetech.feetech import FeetechMotorsBus

    bus = FeetechMotorsBus(
        port=args.port or resolve_port(args.serial),
        motors={name: Motor(motor_id, "sts3215", MotorNormMode.RANGE_M100_100)
                for name, motor_id in zip(WHEELS, WHEEL_IDS)},
    )
    connected = False
    try:
        bus.connect()
        connected = True
        bus.disable_torque()
        for name in WHEELS:
            bus.write("Operating_Mode", name, 1, normalize=False)
        bus.sync_write("Goal_Velocity", ZERO, normalize=False)
        bus.enable_torque()
        print("i/k forward/back  j/l left/right  u/o rotate  space stop  q quit")
        print("Each key starts a 0.2 s pulse; keep pressing to continue. Ctrl-C also stops.")
        with terminal_keys() as read_key:
            drive_loop(bus, read_key, speed=args.speed, turn_speed=args.turn_speed)
    except KeyboardInterrupt:
        pass
    finally:
        if connected:
            try:
                bus.sync_write("Goal_Velocity", ZERO, normalize=False)
            finally:
                try:
                    bus.disable_torque()
                finally:
                    bus.disconnect()
    return 0


if __name__ == "__main__":
    sys.exit(main())
