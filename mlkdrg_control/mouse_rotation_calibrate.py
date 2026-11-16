r"""
Calibrate the second floor mouse for rotation against the phone compass.

Two identical mice ride under the base about 8 cm apart, the first at the
centre. Turning the base in place sweeps the second mouse along an arc
while the first barely moves, so their count difference measures the turn:

    turn (rad) = (counts of mouse 2 - counts of mouse 1) / K

and subtracting mouse 1 cancels any translation. This tool finds K: it
turns the base in place in steps (counter-clockwise, then clockwise),
stops after each, waits for the compass to settle, and records the
compass yaw with both mice's running counts. A straight-line fit of
count difference against compass angle gives K for each direction.

The difference is a 2-D vector (forward, left) in the mouse frame; its
direction tells where mouse 2 sits relative to mouse 1, and its length
gives the spacing, which is checked against the tape-measured 8 cm.

Both mice are read directly and grabbed, so no ``mouse_odom`` may run.
The base and compass must be up:

    ros2 launch mlkdrg_control base.launch.py \
        enable_hardware:=true 'wheel_ids:=[7,8,9]' use_mouse:=false
    ros2 run mlkdrg_control mouse_rotation_calibrate

Steps are judged by wheel-odometry yaw (any size near ``step_deg`` will
do; the compass gives the true angle). Every step has a time limit, the
compass must be live before each step, and Ctrl+C stops the base.

Logs go to ~/.ros/mlkdrg_calibration/: every reading (``*_stream.csv``)
and the settled stops (``*_stops.csv``).
"""

import csv
import math
import pathlib
import threading
import time

from geometry_msgs.msg import Twist
from mlkdrg_control.mouse_odom import MouseReader
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Imu

_PORT_PATH = '/dev/input/by-path/platform-3610000.usb-usb-0:{}:1.0-event-mouse'
_METRES_PER_INCH = 0.0254


def yaw_of(q):
    """Yaw of a geometry_msgs Quaternion."""
    return math.atan2(2 * (q.w * q.z + q.x * q.y),
                      1 - 2 * (q.y * q.y + q.z * q.z))


def unwrap(angle, reference):
    """``angle`` shifted by whole turns to lie within pi of ``reference``."""
    return reference + math.remainder(angle - reference, math.tau)


def fit_line(xs, ys):
    """Least-squares ``y = slope * x + intercept``; returns both and RMS."""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        raise ValueError('angles do not vary')
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    intercept = my - slope * mx
    rms = math.sqrt(sum((y - slope * x - intercept) ** 2
                        for x, y in zip(xs, ys)) / n)
    return slope, intercept, rms


def fit_rotation(stops):
    """
    Fit count difference against compass angle for a list of stops.

    Each stop is (angle_rad, diff_forward, diff_left). Returns K (counts
    per radian, signed along the dominant axis), the sweep direction in
    the mouse frame, and the RMS error in degrees.
    """
    angles = [s[0] for s in stops]
    kf, _, rms_f = fit_line(angles, [s[1] for s in stops])
    kl, _, rms_l = fit_line(angles, [s[2] for s in stops])
    magnitude = math.hypot(kf, kl)
    sign = 1.0 if (kf if abs(kf) >= abs(kl) else kl) >= 0 else -1.0
    rms_deg = math.degrees(math.hypot(rms_f, rms_l) / magnitude)
    return {
        'k_forward': kf, 'k_left': kl, 'k': sign * magnitude,
        'sweep_deg': math.degrees(math.atan2(kl, kf)), 'rms_deg': rms_deg,
    }


def step_changes(stops, wheel_yaws):
    """
    Per-step changes (d_angle, d_forward, d_left, d_wheel) between stops.

    Fitting changes rather than absolute positions means a compass that
    jumps once (it can, right after motion starts) spoils only that step.
    """
    return [
        (b[0] - a[0], b[1] - a[1], b[2] - a[2], wb - wa)
        for a, b, wa, wb in zip(stops, stops[1:], wheel_yaws, wheel_yaws[1:])
    ]


def reject_outliers(steps, tolerance=0.25):
    """
    Split steps into (kept, rejected) on the compass/wheel angle ratio.

    The wheels misjudge angle by a steady factor, so each step's compass
    to wheel ratio should match the median; a step that differs by more
    than ``tolerance`` (or turns the other way) is a compass glitch.
    """
    ratios = sorted(s[0] / s[3] for s in steps if s[3])
    median = ratios[len(ratios) // 2]
    kept, rejected = [], []
    for step in steps:
        ratio = step[0] / step[3] if step[3] else math.inf
        good = abs(ratio - median) <= tolerance * abs(median)
        (kept if good else rejected).append(step)
    return kept, rejected, median


def fit_steps(steps):
    """
    Fit count change against compass angle change through the origin.

    Returns K (counts per radian, signed along the dominant axis), the
    sweep direction in the mouse frame and the RMS error in degrees.
    """
    sxx = sum(s[0] ** 2 for s in steps)
    if sxx <= 0:
        raise ValueError('no rotation in the kept steps')
    kf = sum(s[0] * s[1] for s in steps) / sxx
    kl = sum(s[0] * s[2] for s in steps) / sxx
    magnitude = math.hypot(kf, kl)
    sign = 1.0 if (kf if abs(kf) >= abs(kl) else kl) >= 0 else -1.0
    residual = sum((s[1] - kf * s[0]) ** 2 + (s[2] - kl * s[0]) ** 2
                   for s in steps) / len(steps)
    return {
        'k_forward': kf, 'k_left': kl, 'k': sign * magnitude,
        'sweep_deg': math.degrees(math.atan2(kl, kf)),
        'rms_deg': math.degrees(math.sqrt(residual) / magnitude),
    }


class RotationCalibration(Node):
    """Turn in steps and log both mice against the compass."""

    def __init__(self):
        super().__init__('mouse_rotation_calibrate')
        self.declare_parameter('centre_device', _PORT_PATH.format('1.1'))
        self.declare_parameter('second_device', _PORT_PATH.format('1.4'))
        self.declare_parameter('step_deg', 90.0)
        self.declare_parameter('turns', 2.0)
        self.declare_parameter('angular_speed', 0.35)
        self.declare_parameter('settle_s', 2.5)
        self.declare_parameter('sample_s', 1.0)
        self.declare_parameter('counts_per_inch', 587.9)
        self.declare_parameter('spacing_m', 0.08)
        self.declare_parameter('compass_topic', '/phone/imu')
        param = self.get_parameter
        self.step = math.radians(float(param('step_deg').value))
        self.turns = float(param('turns').value)
        self.speed = abs(float(param('angular_speed').value))
        self.settle = float(param('settle_s').value)
        self.sample = float(param('sample_s').value)
        self.cpi = float(param('counts_per_inch').value)
        self.spacing = float(param('spacing_m').value)
        if not 0.05 <= self.speed <= 0.8:
            raise ValueError('angular_speed must be 0.05-0.8 rad/s')

        log = self.get_logger()
        self.mice = [
            MouseReader(param('centre_device').value, True, log),
            MouseReader(param('second_device').value, True, log),
        ]
        self.lock = threading.Lock()
        self.totals = [[0, 0], [0, 0]]  # raw (x, y) per mouse
        self.compass = None             # (arrival time, unwrapped yaw)
        self.wheel_yaw = 0.0
        self.last_wheel = None

        directory = pathlib.Path.home() / '.ros' / 'mlkdrg_calibration'
        directory.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime('%Y%m%d_%H%M%S')
        self.stream_path = directory / f'mouse_rotation_{stamp}_stream.csv'
        self.stops_path = directory / f'mouse_rotation_{stamp}_stops.csv'
        self.stream_file = open(self.stream_path, 'w', newline='')
        self.stream = csv.writer(self.stream_file)
        self.stream.writerow([
            't', 'cmd_wz', 'wheel_yaw_rad', 'compass_yaw_rad',
            'm1_x', 'm1_y', 'm2_x', 'm2_y',
        ])
        self.cmd_wz = 0.0

        self.cmd = self.create_publisher(Twist, '/cmd_vel', 10)
        self.create_subscription(
            Imu, param('compass_topic').value, self.on_compass, 50)
        self.create_subscription(Odometry, '/wheel/odom', self.on_wheel, 50)
        self.create_timer(0.02, self.poll_mice)

    # --- Sensors -----------------------------------------------------------
    def on_compass(self, message):
        yaw = yaw_of(message.orientation)
        with self.lock:
            previous = self.compass[1] if self.compass else yaw
            self.compass = (time.monotonic(), unwrap(yaw, previous))

    def on_wheel(self, message):
        now = time.monotonic()
        with self.lock:
            if self.last_wheel is not None:
                self.wheel_yaw += (message.twist.twist.angular.z
                                   * min(now - self.last_wheel, 0.2))
            self.last_wheel = now

    def poll_mice(self):
        with self.lock:
            for index, mouse in enumerate(self.mice):
                dx, dy = mouse.take()
                self.totals[index][0] += dx
                self.totals[index][1] += dy
            compass = self.compass[1] if self.compass else float('nan')
            self.stream.writerow([
                f'{time.monotonic():.3f}', f'{self.cmd_wz:.3f}',
                f'{self.wheel_yaw:.5f}', f'{compass:.5f}',
                *self.totals[0], *self.totals[1],
            ])

    def compass_age(self):
        with self.lock:
            return (time.monotonic() - self.compass[0]
                    if self.compass else math.inf)

    # --- Motion ------------------------------------------------------------
    def send(self, wz):
        self.cmd_wz = wz
        twist = Twist()
        twist.angular.z = wz
        self.cmd.publish(twist)

    def stop(self):
        for _ in range(5):
            self.send(0.0)
            time.sleep(0.02)

    def turn(self, angle):
        """Turn by about ``angle`` rad of wheel yaw, with soft start/end."""
        with self.lock:
            start = self.wheel_yaw
        direction = 1.0 if angle > 0 else -1.0
        limit = time.monotonic() + 3.0 * abs(angle) / self.speed + 3.0
        began = time.monotonic()
        while True:
            with self.lock:
                done = direction * (self.wheel_yaw - start)
            remaining = abs(angle) - done
            if remaining <= 0:
                break
            if time.monotonic() > limit:
                self.stop()
                raise RuntimeError('turn took too long: is the base stuck?')
            ramp_up = 0.1 + (time.monotonic() - began) / 1.0
            ramp_down = 0.15 + remaining / math.radians(25)
            speed = self.speed * min(1.0, ramp_up, ramp_down)
            self.send(direction * max(speed, 0.08))
            time.sleep(0.02)
        self.stop()

    def settled_stop(self):
        """Hold still, then average compass yaw and read both mice."""
        hold_until = time.monotonic() + self.settle
        while time.monotonic() < hold_until:
            self.send(0.0)
            time.sleep(0.05)
        samples = []
        end = time.monotonic() + self.sample
        while time.monotonic() < end:
            if self.compass_age() < 0.5:
                with self.lock:
                    samples.append(self.compass[1])
            self.send(0.0)
            time.sleep(0.05)
        if not samples:
            raise RuntimeError('compass silent while stopped')
        with self.lock:
            (x1, y1), (x2, y2) = self.totals
            wheel = self.wheel_yaw
        return sum(samples) / len(samples), wheel, x1, y1, x2, y2

    def wait_for_sensors(self):
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if (all(m.connected for m in self.mice)
                    and self.compass_age() < 0.5
                    and self.last_wheel is not None):
                return
            time.sleep(0.1)
        missing = [name for name, ok in (
            ('centre mouse', self.mice[0].connected),
            ('second mouse', self.mice[1].connected),
            ('compass (/phone/imu)', self.compass_age() < 0.5),
            ('wheel odometry (/wheel/odom)', self.last_wheel is not None),
        ) if not ok]
        raise RuntimeError('not receiving: ' + ', '.join(missing))

    # --- Run -----------------------------------------------------------------
    def run(self):
        log = self.get_logger()
        self.wait_for_sensors()
        steps = max(1, round(self.turns * math.tau / self.step))
        log.info(f'Sensors live. {steps} steps of '
                 f'{math.degrees(self.step):.0f} deg each way at '
                 f'{self.speed:.2f} rad/s.')
        rows = []
        with open(self.stops_path, 'w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['direction', 'step', 'compass_yaw_rad',
                             'wheel_yaw_rad', 'm1_x', 'm1_y', 'm2_x', 'm2_y'])
            for direction, name in ((1.0, 'ccw'), (-1.0, 'cw')):
                for index in range(steps + 1):
                    if index:
                        if self.compass_age() > 1.0:
                            raise RuntimeError('compass went silent')
                        self.turn(direction * self.step)
                    stop = self.settled_stop()
                    rows.append((name, index, *stop))
                    writer.writerow([name, index, *(
                        f'{v:.5f}' if isinstance(v, float) else v
                        for v in stop)])
                    handle.flush()
                    log.info(f'{name} stop {index}: compass '
                             f'{math.degrees(stop[0]):8.2f} deg, wheel '
                             f'{math.degrees(stop[1]):8.2f} deg, m1 '
                             f'({stop[2]}, {stop[3]}), m2 ({stop[4]}, '
                             f'{stop[5]})')
        self.report(rows)

    def report(self, rows):
        log = self.get_logger()
        metres = _METRES_PER_INCH / self.cpi
        steps = {}
        for name in ('ccw', 'cw'):
            chosen = [r for r in rows if r[0] == name]
            # Mouse frame as in mouse_odom: forward = -y, left = -x.
            stops = [(r[2], -(r[7] - r[5]), -(r[6] - r[4])) for r in chosen]
            steps[name] = step_changes(stops, [r[3] for r in chosen])
        kept, rejected, ratio = reject_outliers(steps['ccw'] + steps['cw'])
        for step in rejected:
            log.warn(f'Rejected step: compass {math.degrees(step[0]):.1f} '
                     f'deg vs wheels {math.degrees(step[3]):.1f} deg '
                     '(compass glitch?)')
        results = {}
        for name in ('ccw', 'cw', 'all'):
            chosen = [s for s in kept
                      if name == 'all' or s in steps[name]]
            if not chosen:
                log.error(f'{name}: no usable steps')
                continue
            results[name] = r = fit_steps(chosen)
            log.info(f'{name:>3}: K = {r["k"]:8.1f} counts/rad '
                     f'(forward {r["k_forward"]:.1f}, left '
                     f'{r["k_left"]:.1f}), sweep {r["sweep_deg"]:.1f} deg, '
                     f'fit error {r["rms_deg"]:.2f} deg RMS, '
                     f'{len(chosen)} steps')
        if 'all' not in results:
            return
        k = results['all']
        # Mouse 2 at p (x fwd, y left) from mouse 1: rotation w moves it at
        # w * (-p_y, p_x), so per radian: forward = -p_y, left = p_x.
        px, py = k['k_left'] * metres, -k['k_forward'] * metres
        log.info(f'At {self.cpi} CPI, mouse 2 sits {px * 100:+.1f} cm '
                 f'forward, {py * 100:+.1f} cm left of mouse 1 '
                 f'({math.hypot(px, py) * 100:.1f} cm; measured '
                 f'{self.spacing * 100:.1f} cm).')
        if 'ccw' in results and 'cw' in results:
            spread = abs(results['ccw']['k'] - results['cw']['k'])
            log.info(f'CCW vs CW difference in K: '
                     f'{spread / abs(k["k"]) * 100:.1f}%.')
        log.info(f'Compass turned {ratio:.3f}x the wheel-odometry angle.')
        log.info(f'Stops: {self.stops_path}')
        log.info(f'Stream: {self.stream_path}')

    def close(self):
        self.stop()
        with self.lock:
            self.stream_file.close()


def main(args=None):
    # Keep ROS up on Ctrl+C so the final stop command still reaches the base.
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = RotationCalibration()
    spinner = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spinner.start()
    try:
        node.run()
    except KeyboardInterrupt:
        node.get_logger().warn('Interrupted; base stopped.')
    except RuntimeError as error:
        node.get_logger().error(f'Calibration stopped: {error}')
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
