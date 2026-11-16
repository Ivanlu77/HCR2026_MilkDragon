"""
Optical-mouse floor odometry for the omni base.

An HP optical mouse (03F0:094A) rides under the chassis and measures the
floor sliding past it, which is immune to wheel slip, wheel creep and
wrong wheel geometry. This node turns its raw counts into a body-frame
velocity and publishes it as ``nav_msgs/Odometry`` (twist only) for the
EKF, which fuses it with the wheel encoders and the IMU yaw rate.

Ported from the ``base-odometry`` branch (``odometry/base.py``), which
calibrated this mouse's mounting: -1.21 degrees off the robot's x axis
at (3.4, 1.7) mm from the centre. The scale, 587.9 counts per inch, was
re-measured on 2026-11-06 with ``mouse_distance_test``: three straight
runs, 30088 counts over a tape-measured 1.30 m in total.

The mouse cannot see rotation about its own sensor, so yaw comes from the
wheels and IMU. If the mouse goes silent while the wheels say the base is
translating, it has lost the floor; the node then stops publishing so
the EKF falls back to wheel velocity until counts return.
"""

import fcntl
import math
import os
import struct
import threading
import time

from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node

# struct input_event on 64-bit Linux: timeval (2 x long), type, code, value.
_EVENT = struct.Struct('llHHi')
_EV_REL, _REL_X, _REL_Y = 0x02, 0x00, 0x01
_EVIOCGRAB = 0x40044590
_METRES_PER_INCH = 0.0254


def counts_to_body_velocity(dx, dy, dt, counts_per_inch, mount_yaw_deg,
                            mount_xy, yaw_rate):
    """
    Convert mouse counts over ``dt`` seconds into base-centre velocity.

    Mouse raw axes: +x to the mouse's right, +y toward the user. With the
    mouse's front facing the robot front, forward = -dy and left = -dx.
    ``mount_yaw_deg`` rotates that into the robot frame (x forward,
    y left). The sensor sits at ``mount_xy`` from the base centre, so a
    turning base also sweeps it sideways by ``w x p``; that arc is removed.
    """
    if dt <= 0:
        raise ValueError('dt must be positive')
    scale = _METRES_PER_INCH / counts_per_inch / dt
    forward, left = -dy * scale, -dx * scale
    c = math.cos(math.radians(mount_yaw_deg))
    s = math.sin(math.radians(mount_yaw_deg))
    vx = c * forward - s * left
    vy = s * forward + c * left
    px, py = mount_xy
    return vx + yaw_rate * py, vy - yaw_rate * px


class MouseReader:
    """Background thread accumulating REL_X/REL_Y from one evdev device."""

    def __init__(self, path, grab, logger):
        self.path, self.grab, self.logger = path, grab, logger
        self.lock = threading.Lock()
        self.dx = self.dy = 0
        self.last_event = 0.0
        self.connected = False
        self.error = None
        threading.Thread(target=self._run, daemon=True).start()

    def take(self):
        """Return and clear the counts accumulated since the last call."""
        with self.lock:
            dx, dy, self.dx, self.dy = self.dx, self.dy, 0, 0
            return dx, dy

    def _run(self):
        while True:
            try:
                fd = os.open(self.path, os.O_RDONLY)
            except OSError as error:
                if str(error) != self.error:
                    self.error = str(error)
                    self.logger.error(
                        f'Cannot open odometry mouse {self.path}: {error}. '
                        'Is config/99-mlkdrg-odom-mouse.rules installed? '
                        'Retrying every second; EKF uses wheels meanwhile.'
                    )
                time.sleep(1.0)
                continue
            try:
                if self.grab:
                    # Exclusive: the desktop stops seeing this mouse.
                    fcntl.ioctl(fd, _EVIOCGRAB, 1)
                self.error = None
                self.connected = True
                self.logger.info(f'Odometry mouse open: {self.path}')
                self._read_loop(fd)
            except OSError as error:
                self.logger.error(f'Odometry mouse lost: {error}')
            finally:
                self.connected = False
                os.close(fd)
            time.sleep(1.0)

    def _read_loop(self, fd):
        while True:
            data = os.read(fd, _EVENT.size * 64)
            if not data:
                raise OSError('device closed')
            for offset in range(0, len(data) - _EVENT.size + 1, _EVENT.size):
                _, _, kind, code, value = _EVENT.unpack_from(data, offset)
                if kind != _EV_REL or code not in (_REL_X, _REL_Y):
                    continue
                with self.lock:
                    if code == _REL_X:
                        self.dx += value
                    else:
                        self.dy += value
                    self.last_event = time.monotonic()


class MouseOdometry(Node):
    """Publish mouse-derived body velocity for robot_localization."""

    def __init__(self):
        super().__init__('mouse_odom')
        self.declare_parameter(
            'device',
            '/dev/input/by-path/platform-3610000.usb-usb-0:1.1:1.0-event-mouse',
        )
        self.declare_parameter('grab', True)
        self.declare_parameter('counts_per_inch', 587.9)
        self.declare_parameter('mount_yaw_deg', -1.21)
        self.declare_parameter('mount_xy', [0.0034, 0.0017])
        self.declare_parameter('rate_hz', 50.0)
        self.declare_parameter('odom_topic', '/mouse/odom')
        self.declare_parameter('wheel_odom_topic', '/wheel/odom')
        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('base_frame', 'base_link')
        # Twist stddev = static + relative * |v|. A CPI error scales with
        # distance; the floor keeps the filter from over-trusting zero.
        self.declare_parameter('static_stddev', 0.002)
        self.declare_parameter('relative_stddev', 0.02)
        # Wheels faster than this with no counts for lost_time_s means the
        # sensor has lost the floor.
        self.declare_parameter('lost_speed', 0.03)
        self.declare_parameter('lost_time_s', 0.3)

        param = self.get_parameter
        self.cpi = float(param('counts_per_inch').value)
        self.mount_yaw = float(param('mount_yaw_deg').value)
        self.mount_xy = [float(v) for v in param('mount_xy').value]
        if self.cpi <= 0 or len(self.mount_xy) != 2:
            raise ValueError('counts_per_inch > 0 and mount_xy=[x, y]')
        self.odom_frame = param('odom_frame').value
        self.base_frame = param('base_frame').value
        self.static_stddev = float(param('static_stddev').value)
        self.relative_stddev = float(param('relative_stddev').value)
        self.lost_speed = float(param('lost_speed').value)
        self.lost_time = float(param('lost_time_s').value)

        self.wheel_speed = 0.0
        self.yaw_rate = 0.0
        self.moving_since = None
        self.lost = False
        self.reader = MouseReader(
            param('device').value, bool(param('grab').value),
            self.get_logger(),
        )
        self.publisher = self.create_publisher(
            Odometry, param('odom_topic').value, 10
        )
        self.create_subscription(
            Odometry, param('wheel_odom_topic').value, self.on_wheel, 10
        )
        self.last_tick = time.monotonic()
        self.create_timer(1.0 / float(param('rate_hz').value), self.tick)

    def on_wheel(self, message):
        twist = message.twist.twist
        self.wheel_speed = math.hypot(twist.linear.x, twist.linear.y)
        self.yaw_rate = twist.angular.z

    def tick(self):
        now = time.monotonic()
        dt, self.last_tick = now - self.last_tick, now
        dx, dy = self.reader.take()
        if not self.reader.connected or dt <= 0:
            return

        if self.wheel_speed > self.lost_speed:
            if self.moving_since is None:
                self.moving_since = now
            silent_for = now - max(self.reader.last_event, self.moving_since)
            lost = silent_for > self.lost_time
        else:
            self.moving_since = None
            lost = False
        if lost != self.lost:
            self.lost = lost
            log = self.get_logger()
            if lost:
                log.warn('Mouse silent while wheels move: lost the floor? '
                         'EKF falling back to wheel velocity.')
            else:
                log.info('Mouse tracking the floor again.')
        if lost:
            return

        vx, vy = counts_to_body_velocity(
            dx, dy, dt, self.cpi, self.mount_yaw, self.mount_xy,
            self.yaw_rate,
        )
        message = Odometry()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = self.odom_frame
        message.child_frame_id = self.base_frame
        message.twist.twist.linear.x = vx
        message.twist.twist.linear.y = vy
        cov = message.twist.covariance
        for index, value in ((0, vx), (7, vy)):
            stddev = self.static_stddev + self.relative_stddev * abs(value)
            cov[index] = stddev ** 2
        # Unmeasured: z, roll, pitch and yaw rate.
        for index in (14, 21, 28, 35):
            cov[index] = 1e6
        for index in (0, 7, 14, 21, 28, 35):
            message.pose.covariance[index] = 1e6
        self.publisher.publish(message)


def main(args=None):
    rclpy.init(args=args)
    node = MouseOdometry()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
