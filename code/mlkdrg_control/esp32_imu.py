"""
BNO08x IMU on a USB ESP32-C3: robot heading and full orientation.

A GY-BNO08X board on the base talks I2C to a Seeed XIAO ESP32-C3, which
runs ``firmware/esp32_imu`` and prints one line per reading at 100 Hz::

    $IMU,t_us,qw,qx,qy,qz,head_acc,gx,gy,gz,ax,ay,az,acc_q,acc_g,acc_a,acc_m*CS

The quaternion is the BNO08x game rotation vector: gyro and
accelerometer fused on the chip, without the magnetometer, in a world
frame with z up (ENU-like) whose yaw origin is arbitrary and drifts
slowly. The magnetometer is left out on purpose: on the robot, motors and
steel bend its field, and when the chip started to trust it the heading
could jump. Odometry needs only the change of heading (the EKF takes it
relative) and RTAB-Map corrects the slow drift against the map, so the
"bearing" this node reports is not a compass bearing. ``head_acc`` is the
chip's heading accuracy in radians, or negative when there is none (the
game rotation vector has none); ``acc_*`` are its calibration status 0
(unreliable) to 3 (high) for the quaternion, gyro, accelerometer and
magnetometer. ``CS`` is the XOR of the characters between ``$`` and
``*``. Lines starting with ``#`` are the firmware's log. The first
readings after the firmware (re)starts the sensor are not settled, so
they are ignored for ``settle_s`` after the port opens and after every
log line.

The node publishes:

* ``/bno/imu``: the robot heading as a ``sensor_msgs/Imu`` in
  ``base_link``, yaw and yaw rate only, as ``phone_compass`` does on
  ``/phone/imu``, so it can correct the wheel heading during turns
  (``move_to_server``'s ``turn_heading``) or anchor the EKF
  (``odom:=mouse_bno`` / ``wheel_bno``). Over USB there is no Wi-Fi lag:
  readings are stamped when they arrive.
* ``/bno/imu_full``: the board's full orientation (roll, pitch, yaw),
  calibrated gyro and acceleration including gravity, in ``bno_link``,
  with the yaw covariance from ``head_acc`` (``yaw_stddev`` without it).
* ``/bno/compass_status``: once a second, a JSON string with the port,
  whether the board answers, its accuracy and the heading. The debug
  console shows it.

The robot's heading is the direction of one board axis (``heading_axis``,
default the silkscreen +X arrow) projected onto the horizontal plane, so
the board may be mounted flat or on its side. The yaw rate is the gyro
turned into the world frame (its vertical component).

The ``~/save_calibration`` service stores the BNO08x's current
calibration in its own flash.

Angles: ENU, radians counter-clockwise from east.
"""

import functools
import glob
import json
import math
import threading
import time

from geometry_msgs.msg import Quaternion, TransformStamped
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Imu
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import StaticTransformBroadcaster

try:
    import serial
except ImportError:  # reported when the node starts
    serial = None

AXES = {'x': 0, 'y': 1, 'z': 2}
PORT_PATTERN = '/dev/serial/by-id/usb-Espressif_*'
FIELDS = ('t_us', 'qw', 'qx', 'qy', 'qz', 'head_acc', 'gx', 'gy', 'gz',
          'ax', 'ay', 'az', 'acc_q', 'acc_g', 'acc_a', 'acc_m')


def wrap(angle):
    """Wrap an angle to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_quaternion(yaw):
    """Quaternion for a pure rotation about +z."""
    return Quaternion(x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2))


def rotation_matrix(w, x, y, z):
    """Rows of the matrix turning board vectors into world (ENU) ones."""
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
        (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
        (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)),
    )


def parse_line(line):
    """
    Return one reading of the firmware as a dict, or None.

    None for log lines, partial lines, bad checksums and a zero
    quaternion. ``quat`` is normalised (w, x, y, z).
    """
    line = line.strip()
    if not line.startswith('$') or '*' not in line:
        return None
    body, _, checksum = line[1:].rpartition('*')
    try:
        expected = int(checksum, 16)
    except ValueError:
        return None
    if functools.reduce(lambda acc, c: acc ^ ord(c), body, 0) != expected:
        return None
    parts = body.split(',')
    if parts[0] != 'IMU' or len(parts) != len(FIELDS) + 1:
        return None
    try:
        values = dict(zip(FIELDS, (float(v) for v in parts[1:])))
    except ValueError:
        return None
    if not all(math.isfinite(v) for v in values.values()):
        return None
    quat = [values[k] for k in ('qw', 'qx', 'qy', 'qz')]
    norm = math.sqrt(sum(q * q for q in quat))
    if norm < 0.5:
        return None
    return {
        'quat': [q / norm for q in quat],
        'gyro': [values['gx'], values['gy'], values['gz']],
        'accel': [values['ax'], values['ay'], values['az']],
        'head_acc': values['head_acc'],
        'accuracy': int(values['acc_q']),
        'gyro_accuracy': int(values['acc_g']),
        'accel_accuracy': int(values['acc_a']),
        'mag_accuracy': int(values['acc_m']),
    }


def heading_of(reading, axis_index):
    """
    Return (yaw, horizontal, yaw_rate) of one reading.

    ``yaw``: ENU direction of the board axis on the horizontal plane.
    ``horizontal``: length of that projection, near 0 when the axis
    points up or down and the yaw means nothing. ``yaw_rate``: rad/s
    about the world's vertical.
    """
    matrix = rotation_matrix(*reading['quat'])
    east = matrix[0][axis_index]
    north = matrix[1][axis_index]
    gyro = reading['gyro']
    yaw_rate = sum(matrix[2][i] * gyro[i] for i in range(3))
    return math.atan2(north, east), math.hypot(east, north), yaw_rate


def _unit(v):
    n = math.sqrt(sum(c * c for c in v))
    if n < 1e-9:
        raise ValueError('zero vector')
    return [c / n for c in v]


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]]


def base_axes(axis_index, mount_yaw, level_up):
    """
    Return the base_link x, y and z axes in the board frame, as rows.

    ``level_up``: the up direction in the board frame while the robot
    stands still on level ground (the mean accelerometer reading). It is
    the robot's z. The robot's x (front) is the board axis ``axis_index``
    laid onto the plane normal to it, turned by ``-mount_yaw`` about z,
    so ``mount_yaw`` is where that axis points in the robot frame.
    """
    up = _unit(level_up)
    axis = [0.0, 0.0, 0.0]
    axis[axis_index] = 1.0
    along = sum(a * u for a, u in zip(axis, up))
    fx = [a - along * u for a, u in zip(axis, up)]
    if math.sqrt(sum(c * c for c in fx)) < 0.2:
        raise ValueError('heading_axis is nearly parallel to level_up')
    fx = _unit(fx)
    fy = _cross(up, fx)
    c, s = math.cos(mount_yaw), math.sin(mount_yaw)
    x = [c * a - s * b for a, b in zip(fx, fy)]
    return (x, _cross(up, x), up)


def robot_attitude(reading, axes):
    """
    Return (yaw, roll, pitch, horizontal, yaw_rate) of the robot.

    ``axes`` from ``base_axes``. Angles in radians, yaw ENU from east
    (before declination). ``horizontal`` as in ``heading_of``, for the
    robot's x axis.
    """
    m = rotation_matrix(*reading['quat'])
    # Columns of world-from-base: each base axis turned into the world.
    cols = [[sum(m[r][k] * axis[k] for k in range(3)) for r in range(3)]
            for axis in axes]
    x_w, y_w, z_w = cols
    yaw = math.atan2(x_w[1], x_w[0])
    pitch = math.asin(max(-1.0, min(1.0, -x_w[2])))
    roll = math.atan2(y_w[2], z_w[2])
    gyro = reading['gyro']
    yaw_rate = sum(m[2][i] * gyro[i] for i in range(3))
    return yaw, roll, pitch, math.hypot(x_w[0], x_w[1]), yaw_rate


def matrix_quaternion(rows):
    """(w, x, y, z) of a proper rotation matrix given as rows."""
    (a, b, c), (d, e, f), (g, h, i) = rows
    trace = a + e + i
    if trace > 0:
        s = 2.0 * math.sqrt(trace + 1.0)
        q = (0.25 * s, (h - f) / s, (c - g) / s, (d - b) / s)
    elif a > e and a > i:
        s = 2.0 * math.sqrt(1.0 + a - e - i)
        q = ((h - f) / s, 0.25 * s, (b + d) / s, (c + g) / s)
    elif e > i:
        s = 2.0 * math.sqrt(1.0 + e - a - i)
        q = ((c - g) / s, (b + d) / s, 0.25 * s, (f + h) / s)
    else:
        s = 2.0 * math.sqrt(1.0 + i - a - e)
        q = ((d - b) / s, (c + g) / s, (f + h) / s, 0.25 * s)
    return q if q[0] >= 0 else tuple(-v for v in q)


def orientation_covariance(head_acc, tilt_std=0.02, max_std=3.14,
                           unknown_std=0.05):
    """
    Diagonal roll/pitch/yaw covariance, yaw from the heading accuracy.

    A negative ``head_acc`` means the firmware has none: ``unknown_std``.
    """
    if head_acc < 0:
        yaw_std = unknown_std
    else:
        yaw_std = min(max(head_acc, 0.01), max_std)
    return [tilt_std ** 2, 0.0, 0.0,
            0.0, tilt_std ** 2, 0.0,
            0.0, 0.0, yaw_std ** 2]


def find_port(port):
    """Resolve ``auto`` to the first Espressif USB serial device."""
    if port != 'auto':
        return port
    matches = sorted(glob.glob(PORT_PATTERN))
    return matches[0] if matches else None


class Esp32Imu(Node):
    """Publish the BNO08x heading and orientation from the ESP32."""

    def __init__(self):
        super().__init__('esp32_imu')
        # auto: the first Espressif USB serial device, whatever its MAC.
        self.declare_parameter('port', 'auto')
        self.declare_parameter('topic', '/bno/imu')
        self.declare_parameter('full_topic', '/bno/imu_full')
        self.declare_parameter('frame_id', 'base_link')
        self.declare_parameter('full_frame_id', 'bno_link')
        # The board axis that points at the robot front: x, y or z.
        self.declare_parameter('heading_axis', 'x')
        # Direction of that axis in the robot frame; 0 means it points at
        # the robot front. A constant error here only rotates the odom
        # frame and does not distort the map.
        self.declare_parameter('mount_yaw_deg', 0.0)
        # Up in the board frame with the robot still on level ground (the
        # mean accelerometer, any scale; ~/calibrate_level measures it).
        # All zero: no level calibration, the heading is heading_axis
        # projected on the horizontal and roll/pitch are not known.
        self.declare_parameter('level_up', [0.0, 0.0, 0.0])
        # Publish base_link -> bno_link (rotation from the level
        # calibration, translation mount_xyz) for /bno/imu_full.
        self.declare_parameter('publish_tf', True)
        self.declare_parameter('mount_xyz', [0.0, 0.0, 0.0])
        # Magnetic to true north, east positive.
        self.declare_parameter('declination_deg', 0.0)
        self.declare_parameter('yaw_stddev', 0.03)
        self.declare_parameter('yaw_rate_stddev', 0.02)
        self.declare_parameter('gyro_variance', 2.5e-5)
        self.declare_parameter('accel_variance', 0.01)
        # Readings below this accuracy (0-3) are not published on topic.
        self.declare_parameter('min_accuracy', 0)
        # Below this the axis is nearly vertical and has no heading.
        self.declare_parameter('min_horizontal', 0.2)
        # Ignore readings this long after the sensor (re)starts.
        self.declare_parameter('settle_s', 0.5)

        param = self.get_parameter
        self.port_setting = str(param('port').value)
        self.port = self.port_setting
        self.frame_id = str(param('frame_id').value)
        self.full_frame_id = str(param('full_frame_id').value)
        axis = str(param('heading_axis').value).lower()
        if axis not in AXES:
            raise ValueError("heading_axis must be 'x', 'y' or 'z'")
        self.axis = axis
        self.axis_index = AXES[axis]
        self.mount_yaw = math.radians(float(param('mount_yaw_deg').value))
        self.declination = math.radians(
            float(param('declination_deg').value))
        self.yaw_offset = self.declination - self.mount_yaw
        self.axes = None            # base_link axes in the board frame
        level_up = [float(v) for v in param('level_up').value]
        if any(level_up):
            self.axes = base_axes(self.axis_index, self.mount_yaw, level_up)
        self.mount_xyz = [float(v) for v in param('mount_xyz').value]
        self.tf_broadcaster = None
        if bool(param('publish_tf').value):
            self.tf_broadcaster = StaticTransformBroadcaster(self)
        self.accel_window = None    # [sum x, y, z, n, sum |a|^2] or None
        self.yaw_stddev = float(param('yaw_stddev').value)
        self.yaw_variance = self.yaw_stddev ** 2
        self.rate_variance = float(param('yaw_rate_stddev').value) ** 2
        self.gyro_variance = float(param('gyro_variance').value)
        self.accel_variance = float(param('accel_variance').value)
        self.min_accuracy = int(param('min_accuracy').value)
        self.min_horizontal = float(param('min_horizontal').value)
        self.settle = float(param('settle_s').value)
        self.settle_until = 0.0     # monotonic; only the reader uses it

        self.publisher = self.create_publisher(Imu, param('topic').value, 10)
        self.full_publisher = self.create_publisher(
            Imu, param('full_topic').value, 10)
        self.status_pub = self.create_publisher(
            String, '/bno/compass_status', 1
        )
        self.create_service(
            Trigger, '~/save_calibration', self._on_save_calibration)
        self.create_service(
            Trigger, '~/calibrate_level', self._on_calibrate_level)
        self.lock = threading.Lock()
        self.link = None            # the open serial port, for commands
        self.stats = {
            'open': False, 'error': '', 'log': '',
            'readings': 0, 'published': 0, 'low_accuracy': 0, 'vertical': 0,
            'accuracy': None, 'mag_accuracy': None, 'head_acc': None,
            'yaw': None, 'horizontal': None, 'roll': None, 'pitch': None,
            # Wall-clock times, for the status topic.
            'last_reading': None, 'last_used': None,
        }
        self.rate_count = 0
        self.rate_hz = 0.0
        self.running = True
        self.reader = None
        self.create_timer(1.0, self._publish_status)
        self.create_timer(5.0, self._report)
        if serial is None:
            self.stats['error'] = 'pyserial is not installed'
            self.get_logger().error('pyserial is not installed')
        else:
            self.reader = threading.Thread(
                target=self._read_loop, daemon=True)
            self.reader.start()
        self.get_logger().info(
            f'Reading the BNO08x on the ESP32 ({self.port_setting}); '
            f'heading axis +{axis.upper()}'
        )
        if self.axes is not None:
            self._publish_mount_tf()
            self.get_logger().info(
                'Level calibration: robot up in the board frame '
                f'{[round(v, 4) for v in self.axes[2]]}')

    def close(self):
        """Stop reading; call before destroying the node."""
        self.running = False
        if self.reader is not None:
            try:
                # Within the serial timeout (0.5 s).
                self.reader.join(1.0)
            except KeyboardInterrupt:   # a second Ctrl+C
                pass

    # ---- serial --------------------------------------------------------

    def _read_loop(self):
        while self.running:
            port = find_port(self.port_setting)
            if port is None:
                with self.lock:
                    self.stats['open'] = False
                    self.stats['error'] = 'no ESP32 found on USB'
                time.sleep(1.0)
                continue
            self.port = port
            try:
                link = serial.Serial(port, 115200, timeout=0.5)
            except (OSError, serial.SerialException) as error:
                with self.lock:
                    self.stats['open'] = False
                    self.stats['error'] = str(error)
                time.sleep(1.0)
                continue
            with self.lock:
                self.link = link
                self.stats['open'] = True
                self.stats['error'] = ''
            self.get_logger().info(f'Opened {port}')
            self.settle_until = time.monotonic() + self.settle
            try:
                while self.running:
                    raw = link.readline()
                    if not raw:
                        continue
                    line = raw.decode('ascii', errors='replace').strip()
                    if line.startswith('#'):
                        # The firmware logs while it (re)starts the sensor.
                        self.settle_until = time.monotonic() + self.settle
                        with self.lock:
                            self.stats['log'] = line[1:].strip()
                        self.get_logger().info(f'esp32: {line[1:].strip()}')
                        continue
                    reading = parse_line(line)
                    if (reading is not None
                            and time.monotonic() >= self.settle_until):
                        self._handle(reading)
            except (OSError, serial.SerialException) as error:
                with self.lock:
                    self.stats['open'] = False
                    self.stats['error'] = str(error)
                if self.running:
                    self.get_logger().warn(f'Lost {port}: {error}')
            except Exception:   # the context shut down mid-publish
                if self.running and rclpy.ok():
                    raise
            finally:
                with self.lock:
                    self.link = None
                try:
                    link.close()
                except (OSError, serial.SerialException):
                    pass
            if self.running:
                time.sleep(1.0)

    def _on_save_calibration(self, request, response):
        with self.lock:
            link = self.link
            if link is None:
                response.success = False
                response.message = 'the ESP32 is not connected'
                return response
            try:
                link.write(b's')
            except (OSError, serial.SerialException) as error:
                response.success = False
                response.message = str(error)
                return response
        response.success = True
        response.message = 'saving; the node log shows "CAL saved rc=0"'
        return response

    def _on_calibrate_level(self, request, response):
        """Average the accelerometer for 3 s; the robot must be still."""
        with self.lock:
            if self.link is None:
                response.success = False
                response.message = 'the ESP32 is not connected'
                return response
            self.accel_window = [0.0, 0.0, 0.0, 0, 0.0]
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            time.sleep(0.05)
        with self.lock:
            sx, sy, sz, n, sq = self.accel_window
            self.accel_window = None
        if n < 50:
            response.success = False
            response.message = f'only {n} readings in 3 s'
            return response
        mean = [sx / n, sy / n, sz / n]
        norm = math.sqrt(sum(c * c for c in mean))
        # Spread of the magnitude: vibration or motion while sampling.
        spread = math.sqrt(max(sq / n - norm * norm, 0.0))
        if not 9.0 < norm < 10.6 or spread > 0.3:
            response.success = False
            response.message = (f'not still: |a| {norm:.2f} m/s^2, '
                                f'spread {spread:.2f}')
            return response
        try:
            axes = base_axes(self.axis_index, self.mount_yaw, mean)
        except ValueError as error:
            response.success = False
            response.message = str(error)
            return response
        old = self.axes
        self.axes = axes
        self._publish_mount_tf()
        up = [round(c, 4) for c in axes[2]]
        tilt = math.degrees(math.acos(
            max(-1.0, min(1.0, sum(a * b for a, b in zip(old[2], axes[2]))))
        )) if old is not None else None
        response.success = True
        response.message = (
            f'level_up: {up} (applied now; put it in odometry_sensors.yaml '
            'to keep it)' + ('' if tilt is None else
                             f'; {tilt:.2f} deg from the configured one'))
        self.get_logger().info(response.message)
        return response

    def _collect_level(self, reading):
        with self.lock:
            window = self.accel_window
            if window is None:
                return
            a = reading['accel']
            window[0] += a[0]
            window[1] += a[1]
            window[2] += a[2]
            window[3] += 1
            window[4] += a[0] * a[0] + a[1] * a[1] + a[2] * a[2]

    def _publish_mount_tf(self):
        if self.tf_broadcaster is None or self.axes is None:
            return
        # Rows of base_axes turn board vectors into base_link ones, so it
        # is the rotation of bno_link in base_link.
        w, x, y, z = matrix_quaternion(self.axes)
        transform = TransformStamped()
        transform.header.stamp = self.get_clock().now().to_msg()
        transform.header.frame_id = self.frame_id
        transform.child_frame_id = self.full_frame_id
        tx, ty, tz = (self.mount_xyz + [0.0, 0.0, 0.0])[:3]
        transform.transform.translation.x = tx
        transform.transform.translation.y = ty
        transform.transform.translation.z = tz
        transform.transform.rotation = Quaternion(x=x, y=y, z=z, w=w)
        self.tf_broadcaster.sendTransform(transform)

    def _handle(self, reading):
        now = time.time()
        stamp = self.get_clock().now().to_msg()
        if self.running:
            self._publish_full(reading, stamp)
        self._collect_level(reading)
        roll = pitch = None
        if self.axes is None:
            yaw, horizontal, yaw_rate = heading_of(reading, self.axis_index)
            robot_yaw = wrap(yaw + self.yaw_offset)
        else:
            yaw, roll, pitch, horizontal, yaw_rate = robot_attitude(
                reading, self.axes)
            robot_yaw = wrap(yaw + self.declination)
        accuracy = reading['accuracy']
        with self.lock:
            stats = self.stats
            stats['roll'] = roll
            stats['pitch'] = pitch
            stats['readings'] += 1
            self.rate_count += 1
            stats['last_reading'] = now
            stats['accuracy'] = accuracy
            stats['mag_accuracy'] = reading['mag_accuracy']
            stats['head_acc'] = (reading['head_acc']
                                 if reading['head_acc'] >= 0 else None)
            stats['horizontal'] = horizontal
            if horizontal < self.min_horizontal:
                stats['vertical'] += 1
                stats['yaw'] = None
                return
            stats['yaw'] = robot_yaw
            if accuracy < self.min_accuracy:
                stats['low_accuracy'] += 1
                return
            stats['published'] += 1
            stats['last_used'] = now
        if not self.running:
            return

        message = Imu()
        message.header.stamp = stamp
        message.header.frame_id = self.frame_id
        message.orientation = yaw_quaternion(robot_yaw)
        # Only yaw is published; roll and pitch are left unknown.
        message.orientation_covariance = [
            1e6, 0.0, 0.0,
            0.0, 1e6, 0.0,
            0.0, 0.0, self.yaw_variance,
        ]
        message.angular_velocity.z = yaw_rate
        message.angular_velocity_covariance = [
            1e6, 0.0, 0.0,
            0.0, 1e6, 0.0,
            0.0, 0.0, self.rate_variance,
        ]
        message.linear_acceleration_covariance[0] = -1.0
        self.publisher.publish(message)

    def _publish_full(self, reading, stamp):
        message = Imu()
        message.header.stamp = stamp
        message.header.frame_id = self.full_frame_id
        w, x, y, z = reading['quat']
        message.orientation = Quaternion(x=x, y=y, z=z, w=w)
        message.orientation_covariance = orientation_covariance(
            reading['head_acc'], unknown_std=self.yaw_stddev)
        gx, gy, gz = reading['gyro']
        message.angular_velocity.x = gx
        message.angular_velocity.y = gy
        message.angular_velocity.z = gz
        ax, ay, az = reading['accel']
        message.linear_acceleration.x = ax
        message.linear_acceleration.y = ay
        message.linear_acceleration.z = az
        for i in (0, 4, 8):
            message.angular_velocity_covariance[i] = self.gyro_variance
            message.linear_acceleration_covariance[i] = self.accel_variance
        self.full_publisher.publish(message)

    # ---- reports -------------------------------------------------------

    def _publish_status(self):
        now = time.time()
        with self.lock:
            stats = dict(self.stats)
            self.rate_hz = float(self.rate_count)
            self.rate_count = 0

        def age(stamp):
            return None if stamp is None else round(now - stamp, 2)

        self.status_pub.publish(String(data=json.dumps({
            'port': self.port,
            'open': stats['open'],
            'error': stats['error'],
            'log': stats['log'],
            'axis': self.axis,
            'reading_age_s': age(stats['last_reading']),
            'used_age_s': age(stats['last_used']),
            'rate_hz': self.rate_hz,
            'accuracy': stats['accuracy'],
            'mag_accuracy': stats['mag_accuracy'],
            'heading_accuracy_deg': None if stats['head_acc'] is None
            else round(math.degrees(stats['head_acc']), 1),
            'min_accuracy': self.min_accuracy,
            'horizontal': None if stats['horizontal'] is None
            else round(stats['horizontal'], 2),
            'roll_deg': None if stats['roll'] is None
            else round(math.degrees(stats['roll']), 2),
            'pitch_deg': None if stats['pitch'] is None
            else round(math.degrees(stats['pitch']), 2),
            'bearing_deg': None if stats['yaw'] is None else round(
                (90.0 - math.degrees(stats['yaw'])) % 360.0, 1
            ),
        })))

    def _report(self):
        with self.lock:
            stats = dict(self.stats)
            for key in ('readings', 'published', 'low_accuracy', 'vertical'):
                self.stats[key] = 0
        log = self.get_logger()
        if not stats['open']:
            log.warn(f'Cannot open {self.port}: {stats["error"]}')
            return
        if stats['readings'] == 0:
            log.warn('No readings from the BNO08x in 5 s'
                     + (f' (firmware: {stats["log"]})' if stats['log'] else ''))
            return
        bearing = (float('nan') if stats['yaw'] is None
                   else (90.0 - math.degrees(stats['yaw'])) % 360.0)
        heading = ('heading accuracy n/a' if stats['head_acc'] is None
                   else f'heading +-{math.degrees(stats["head_acc"]):.0f} deg')
        log.info(
            f'{stats["readings"] / 5.0:.0f} Hz, used {stats["published"]}, '
            f'low accuracy {stats["low_accuracy"]}, axis vertical '
            f'{stats["vertical"]}, accuracy {stats["accuracy"]}/3, '
            f'mag {stats["mag_accuracy"]}/3, {heading}, '
            f'robot bearing {bearing:.1f} deg'
            + ('' if stats['roll'] is None else
               f', roll {math.degrees(stats["roll"]):.1f} deg, '
               f'pitch {math.degrees(stats["pitch"]):.1f} deg')
        )


def main(args=None):
    rclpy.init(args=args)
    node = Esp32Imu()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
