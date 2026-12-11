"""
Phone compass heading for the omni base.

A phone lying flat on the base runs the Phone IMU app from the
``base-odometry`` branch (``odometry/phone_imu_app``), which streams JSON
over UDP. This node turns its magnetometer-referenced yaw (Android
rotation vector, ``yaw_rv``) into a ``sensor_msgs/Imu`` orientation for the
EKF. The gyros give smooth short-term yaw but drift; the compass does not
drift, so the EKF uses it as a slow anchor for heading.

Ported from ``odometry/phone_imu.py``:

* Packet times are the phone's boot clock. The PC offset is the minimum
  of (receive - send) over a sliding window: Wi-Fi queueing only ever
  delays packets, so the minimum is the offset plus the smallest delay.
* Wi-Fi batches packets by up to ~250 ms, so each message is stamped with
  its measurement time; the EKF's lagged-data smoothing places it.
* Readings are skipped while the magnetometer looks disturbed (field
  outside the Earth's 25-65 uT range, or low Android accuracy), which
  happens near motors, batteries and steel.

Angles: ENU, radians counter-clockwise from east.

Once a second the node also publishes ``/phone/compass_status``, a JSON
string saying which port it listens on, which phone is sending, and how
long ago a packet arrived and was used. The debug console shows it.
"""

import collections
import json
import math
import socket
import threading
import time

from geometry_msgs.msg import Quaternion
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Imu
from std_msgs.msg import String


def wrap(angle):
    """Wrap an angle to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_quaternion(yaw):
    """Quaternion for a pure rotation about +z."""
    return Quaternion(x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2))


def magnetometer_trusted(packet, field_range, min_accuracy):
    """Return (trusted, field_magnitude_uT) for one app packet."""
    mag = packet.get('mag') or [None, None, None]
    if any(value is None for value in mag):
        return False, float('nan')
    field = math.sqrt(sum(value * value for value in mag))
    accuracy = packet.get('mag_acc')
    accuracy = -1 if accuracy is None else accuracy
    trusted = (accuracy >= min_accuracy
               and field_range[0] <= field <= field_range[1])
    return trusted, field


class ClockSync:
    """Map phone boot-clock seconds onto PC wall-clock seconds."""

    def __init__(self, window_s=10.0):
        self.window = window_s
        self.samples = collections.deque()
        self.offset = None

    def update(self, received, sent):
        self.samples.append((received, received - sent))
        while self.samples[0][0] < received - self.window:
            self.samples.popleft()
        self.offset = min(offset for _, offset in self.samples)

    def to_pc(self, phone_time, now):
        # Never stamp a measurement in the future.
        return min(now, phone_time + self.offset)


class PhoneCompass(Node):
    """Publish the phone's compass yaw as an Imu orientation."""

    def __init__(self):
        super().__init__('phone_compass')
        self.declare_parameter('port', 5005)
        # Accept packets only from this address; empty accepts any sender.
        self.declare_parameter('phone_ip', '')
        self.declare_parameter('topic', '/phone/imu')
        self.declare_parameter('frame_id', 'base_link')
        # Direction of the phone's top edge in the robot frame; 0 means it
        # points at the robot front. A constant error here only rotates
        # the odom frame and does not distort the map.
        self.declare_parameter('mount_yaw_deg', 0.0)
        # Magnetic to true north, east positive.
        self.declare_parameter('declination_deg', 0.0)
        self.declare_parameter('yaw_stddev', 0.1)
        self.declare_parameter('field_range_ut', [25.0, 65.0])
        self.declare_parameter('min_mag_accuracy', 2)

        param = self.get_parameter
        self.phone_ip = str(param('phone_ip').value)
        self.frame_id = param('frame_id').value
        self.yaw_offset = math.radians(
            float(param('declination_deg').value)
            - float(param('mount_yaw_deg').value)
        )
        self.yaw_variance = float(param('yaw_stddev').value) ** 2
        self.field_range = [float(v) for v in param('field_range_ut').value]
        self.min_accuracy = int(param('min_mag_accuracy').value)

        self.publisher = self.create_publisher(
            Imu, param('topic').value, 10
        )
        self.clock_sync = ClockSync()
        self.lock = threading.Lock()
        self.stats = {
            'packets': 0, 'published': 0, 'rejected': 0, 'ignored': 0,
            'field': float('nan'), 'yaw': None, 'sender': None,
            # Wall-clock times, for the status topic.
            'last_packet': None, 'last_used': None, 'ignored_sender': None,
        }
        self.port = int(param('port').value)
        self.status_pub = self.create_publisher(
            String, '/phone/compass_status', 1
        )
        self.create_timer(1.0, self._publish_status)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        port = int(param('port').value)
        self.sock.bind(('0.0.0.0', port))
        self.sock.settimeout(0.5)
        threading.Thread(target=self._receive, daemon=True).start()
        self.create_timer(5.0, self._report)
        source = self.phone_ip or 'any sender'
        self.get_logger().info(f'Listening on UDP {port} for {source}')

    def _receive(self):
        while rclpy.ok():
            try:
                data, address = self.sock.recvfrom(4096)
                packet = json.loads(data)
            except socket.timeout:
                continue
            except (OSError, ValueError):
                continue
            if self.phone_ip and address[0] != self.phone_ip:
                with self.lock:
                    self.stats['ignored'] += 1
                    self.stats['ignored_sender'] = address[0]
                continue
            self._handle(packet, address[0])

    def _handle(self, packet, sender):
        now = time.time()
        with self.lock:
            self.stats['packets'] += 1
            self.stats['sender'] = sender
            self.stats['last_packet'] = now
        sent = packet.get('t')
        yaw = packet.get('yaw_rv')
        if sent is None or yaw is None:
            return
        self.clock_sync.update(now, sent)
        measured = packet.get('t_grv') or sent
        stamp = self.clock_sync.to_pc(measured, now)

        trusted, field = magnetometer_trusted(
            packet, self.field_range, self.min_accuracy
        )
        robot_yaw = wrap(yaw + self.yaw_offset)
        with self.lock:
            self.stats['field'] = field
            self.stats['yaw'] = robot_yaw
            if not trusted:
                self.stats['rejected'] += 1
                return
            self.stats['published'] += 1
            self.stats['last_used'] = now

        message = Imu()
        message.header.stamp = Time(
            nanoseconds=int(stamp * 1e9)
        ).to_msg()
        message.header.frame_id = self.frame_id
        message.orientation = yaw_quaternion(robot_yaw)
        # Only yaw is measured; roll and pitch are effectively unknown.
        message.orientation_covariance = [
            1e6, 0.0, 0.0,
            0.0, 1e6, 0.0,
            0.0, 0.0, self.yaw_variance,
        ]
        message.angular_velocity_covariance[0] = -1.0
        message.linear_acceleration_covariance[0] = -1.0
        self.publisher.publish(message)

    def _publish_status(self):
        now = time.time()
        with self.lock:
            stats = dict(self.stats)

        def age(stamp):
            return None if stamp is None else round(now - stamp, 2)

        field = stats['field']
        self.status_pub.publish(String(data=json.dumps({
            'port': self.port,
            'phone_ip': self.phone_ip,
            'sender': stats['sender'],
            'ignored_sender': stats['ignored_sender'],
            'packet_age_s': age(stats['last_packet']),
            'used_age_s': age(stats['last_used']),
            'field_ut': None if math.isnan(field) else round(field, 1),
            'bearing_deg': None if stats['yaw'] is None else round(
                (90.0 - math.degrees(stats['yaw'])) % 360.0, 1
            ),
        })))

    def _report(self):
        with self.lock:
            stats = dict(self.stats)
            for key in ('packets', 'published', 'rejected', 'ignored'):
                self.stats[key] = 0
        log = self.get_logger()
        if stats['packets'] == 0:
            hint = (f' ({stats["ignored"]} from other senders)'
                    if stats['ignored'] else '')
            log.warn('No packets from the phone in 5 s' + hint + '. Is '
                     'the Phone IMU app open, with its target set to this '
                     'PC at the same port?')
            return
        bearing = (float('nan') if stats['yaw'] is None
                   else (90.0 - math.degrees(stats['yaw'])) % 360.0)
        log.info(
            f'{stats["packets"] / 5.0:.0f} Hz from {stats["sender"]}, '
            f'used {stats["published"]}, disturbed {stats["rejected"]}, '
            f'|B|={stats["field"]:.1f} uT, robot bearing {bearing:.1f} deg'
        )


def main(args=None):
    rclpy.init(args=args)
    node = PhoneCompass()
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
