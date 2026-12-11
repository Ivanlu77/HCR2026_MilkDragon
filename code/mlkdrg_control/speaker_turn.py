"""
Turn the omni base toward whoever is speaking.

Bridges the reSpeaker XVF3800 sound-localization service into ROS 2.
That service owns the microphone (``sound_localization/server.py``, or
the same server started inside ``voice_node`` by ``xvf_service``); this
node only polls its ``/api/tracking`` endpoint over HTTP, so the two can
run in different processes, Python environments or even machines.

This is a standalone tool: no launch file starts it. The task flow turns
to the user on a wake word through ``/interaction/wake`` and
``/navigation/move_to`` instead. Do not run both at once.

Published:

``/sound/direction`` (geometry_msgs/PoseStamped, ``base_link``)
    Speaker bearing as a yaw-only pose at the base origin, only while the
    service reports a valid direction. Shows as an arrow in RViz.
``/sound/speech`` (std_msgs/Bool)
    Whether the array currently detects speech.

Commands:

``/sound/turn_to_speaker`` (std_srvs/Trigger)
    Turn in place to face the current speaker direction.
``/sound/turn_by`` (std_msgs/Float32, radians, anticlockwise positive)
    Turn in place by a relative angle, e.g. from the voice module's
    wake-word direction estimate.

Turning is closed loop on a heading and publishes ``geometry_msgs/Twist``
on ``cmd_vel_topic`` (``/cmd_vel_turn``, the turn input of twist_mux; use
``/cmd_vel`` when only ``omni_drive`` is running). ``heading_source``
picks the heading:

``odom``
    Yaw of ``nav_msgs/Odometry`` on ``odom_topic`` (the wheel encoders by
    default: measured within 2 degrees over a turn).
``compass``
    Yaw of the phone compass, ``sensor_msgs/Imu`` on ``compass_topic``
    from the ``phone_compass`` node. It arrives 50-300 ms late over Wi-Fi,
    so the turn is slower and waits ``settle_s`` at the target for late
    readings before finishing. The wheel motors disturb it: on this base
    it jumped by up to 90 degrees while turning, so prefer ``odom``.

A turn stops when it reaches the target, times out, or loses its heading.

Angles: the service reports azimuth in [0, 2*pi) with robot front at 0.
``doa_sign`` maps it onto ROS yaw (anticlockwise positive); set it to -1
if a speaker on the robot's left reads near 270 degrees.
"""

import collections
import json
import math
import threading
import time
import urllib.error
import urllib.request

from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu
from std_msgs.msg import Bool, Float32
from std_srvs.srv import Trigger


def wrap(angle):
    """Wrap an angle to (-pi, pi]."""
    wrapped = math.atan2(math.sin(angle), math.cos(angle))
    return math.pi if wrapped == -math.pi else wrapped


def yaw_from_quaternion(q):
    """Yaw of a quaternion about +z."""
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def speaker_yaw(tracking, sign=1, min_energy=0.0, scale=1.0):
    """
    Robot-frame yaw of the speaker from one ``/api/tracking`` reply.

    Returns ``None`` unless the reply marks the direction valid and, when
    ``min_energy`` is positive, reports at least that ``speech_energy``.
    """
    if not tracking or not tracking.get('valid'):
        return None
    if min_energy > 0.0:
        energy = tracking.get('speech_energy')
        if not isinstance(energy, (int, float)) or energy < min_energy:
            return None
    azimuth = tracking.get('azimuth_rad')
    if azimuth is None:
        return None
    try:
        azimuth = float(azimuth)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(azimuth):
        return None
    return wrap(scale * wrap(sign * azimuth))


def stable_direction(yaws, max_spread):
    """
    Circular mean of ``yaws`` if they all lie within ``max_spread`` of it.

    The XVF3800 flags ambient noise as speech and then reports directions
    that jump around; a real talker gives a steady bearing. Returns
    ``None`` for an empty or scattered set.
    """
    if not yaws:
        return None
    mean = math.atan2(sum(math.sin(y) for y in yaws),
                      sum(math.cos(y) for y in yaws))
    if any(abs(wrap(y - mean)) > max_spread for y in yaws):
        return None
    return mean


def turn_rate(error, kp, max_rate, min_rate, tolerance):
    """
    Proportional yaw rate toward ``error`` radians, or 0 when within tolerance.

    A floor of ``min_rate`` keeps the base moving through static friction
    near the target instead of stalling just outside the tolerance.
    """
    if abs(error) <= tolerance:
        return 0.0
    rate = max(-max_rate, min(max_rate, kp * error))
    if abs(rate) < min_rate:
        rate = math.copysign(min_rate, error)
    return rate


class SpeakerTurn(Node):
    """Poll the XVF3800 tracking API and turn the base toward speech."""

    def __init__(self):
        super().__init__('speaker_turn')
        self.declare_parameter('tracking_url',
                               'http://127.0.0.1:8765/api/tracking')
        self.declare_parameter('poll_hz', 20.0)
        self.declare_parameter('doa_sign', 1)
        # Measured bearings are multiplied by this; > 1 if the array
        # under-reports how far off-axis the talker is (robot turns short).
        self.declare_parameter('doa_scale', 1.0)
        self.declare_parameter('frame_id', 'base_link')
        self.declare_parameter('heading_source', 'odom')
        self.declare_parameter('odom_topic', '/wheel/odom')
        self.declare_parameter('compass_topic', '/phone/imu')
        self.declare_parameter('cmd_vel_topic', '/cmd_vel_turn')
        compass = self.get_parameter('heading_source').value == 'compass'
        # Compass defaults are gentler: its readings lag, so a fast turn
        # would overshoot before the controller sees it.
        self.declare_parameter('kp', 1.0 if compass else 1.5)
        self.declare_parameter('max_angular_speed', 0.35 if compass else 0.6)
        self.declare_parameter('min_angular_speed', 0.12)
        self.declare_parameter('yaw_tolerance_deg', 3.0 if compass else 2.0)
        self.declare_parameter('turn_timeout_s', 15.0 if compass else 10.0)
        self.declare_parameter('heading_timeout_s', 1.0 if compass else 0.5)
        # Hold still this long inside the tolerance before finishing, so a
        # lagging heading can reveal an overshoot and be corrected.
        self.declare_parameter('settle_s', 0.6 if compass else 0.0)
        # Directions this close to the front are not worth a turn.
        self.declare_parameter('min_turn_deg', 8.0)
        # Turn on its own after this long of continuous valid speech;
        # 0 disables automatic turning (service / topic only).
        self.declare_parameter('auto_turn_after_s', 0.0)
        # After an automatic turn, wait this long before another one.
        self.declare_parameter('auto_turn_cooldown_s', 3.0)
        # Auto turns need every reading over auto_turn_after_s within this
        # of their mean; noise flagged as speech scatters far wider.
        self.declare_parameter('auto_max_spread_deg', 35.0)
        # Ignore directions this long after a turn: motor noise, and the
        # array itself rotating, corrupt them.
        self.declare_parameter('post_turn_quiet_s', 1.5)
        # XVF3800 auto-beam speech energy needed to count as a talker.
        # Talking near the robot measured 0.1-2e6, ambient noise ~0; 0 = off.
        self.declare_parameter('min_speech_energy', 200000.0)

        param = self.get_parameter
        self.url = str(param('tracking_url').value)
        self.sign = 1 if int(param('doa_sign').value) >= 0 else -1
        self.scale = float(param('doa_scale').value)
        self.frame_id = str(param('frame_id').value)
        self.kp = float(param('kp').value)
        self.max_rate = float(param('max_angular_speed').value)
        self.min_rate = float(param('min_angular_speed').value)
        self.tolerance = math.radians(float(param('yaw_tolerance_deg').value))
        self.turn_timeout = float(param('turn_timeout_s').value)
        self.heading_timeout = float(param('heading_timeout_s').value)
        self.settle = float(param('settle_s').value)
        self.heading_source = str(param('heading_source').value)
        if self.heading_source not in ('odom', 'compass'):
            raise ValueError("heading_source must be 'odom' or 'compass'")
        self.min_turn = math.radians(float(param('min_turn_deg').value))
        self.auto_after = float(param('auto_turn_after_s').value)
        self.auto_cooldown = float(param('auto_turn_cooldown_s').value)
        self.auto_spread = math.radians(
            float(param('auto_max_spread_deg').value))
        self.post_turn_quiet = float(param('post_turn_quiet_s').value)
        self.min_energy = float(param('min_speech_energy').value)

        self.lock = threading.Lock()
        self.tracking = None
        self.tracking_error = None
        self.recent = collections.deque()
        self.last_auto_turn = 0.0
        self.turn_ended = 0.0
        self.heading = None
        self.heading_time = None
        self.target_yaw = None
        self.turn_started = None
        self.settled_since = None
        self.turn_reason = ''

        self.direction_pub = self.create_publisher(
            PoseStamped, '/sound/direction', 10)
        self.speech_pub = self.create_publisher(Bool, '/sound/speech', 10)
        self.cmd_pub = self.create_publisher(
            Twist, str(param('cmd_vel_topic').value), 10)
        if self.heading_source == 'compass':
            heading_topic = str(param('compass_topic').value)
            self.create_subscription(Imu, heading_topic, self.on_imu, 50)
        else:
            heading_topic = str(param('odom_topic').value)
            self.create_subscription(
                Odometry, heading_topic, self.on_odom, 20)
        self.create_subscription(
            Float32, '/sound/turn_by', self.on_turn_by, 10)
        self.create_service(
            Trigger, '/sound/turn_to_speaker', self.on_turn_to_speaker)

        self.poll_period = 1.0 / max(1.0, float(param('poll_hz').value))
        threading.Thread(target=self._poll_loop, daemon=True).start()
        self.create_timer(self.poll_period, self.publish_tracking)
        self.create_timer(0.02, self.control)
        self.create_timer(5.0, self.report)
        self.get_logger().info(
            f'Polling {self.url}; doa_sign {self.sign:+d}; heading from '
            f'{self.heading_source} ({heading_topic}); '
            f'auto turn {"off" if self.auto_after <= 0 else f"after {self.auto_after:.1f} s"}')

    # --- inputs -----------------------------------------------------------

    def _poll_loop(self):
        while rclpy.ok():
            started = time.monotonic()
            try:
                with urllib.request.urlopen(self.url, timeout=0.5) as reply:
                    tracking = json.load(reply)
                error = None
            except (urllib.error.URLError, OSError, ValueError) as exc:
                tracking, error = None, str(exc)
            with self.lock:
                self.tracking = tracking
                self.tracking_error = error
            time.sleep(max(0.0, self.poll_period - (time.monotonic() - started)))

    def on_odom(self, message):
        self._set_heading(message.pose.pose.orientation)

    def on_imu(self, message):
        self._set_heading(message.orientation)

    def _set_heading(self, orientation):
        self.heading = yaw_from_quaternion(orientation)
        self.heading_time = time.monotonic()

    def heading_fresh(self):
        return (self.heading_time is not None
                and time.monotonic() - self.heading_time
                <= self.heading_timeout)

    # --- outputs ----------------------------------------------------------

    def publish_tracking(self):
        with self.lock:
            tracking = self.tracking
        speech = bool(tracking and tracking.get('speech_detected'))
        self.speech_pub.publish(Bool(data=speech))
        yaw = speaker_yaw(tracking, self.sign, self.min_energy, self.scale)
        now = time.monotonic()
        if yaw is None:
            # Energy flickers to zero between syllables; let the time
            # window age old samples out instead of discarding them here.
            return

        message = PoseStamped()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = self.frame_id
        message.pose.orientation.z = math.sin(yaw / 2.0)
        message.pose.orientation.w = math.cos(yaw / 2.0)
        self.direction_pub.publish(message)

        if self.auto_after > 0.0:
            self.consider_auto_turn(yaw, now)

    def consider_auto_turn(self, yaw, now):
        """Turn once a steady direction has been heard for auto_after."""
        if (self.target_yaw is not None
                or now - self.turn_ended < self.post_turn_quiet):
            self.recent.clear()
            return
        self.recent.append((now, yaw))
        while self.recent and now - self.recent[0][0] > self.auto_after:
            self.recent.popleft()
        if (len(self.recent) < 3
                or now - self.recent[0][0] < 0.5 * self.auto_after
                or now - self.last_auto_turn < self.auto_cooldown):
            return
        target = stable_direction([y for _, y in self.recent],
                                  self.auto_spread)
        if target is None:
            return
        self.recent.clear()
        if self.start_turn(target, 'auto: steady speaker'):
            self.last_auto_turn = now

    # --- commands ---------------------------------------------------------

    def on_turn_to_speaker(self, _request, response):
        with self.lock:
            tracking, error = self.tracking, self.tracking_error
        yaw = speaker_yaw(tracking, self.sign, self.min_energy, self.scale)
        if yaw is None:
            response.success = False
            response.message = ('no valid speaker direction'
                                + (f' ({error})' if error else
                                   ': is someone speaking?'))
            return response
        started = self.start_turn(yaw, 'service: speaker')
        response.success = started
        response.message = (f'turning {math.degrees(yaw):+.0f} deg'
                            if started else self.turn_reason)
        return response

    def on_turn_by(self, message):
        if not math.isfinite(message.data):
            return
        self.start_turn(wrap(float(message.data)), 'topic: turn_by')

    def start_turn(self, relative_yaw, source):
        """Begin turning by ``relative_yaw``; False if it cannot start."""
        if not self.heading_fresh():
            self.turn_reason = (f'no fresh {self.heading_source} heading; '
                                'is it running?')
            self.get_logger().warn(f'{source}: {self.turn_reason}')
            return False
        if abs(relative_yaw) < self.min_turn:
            self.turn_reason = (f'already facing it '
                                f'({math.degrees(relative_yaw):+.0f} deg)')
            self.get_logger().info(f'{source}: {self.turn_reason}')
            return False
        self.target_yaw = wrap(self.heading + relative_yaw)
        self.turn_started = time.monotonic()
        self.settled_since = None
        self.turn_reason = ''
        self.get_logger().info(
            f'{source}: turning {math.degrees(relative_yaw):+.0f} deg')
        return True

    def stop_turn(self, why):
        self.target_yaw = None
        self.turn_ended = time.monotonic()
        self.recent.clear()
        self.cmd_pub.publish(Twist())
        self.get_logger().info(f'turn finished: {why}')

    def control(self):
        if self.target_yaw is None:
            return
        if not self.heading_fresh():
            self.stop_turn(f'{self.heading_source} heading lost')
            return
        now = time.monotonic()
        error = wrap(self.target_yaw - self.heading)
        if now - self.turn_started > self.turn_timeout:
            self.stop_turn(f'timeout (error {math.degrees(error):+.1f} deg)')
            return
        rate = turn_rate(error, self.kp, self.max_rate, self.min_rate,
                         self.tolerance)
        if rate == 0.0:
            if self.settled_since is None:
                self.settled_since = now
            if now - self.settled_since >= self.settle:
                self.stop_turn(
                    f'reached (error {math.degrees(error):+.1f} deg)')
                return
            self.cmd_pub.publish(Twist())
            return
        self.settled_since = None
        command = Twist()
        command.angular.z = rate
        self.cmd_pub.publish(command)

    def report(self):
        with self.lock:
            tracking, error = self.tracking, self.tracking_error
        if error:
            self.get_logger().warn(f'tracking API unreachable: {error}')
        elif tracking is not None:
            yaw = speaker_yaw(tracking, self.sign, self.min_energy, self.scale)
            where = 'none' if yaw is None else f'{math.degrees(yaw):+.0f} deg'
            self.get_logger().info(
                f'speech {bool(tracking.get("speech_detected"))}, '
                f'direction {where}, {self.heading_source} heading '
                f'{"ok" if self.heading_fresh() else "missing"}')

    def destroy_node(self):
        if self.target_yaw is not None:
            self.cmd_pub.publish(Twist())
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = SpeakerTurn()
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
