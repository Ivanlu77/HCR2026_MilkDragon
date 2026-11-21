"""
Bridge SO-101 observations and timed Pi0.5 trajectories over ROS 2.

Two trajectory contracts are accepted from the Windows inference server:

* ``policy_action`` (legacy): ``header.stamp`` is zero and playback starts
  when the message is received.
* ``policy_action_rtc:<delay>:<source_ns>`` (real-time chunking): ``header.stamp``
  is the Jetson time of the observation the chunk was predicted from, so point
  ``i`` is due at ``stamp + time_from_start[i]`` on this machine's clock.
  ``source_ns`` names the stamp of the chunk whose unexecuted actions were used
  as the trained-RTC prefix, and ``delay`` is how many leading points are that
  prefix. ``source_ns=0`` means an unconditioned (fresh) chunk.

Each observation is accompanied by a ``TimeReference`` cursor whose
``header.stamp`` equals the observation stamp and whose ``time_ref`` is the
stamp of the RTC chunk being played at that moment (zero when idle), so the
server knows which actions the arm executes while it computes the next chunk.
"""

import math
from pathlib import Path
import threading
import time

import cv2

import depthai as dai

from mlkdrg_control import oak_devices
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import CompressedImage, JointState, TimeReference

from std_msgs.msg import Bool

from trajectory_msgs.msg import JointTrajectory


JOINT_NAMES = (
    'shoulder_pan.pos', 'shoulder_lift.pos', 'elbow_flex.pos',
    'wrist_flex.pos', 'wrist_roll.pos', 'gripper.pos',
)
LEGACY_FRAME_ID = 'policy_action'
RTC_FRAME_PREFIX = 'policy_action_rtc'
MAX_TRAJECTORY_POINTS = 50


def parse_rtc_frame(frame_id):
    """Return ``(delay, source_ns)`` for an RTC frame, or None for legacy."""
    if frame_id == LEGACY_FRAME_ID:
        return None
    parts = frame_id.split(':')
    if len(parts) != 3 or parts[0] != RTC_FRAME_PREFIX:
        raise ValueError('expected policy_action or policy_action_rtc frame_id')
    try:
        delay, source = int(parts[1]), int(parts[2])
    except ValueError:
        raise ValueError('malformed RTC frame_id') from None
    if delay < 0 or source < 0 or (delay == 0) != (source == 0):
        raise ValueError('RTC delay and prefix source must both be set or zero')
    return delay, source


def stamp_to_ns(stamp):
    """Convert a builtin_interfaces/Time to integer nanoseconds."""
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def resolve_joint_limits(robot, lower, upper):
    """Use the follower's saved calibration unless both limits are supplied."""
    if (lower or upper) and (lower, upper) != ([0.0], [0.0]):
        return lower, upper

    from lerobot.motors import MotorNormMode

    if not robot.calibration:
        raise ValueError('follower calibration has no joint limits')
    lower, upper = [], []
    for joint in JOINT_NAMES:
        name = joint.removesuffix('.pos')
        motor = robot.bus.motors[name]
        calibration = robot.calibration[name]
        if calibration.range_min >= calibration.range_max:
            raise ValueError(f'invalid calibration range for {name}')
        if motor.norm_mode is MotorNormMode.DEGREES:
            half_range = (calibration.range_max - calibration.range_min) * 180 / (
                robot.bus.resolution(motor.model) - 1)
            low, high = -half_range, half_range
        elif motor.norm_mode is MotorNormMode.RANGE_0_100:
            low, high = 0.0, 100.0
        else:
            raise ValueError(f'unsupported normalization for {name}')
        lower.append(low)
        upper.append(high)
    return lower, upper


def select_camera_sources(oak_available, wrist_preferred,
                          head_fallback='/dev/video0',
                          wrist_fallback='/dev/video2'):
    """Prefer OAK-D and the stable wrist link, then V4L fallbacks."""
    head = None if oak_available else Path(head_fallback)
    wrist = Path(wrist_preferred)
    if not wrist.exists():
        wrist = Path(wrist_fallback)
    if head is not None and not head.exists():
        raise FileNotFoundError(f'Head fallback camera is missing: {head}')
    if not wrist.exists():
        raise FileNotFoundError(f'Wrist camera and fallback are missing: {wrist}')
    if head is not None and head.resolve() == wrist.resolve():
        raise ValueError('Head and wrist resolve to the same camera')
    return head, wrist


def parse_trajectory(message, count, control_hz, lower, upper):
    """
    Validate the trajectory; return relative seconds and poses.

    ``count`` is the exact point count of legacy trajectories. RTC chunks may
    carry 2 to ``MAX_TRAJECTORY_POINTS`` points, more than their prefix.
    """
    rtc = parse_rtc_frame(message.header.frame_id)
    stamped = bool(message.header.stamp.sec or message.header.stamp.nanosec)
    if rtc is None:
        if stamped:
            raise ValueError('trajectory stamp must be zero')
        if len(message.points) != count:
            raise ValueError('unexpected trajectory point count')
    else:
        if not stamped or message.header.stamp.sec < 0:
            raise ValueError('RTC trajectory must carry its observation stamp')
        if not 2 <= len(message.points) <= MAX_TRAJECTORY_POINTS:
            raise ValueError('unexpected trajectory point count')
        if rtc[0] >= len(message.points):
            raise ValueError('RTC prefix covers the whole trajectory')
    if list(message.joint_names) != list(JOINT_NAMES):
        raise ValueError('unexpected joint order')

    result = []
    previous = -1.0
    for index, point in enumerate(message.points):
        if len(point.positions) != 6:
            raise ValueError('expected six positions per point')
        if point.velocities or point.accelerations or point.effort:
            raise ValueError('only position targets are supported')
        positions = [float(value) for value in point.positions]
        if not all(math.isfinite(value) for value in positions):
            raise ValueError('non-finite joint target')
        if any(not low <= value <= high for value, low, high in
               zip(positions, lower, upper)):
            raise ValueError('joint target outside configured limits')
        offset = (point.time_from_start.sec +
                  point.time_from_start.nanosec / 1_000_000_000)
        if (point.time_from_start.sec < 0 or
                not 0 <= point.time_from_start.nanosec < 1_000_000_000 or
                offset <= previous or
                abs(offset - index / control_hz) > 0.002):
            raise ValueError('invalid trajectory timing')
        result.append((offset, positions))
        previous = offset
    return result


def safe_targets(target, current, lower, upper, max_step,
                 last_command, max_speed, elapsed):
    """Cap a point by joint limits, measured pose, step and speed."""
    if any(not low <= value <= high for value, low, high in
           zip(current, lower, upper)):
        raise ValueError('measured pose outside configured limits')
    if any(not low <= value <= high for value, low, high in
           zip(target, lower, upper)):
        raise ValueError('policy target outside configured limits')
    step = min(max_step, max_speed * elapsed)
    reference = current if last_command is None else last_command
    result = []
    for goal, pose, previous, low, high in zip(
            target, current, reference, lower, upper):
        candidate = pose + max(-max_step, min(max_step, goal - pose))
        command = previous + max(-step, min(step, candidate - previous))
        if abs(command - pose) > max_step + 1e-9:
            raise ValueError('pose and speed limits cannot both be met')
        result.append(max(low, min(high, command)))
    return result


class SO101Bridge(Node):
    """Publish camera observations and optionally play arm chunks at 30 Hz."""

    def __init__(self):
        """Connect devices, start ROS I/O and the independent control loop."""
        super().__init__('so101_bridge')
        self.declare_parameter(
            'port', '/dev/serial/by-id/'
            'usb-1a86_USB_Single_Serial_58CD176748-if00')
        self.declare_parameter('robot_id', 'my_follower')
        self.declare_parameter('prefer_oak', True)
        # The head camera is the navigation OAK-D (oak_devices): never the
        # gaze one, which would be "the first free one" while navigation
        # holds its own.
        self.declare_parameter('oak_device', oak_devices.NAV_OAK)
        self.declare_parameter(
            'wrist_camera', '/dev/v4l/by-path/'
            'pci-0000:04:00.3-usb-0:2.2:1.0-video-index0')
        self.declare_parameter('head_camera_fallback', '/dev/video0')
        self.declare_parameter('wrist_camera_fallback', '/dev/video2')
        self.declare_parameter('use_arm', True)
        self.declare_parameter('mock_joint_positions', [0.0] * 6)
        self.declare_parameter('observation_hz', 30.0)
        self.declare_parameter('control_hz', 30.0)
        self.declare_parameter('trajectory_points', 15)
        self.declare_parameter('trajectory_timeout_s', 0.6)
        self.declare_parameter('rtc_max_latency_s', 0.6)
        self.declare_parameter('max_observation_age_s', 0.15)
        self.declare_parameter('jpeg_quality', 90)
        self.declare_parameter('max_step', 2.0)
        self.declare_parameter('max_speed', 60.0)
        self.declare_parameter('max_gripper_torque', 500)
        self.declare_parameter('joint_min', [0.0])
        self.declare_parameter('joint_max', [0.0])
        self.declare_parameter('enable_hardware', False)

        def param(name):
            return self.get_parameter(name).value

        self.observation_hz = float(param('observation_hz'))
        self.control_hz = float(param('control_hz'))
        self.count = int(param('trajectory_points'))
        self.timeout = float(param('trajectory_timeout_s'))
        self.rtc_max_latency = float(param('rtc_max_latency_s'))
        self.max_observation_age = float(param('max_observation_age_s'))
        self.quality = int(param('jpeg_quality'))
        self.max_step = float(param('max_step'))
        self.max_speed = float(param('max_speed'))
        self.max_gripper_torque = int(param('max_gripper_torque'))
        self.lower = [float(x) for x in param('joint_min')]
        self.upper = [float(x) for x in param('joint_max')]
        self.enabled = bool(param('enable_hardware'))
        self.use_arm = bool(param('use_arm'))
        self.mock_joint_positions = [
            float(value) for value in param('mock_joint_positions')]
        if self.enabled and not self.use_arm:
            raise ValueError('enable_hardware requires use_arm=true')
        if (len(self.mock_joint_positions) != 6 or
                not all(math.isfinite(value)
                        for value in self.mock_joint_positions)):
            raise ValueError('mock_joint_positions must contain six finite values')
        if (not math.isfinite(self.observation_hz) or
                not 0 < self.observation_hz <= 30):
            raise ValueError('observation_hz must be in (0, 30]')
        if not math.isfinite(self.control_hz) or self.control_hz <= 0:
            raise ValueError('control_hz must be positive')
        if not 2 <= self.count <= 50:
            raise ValueError('trajectory_points must be in [2, 50]')
        if (not math.isfinite(self.timeout) or
                self.timeout <= (self.count - 1) / self.control_hz):
            raise ValueError('trajectory timeout must cover all points')
        if (not math.isfinite(self.rtc_max_latency) or
                self.rtc_max_latency <= 0):
            raise ValueError('rtc_max_latency_s must be positive')
        if (not math.isfinite(self.max_observation_age) or
                self.max_observation_age <= 0):
            raise ValueError('max_observation_age_s must be positive')
        if not 1 <= self.quality <= 100:
            raise ValueError('jpeg_quality must be in [1, 100]')
        if (not math.isfinite(self.max_step) or self.max_step <= 0 or
                not math.isfinite(self.max_speed) or self.max_speed <= 0):
            raise ValueError('max_step and max_speed must be positive')
        if (self.lower or self.upper) and (
                self.lower, self.upper) != ([0.0], [0.0]):
            if (len(self.lower) != 6 or len(self.upper) != 6 or
                    any(not math.isfinite(low) or not math.isfinite(high) or
                        low >= high for low, high in
                        zip(self.lower, self.upper))):
                raise ValueError('joint limits must be six finite min/max pairs')

        self.state_lock = threading.Lock()
        self.hardware_lock = threading.Lock()
        self.control_stop = threading.Event()
        self.control_thread = None
        self.worker_error = None
        self.current = None
        self.current_at = None
        self.chunk = None
        self.chunk_stamp = 0
        self.received_at = None
        self.anchor_at = None
        self.next_index = 0
        self.last_command = None
        self.last_command_at = None
        self.holding = False
        self.estopped = False
        self.robot = None
        self.pipeline = None
        self.head_camera = None
        self.wrist_camera = None
        try:
            from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig

            head_path, wrist_path = select_camera_sources(
                bool(param('prefer_oak')) and oak_devices.available(dai, str(param('oak_device'))),
                str(param('wrist_camera')),
                str(param('head_camera_fallback')),
                str(param('wrist_camera_fallback')),
            )
            self.get_logger().info(
                f'Head camera: {"OAK-D CAM_A" if head_path is None else head_path}; '
                f'wrist camera: {wrist_path}')
            wrist_config = OpenCVCameraConfig(
                index_or_path=wrist_path, width=640, height=480, fps=30)
            if self.use_arm:
                from lerobot.robots.so_follower import (
                    SO101Follower, SO101FollowerConfig,
                )

                # Both the original follower and the ACT-patched follower
                # expose a torque limit, under different config names.
                from dataclasses import fields
                config_fields = {field.name for field in fields(SO101FollowerConfig)}
                torque_field = (
                    'gripper_max_torque_limit'
                    if 'gripper_max_torque_limit' in config_fields
                    else 'max_gripper_torque'
                )
                config = SO101FollowerConfig(
                    port=str(param('port')),
                    id=str(param('robot_id')),
                    cameras={'wrist': wrist_config},
                    max_relative_target=self.max_step,
                    **{torque_field: self.max_gripper_torque},
                )
                self.robot = SO101Follower(config)
                if not self.robot.calibration_fpath.is_file():
                    raise RuntimeError('Missing follower calibration file')
                self.lower, self.upper = resolve_joint_limits(
                    self.robot, self.lower, self.upper)
                self.get_logger().info(
                    f'Joint limits: min={self.lower}, max={self.upper}')
                if self.enabled:
                    self.robot.connect(calibrate=False)
                    if not self.robot.is_calibrated:
                        raise RuntimeError('Follower calibration mismatch')
                else:
                    self.robot.bus.connect()
                    self.robot.bus.disable_torque()
                    for camera in self.robot.cameras.values():
                        camera.connect()
            else:
                self.wrist_camera = OpenCVCamera(wrist_config)
                self.wrist_camera.connect()

            if head_path is None:
                self.pipeline = oak_devices.pipeline(dai, str(param('oak_device')))
                head = self.pipeline.create(dai.node.Camera).build(
                    dai.CameraBoardSocket.CAM_A)
                output = head.requestOutput(
                    (640, 480), type=dai.ImgFrame.Type.BGR888i, fps=30)
                self.head_queue = output.createOutputQueue(
                    maxSize=1, blocking=False)
                self.pipeline.start()
            else:
                self.head_camera = OpenCVCamera(OpenCVCameraConfig(
                    index_or_path=head_path, width=640, height=480, fps=30))
                self.head_camera.connect()
        except Exception:
            self.close()
            raise

        self.head_pub = self.create_publisher(
            CompressedImage, '/so101/head/image/compressed',
            qos_profile_sensor_data)
        self.wrist_pub = self.create_publisher(
            CompressedImage, '/so101/wrist/image/compressed',
            qos_profile_sensor_data)
        self.state_pub = self.create_publisher(
            JointState, '/so101/joint_states', qos_profile_sensor_data)
        self.cursor_pub = self.create_publisher(
            TimeReference, '/so101/policy_cursor', qos_profile_sensor_data)
        self.create_subscription(
            JointTrajectory, '/so101/policy_trajectory',
            self.on_trajectory, 1)
        self.create_subscription(Bool, '/so101/estop', self.on_estop, 1)
        self.create_timer(1.0 / self.observation_hz, self.publish_observation)
        if self.use_arm:
            self.control_thread = threading.Thread(
                target=self.control_loop, daemon=True)
            self.control_thread.start()
        self.get_logger().info(
            'SO-101 bridge ready; %s' %
            ('motor commands enabled' if self.enabled else
             'arm observations only' if self.use_arm else
             'no arm: publishing simulated joint state and logging chunks'))

    def on_trajectory(self, message):
        """Log chunks without an arm, or validate and queue them for playback."""
        if not self.use_arm:
            self.get_logger().info(
                f'NO ARM: received {len(message.points)} points; '
                f'joints={list(message.joint_names)} '
                f'points={[list(point.positions) for point in message.points]}')
            return
        try:
            chunk = parse_trajectory(
                message, self.count, self.control_hz,
                self.lower, self.upper)
            rtc = parse_rtc_frame(message.header.frame_id)
        except ValueError as exc:
            self.get_logger().warn(f'Rejected policy trajectory: {exc}')
            return
        now = time.monotonic()
        stamp = 0
        age = 0.0
        if rtc is not None:
            stamp = stamp_to_ns(message.header.stamp)
            age = (self.get_clock().now().nanoseconds - stamp) / 1e9
            if not -0.01 <= age <= self.rtc_max_latency:
                self.get_logger().warn(
                    f'Rejected RTC trajectory: observation age {age:.3f}s '
                    f'outside [0, {self.rtc_max_latency}]')
                return
            age = max(0.0, age)
        # Index of the point already due on arrival; earlier ones are skipped.
        late = sum(1 for offset, _ in chunk if offset <= age) - 1
        reason = None
        with self.state_lock:
            if self.estopped:
                return
            if rtc is not None:
                delay, source = rtc
                if source and (self.chunk is None or self.chunk_stamp != source):
                    reason = ('its RTC prefix is not the trajectory being '
                              'played')
                elif source and late > delay:
                    reason = (f'it arrived {late} steps after its observation '
                              f'but only {delay} were conditioned')
                elif late >= len(chunk) - 1:
                    reason = 'it has no future points left'
            if reason is None:
                self.chunk = chunk
                self.chunk_stamp = stamp
                self.received_at = now
                self.anchor_at = now - age
                self.next_index = 0
                self.holding = False
        if reason is not None:
            self.get_logger().warn(f'Rejected RTC trajectory: {reason}')
            return
        if not self.enabled:
            self.get_logger().info(
                f'DRY RUN: received {len(chunk)} points '
                f'({"legacy" if rtc is None else f"rtc delay={rtc[0]}"}, '
                f'starting at {late}); '
                f'first={chunk[max(late, 0)][1]} last={chunk[-1][1]}')

    def on_estop(self, message):
        """Latch emergency hold until process restart."""
        if message.data:
            with self.state_lock:
                self.estopped = True
                self.chunk = None
                self.received_at = self.anchor_at = time.monotonic()
                self.holding = False
            self.get_logger().error(
                'E-stop latched; restart bridge to reset')

    def publish_observation(self):
        """Publish two JPEGs and six calibrated positions with one stamp."""
        if self.worker_error is not None:
            error = self.worker_error
            raise RuntimeError('Arm control loop failed') from error
        try:
            if self.head_camera is None:
                frame = self.head_queue.tryGet()
                if frame is None:
                    return
                head_bgr = frame.getCvFrame()
            else:
                head_bgr = cv2.cvtColor(
                    self.head_camera.read_latest(), cv2.COLOR_RGB2BGR)
            if self.use_arm:
                with self.hardware_lock:
                    observation = self.robot.get_observation()
                current = [float(observation[name]) for name in JOINT_NAMES]
                if not all(math.isfinite(value) for value in current):
                    raise ValueError('invalid follower joint observation')
                with self.state_lock:
                    self.current = current
                    self.current_at = time.monotonic()
                wrist = np.asarray(observation['wrist'])
            else:
                wrist = np.asarray(self.wrist_camera.read_latest())
            if (head_bgr.shape != (480, 640, 3) or
                    wrist.shape != (480, 640, 3)):
                raise ValueError('camera shape differs from 640x480 RGB')
            stamp = self.get_clock().now().to_msg()
            self.head_pub.publish(self._image(head_bgr, stamp))
            self.wrist_pub.publish(self._image(
                cv2.cvtColor(wrist, cv2.COLOR_RGB2BGR), stamp))
            state = JointState()
            state.header.stamp = stamp
            if not self.use_arm:
                state.header.frame_id = 'simulated_no_arm'
            state.name = list(JOINT_NAMES)
            state.position = (current if self.use_arm else
                              self.mock_joint_positions)
            self.state_pub.publish(state)
            self.cursor_pub.publish(self._cursor(stamp))
        except TimeoutError as exc:
            # Discard incomplete observations. The control loop will hold
            # if fresh joint observations stop arriving.
            self.get_logger().warn(f'Skipping delayed camera frame: {exc}',
                                   throttle_duration_sec=3.0)
        except Exception as exc:
            self.get_logger().error(f'Bridge observation failed: {exc}')
            raise

    def _cursor(self, stamp):
        """Report which RTC chunk was playing when this observation was taken."""
        with self.state_lock:
            active = self.chunk_stamp if self.chunk is not None else 0
        cursor = TimeReference()
        cursor.header.stamp = stamp
        cursor.time_ref.sec, cursor.time_ref.nanosec = divmod(
            active, 1_000_000_000)
        cursor.source = 'so101_bridge'
        return cursor

    def _image(self, bgr, stamp):
        ok, encoded = cv2.imencode(
            '.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if not ok:
            raise RuntimeError('JPEG encoding failed')
        image = CompressedImage()
        image.header.stamp = stamp
        image.format = 'jpeg'
        image.data = encoded.tobytes()
        return image

    def control_loop(self):
        """Run timed arm playback independently from camera publishing."""
        period = 1.0 / self.control_hz
        next_tick = time.monotonic()
        while not self.control_stop.is_set():
            try:
                self.execute_due()
            except Exception as exc:
                self.worker_error = exc
                self.control_stop.set()
                self.get_logger().error(f'Arm control failed: {exc}')
                return
            next_tick += period
            delay = next_tick - time.monotonic()
            if delay < -period:
                next_tick = time.monotonic()
                delay = 0
            self.control_stop.wait(max(0.0, delay))

    def execute_due(self):
        """Send the latest due point once, or hold after exhaustion."""
        with self.hardware_lock:
            with self.state_lock:
                now = time.monotonic()
                if self.received_at is None:
                    return
                if self.estopped or self.chunk is None:
                    self._hold(now)
                    return
                age = now - self.anchor_at
                if (now - self.received_at > self.timeout or
                        age >= self.chunk[-1][0] + 1 / self.control_hz):
                    self.chunk = None
                    self._hold(now)
                    return
                if (self.current is None or self.current_at is None or
                        now - self.current_at > self.max_observation_age):
                    self.chunk = None
                    self._hold(now)
                    return
                due = self.next_index - 1
                for index in range(self.next_index, len(self.chunk)):
                    if self.chunk[index][0] > age:
                        break
                    due = index
                if due < self.next_index:
                    return
                target = self.chunk[due][1]
                elapsed = (1 / self.control_hz if
                           self.last_command_at is None else
                           min(now - self.last_command_at,
                               1 / self.control_hz))
                command = safe_targets(
                    target, self.current, self.lower, self.upper,
                    self.max_step, self.last_command,
                    self.max_speed, max(0.0, elapsed))
                if self.enabled:
                    self.robot.send_action(dict(zip(JOINT_NAMES, command)))
                self.last_command = command
                self.last_command_at = now
                self.next_index = due + 1
                self.holding = False

    def _hold(self, now):
        """Send one measured-pose hold command and discard old targets."""
        if self.holding:
            return
        if self.enabled:
            if (self.current is not None and self.current_at is not None and
                    now - self.current_at <= self.max_observation_age):
                pose = self.current
            else:
                measured = self.robot.bus.sync_read('Present_Position')
                pose = [float(measured[name.removesuffix('.pos')])
                        for name in JOINT_NAMES]
            self.robot.send_action(dict(zip(JOINT_NAMES, pose)))
            self.last_command = pose
            self.last_command_at = now
            self.get_logger().warn(
                'Trajectory ended or observations stale; holding pose')
        self.holding = True

    def close(self):
        """Stop playback and release cameras and motor bus."""
        self.control_stop.set()
        if self.control_thread is not None:
            self.control_thread.join(timeout=2)
        if self.robot is not None:
            try:
                for camera in self.robot.cameras.values():
                    if camera.is_connected:
                        camera.disconnect()
                if self.robot.bus.is_connected:
                    self.robot.bus.disconnect()
            except Exception as exc:
                self.get_logger().error(
                    f'Follower disconnect failed: {exc}')
        if self.wrist_camera is not None and self.wrist_camera.is_connected:
            self.wrist_camera.disconnect()
        if self.head_camera is not None and self.head_camera.is_connected:
            self.head_camera.disconnect()
        if self.pipeline is not None:
            try:
                self.pipeline.stop()
            except Exception:
                pass


def main(args=None):
    """Run the SO-101 bridge ROS node."""
    rclpy.init(args=args)
    node = None
    try:
        node = SO101Bridge()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
