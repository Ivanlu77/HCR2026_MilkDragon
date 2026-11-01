"""Publish SO-101 observations and execute fresh Windows policy actions."""

import math
import time
from pathlib import Path

import cv2

import depthai as dai

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import CompressedImage, JointState

from std_msgs.msg import Bool


JOINT_NAMES = (
    'shoulder_pan.pos', 'shoulder_lift.pos', 'elbow_flex.pos',
    'wrist_flex.pos', 'wrist_roll.pos', 'gripper.pos',
)


def action_positions(message):
    """Return targets in follower order, rejecting malformed commands."""
    if message.header.frame_id != 'policy_action':
        raise ValueError('expected policy_action frame_id')
    if len(message.name) != 6 or len(set(message.name)) != 6:
        raise ValueError('expected six distinct joint names')
    if set(message.name) != set(JOINT_NAMES) or len(message.position) != 6:
        raise ValueError('missing or extra joint positions')
    values = dict(zip(message.name, message.position))
    result = [float(values[name]) for name in JOINT_NAMES]
    if not all(math.isfinite(value) for value in result):
        raise ValueError('non-finite joint target')
    return result


def safe_targets(target, current, lower, upper, max_step):
    """Reject unsafe targets and cap each command relative to measured pose."""
    if any(not low <= value <= high
           for value, low, high in zip(target, lower, upper)):
        raise ValueError('policy target outside configured joint limits')
    if any(not low <= value <= high
           for value, low, high in zip(current, lower, upper)):
        raise ValueError('measured pose outside configured joint limits')
    return [pose + max(-max_step, min(max_step, goal - pose))
            for goal, pose in zip(target, current)]


class SO101Bridge(Node):
    """Own the follower and both cameras in one ROS executor."""

    def __init__(self):
        """Connect the arm and cameras and create ROS interfaces."""
        super().__init__('so101_bridge')
        self.declare_parameter('port', '/dev/serial/by-id/'
                               'usb-1a86_USB_Single_Serial_58CD176748-if00')
        self.declare_parameter('robot_id', 'my_follower')
        self.declare_parameter(
            'wrist_camera', '/dev/v4l/by-id/'
            'usb-EMEET_HD_Webcam_eMeet_C950_SN0001-video-index0')
        self.declare_parameter('hz', 10.0)
        self.declare_parameter('jpeg_quality', 90)
        self.declare_parameter('action_timeout_s', 0.25)
        self.declare_parameter('max_step', 2.0)
        self.declare_parameter('joint_min', [-180.0] * 5 + [0.0])
        self.declare_parameter('joint_max', [180.0] * 5 + [100.0])
        self.declare_parameter('enable_hardware', False)

        def param(name):
            return self.get_parameter(name).value
        self.hz = float(param('hz'))
        self.quality = int(param('jpeg_quality'))
        self.timeout = float(param('action_timeout_s'))
        self.max_step = float(param('max_step'))
        self.lower = [float(x) for x in param('joint_min')]
        self.upper = [float(x) for x in param('joint_max')]
        self.enabled = bool(param('enable_hardware'))
        if not (math.isfinite(self.hz) and 0 < self.hz <= 30):
            raise ValueError('hz must be in (0, 30]')
        if not (1 <= self.quality <= 100):
            raise ValueError('jpeg_quality must be in [1, 100]')
        if not (math.isfinite(self.timeout) and self.timeout > 0 and
                math.isfinite(self.max_step) and self.max_step > 0):
            raise ValueError('timeout and max_step must be positive')
        if (len(self.lower) != 6 or len(self.upper) != 6 or
                any(not math.isfinite(low) or not math.isfinite(high) or
                    low >= high for low, high in zip(self.lower, self.upper))):
            raise ValueError('joint limits must be six finite min/max pairs')

        self.robot = None
        self.pipeline = None
        self.latest_action = None
        self.action_received = None
        self.action_used = True
        self.holding = False
        self.estopped = False
        try:
            from lerobot.cameras.opencv import OpenCVCameraConfig
            from lerobot.robots.so_follower import (
                SO101Follower, SO101FollowerConfig,
            )

            wrist = str(param('wrist_camera'))
            wrist = int(wrist) if wrist.isdecimal() else Path(wrist)
            config = SO101FollowerConfig(
                port=str(param('port')),
                id=str(param('robot_id')),
                cameras={'wrist': OpenCVCameraConfig(
                    index_or_path=wrist, width=640, height=480, fps=30)},
                max_relative_target=self.max_step,
            )
            self.robot = SO101Follower(config)
            if not self.robot.calibration_fpath.is_file():
                raise RuntimeError('Missing follower calibration file')
            if self.enabled:
                self.robot.connect(calibrate=False)
                if not self.robot.is_calibrated:
                    raise RuntimeError('Follower calibration mismatch')
            else:
                # Read-only startup avoids the follower's configure() call,
                # which enables torque even when no action is sent.
                self.robot.bus.connect()
                self.robot.bus.disable_torque()
                for camera in self.robot.cameras.values():
                    camera.connect()

            self.pipeline = dai.Pipeline()
            head = self.pipeline.create(dai.node.Camera).build(
                dai.CameraBoardSocket.CAM_A)
            output = head.requestOutput((640, 480),
                                        type=dai.ImgFrame.Type.BGR888i, fps=30)
            self.head_queue = output.createOutputQueue(
                maxSize=1, blocking=False)
            self.pipeline.start()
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
        self.create_subscription(JointState, '/so101/policy_action',
                                 self.on_action, 1)
        self.create_subscription(Bool, '/so101/estop', self.on_estop, 1)
        self.create_timer(1.0 / self.hz, self.tick)
        self.get_logger().info('SO-101 bridge ready; motor commands %s' %
                               ('enabled' if self.enabled else 'disabled'))

    def on_action(self, message):
        """Accept a complete, in-range policy action."""
        try:
            action = action_positions(message)
            if any(not low <= goal <= high for goal, low, high in
                   zip(action, self.lower, self.upper)):
                raise ValueError('joint target outside configured limits')
        except ValueError as exc:
            self.get_logger().warn(f'Rejected policy action: {exc}')
            return
        if self.estopped:
            return
        self.latest_action = action
        self.action_received = time.monotonic()
        self.action_used = False

    def on_estop(self, message):
        """Latch emergency hold until process restart."""
        if message.data:
            self.estopped = True
            self.latest_action = None
            self.holding = False
            self.get_logger().error('E-stop latched; restart bridge to reset')

    def tick(self):
        """Publish one observation set and consume one fresh action."""
        try:
            frame = self.head_queue.tryGet()
            if frame is None:
                self._hold_without_observation()
                return
            observation = self.robot.get_observation()
            current = [float(observation[name]) for name in JOINT_NAMES]
            if not all(math.isfinite(value) for value in current):
                raise ValueError('invalid follower joint observation')
            wrist = np.asarray(observation['wrist'])
            head_bgr = frame.getCvFrame()
            if (head_bgr.shape != (480, 640, 3) or
                    wrist.shape != (480, 640, 3)):
                raise ValueError('camera shape differs from 640x480 RGB')
            stamp = self.get_clock().now().to_msg()
            self.head_pub.publish(self._image(head_bgr, stamp))
            self.wrist_pub.publish(self._image(
                cv2.cvtColor(wrist, cv2.COLOR_RGB2BGR), stamp))
            state = JointState()
            state.header.stamp = stamp
            state.name = list(JOINT_NAMES)
            state.position = current
            self.state_pub.publish(state)
            self._execute(current)
        except Exception as exc:
            self.get_logger().error(f'Bridge read or write failed: {exc}')
            self.latest_action = None
            self.holding = False
            raise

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

    def _hold_without_observation(self):
        if (self.enabled and self.latest_action is not None and
                self.action_received is not None and
                time.monotonic() - self.action_received > self.timeout):
            self.latest_action = None
            self.get_logger().warn('Observation missing; action expired')

    def _execute(self, current):
        fresh = (self.latest_action is not None and
                 self.action_received is not None and
                 time.monotonic() - self.action_received <= self.timeout and
                 not self.estopped)
        if not fresh:
            if (self.enabled and not self.holding and
                    self.action_received is not None):
                self.robot.send_action(dict(zip(JOINT_NAMES, current)))
                self.holding = True
                self.get_logger().warn('Action expired; holding pose')
            self.latest_action = None
            return
        if self.action_used:
            return
        targets = safe_targets(self.latest_action, current, self.lower,
                               self.upper, self.max_step)
        if self.enabled:
            self.robot.send_action(dict(zip(JOINT_NAMES, targets)))
        self.action_used = True
        self.holding = False

    def close(self):
        """Release cameras and motor bus."""
        if self.robot is not None:
            try:
                for camera in self.robot.cameras.values():
                    if camera.is_connected:
                        camera.disconnect()
                if self.robot.bus.is_connected:
                    self.robot.bus.disconnect()
            except Exception as exc:
                self.get_logger().error(f'Follower disconnect failed: {exc}')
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
