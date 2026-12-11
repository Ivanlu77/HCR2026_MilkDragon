"""
Drive the three-wheel omni base and publish its wheel odometry.

One process must own the Feetech serial bus, so this node both writes
goal speeds and reads the encoders. The control loop reads the three
encoders with a single sync-read transaction, integrates the measured
body velocity into a planar pose, publishes ``nav_msgs/Odometry``, and
then writes the new goal speeds.

The published odometry is meant to be fused with the IMU by an
``robot_localization`` EKF, which owns the ``odom -> base_link``
transform. This node therefore does not broadcast TF by default.
"""

import math
import time

from geometry_msgs.msg import TransformStamped, Twist
from mlkdrg_control import omni_kinematics as kin
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from scservo_sdk import COMM_SUCCESS, GroupSyncRead, PortHandler, sms_sts
from std_msgs.msg import Int32MultiArray
from tf2_ros import TransformBroadcaster

# SMS/STS control table entries used here.
ADDR_MODE = 33
ADDR_TORQUE_ENABLE = 40
ADDR_GOAL_SPEED = 46
ADDR_PRESENT_POSITION = 56
ADDR_PRESENT_SPEED = 58

# Present_Position and Present_Speed are adjacent, so one sync read of
# four bytes returns both for every wheel.
PRESENT_BLOCK_LENGTH = 4

# Wheel mode reports an absolute 0..4095 angle; mask off any unused bits.
POSITION_MASK = 0x0FFF


class OmniDrive(Node):
    """Command the three wheels and estimate the base pose from encoders."""

    def __init__(self):
        """Read parameters, connect the bus if enabled, and start timers."""
        super().__init__('omni_drive')

        # LeKiwi / Bambot-style 3-wheel geometry
        self.declare_parameter('wheel_radius', 0.05)
        self.declare_parameter('base_radius', 0.125)
        # Wheel order: left, back, right.
        self.declare_parameter('wheel_angles_deg', [150.0, -90.0, 30.0])

        # Configure these from your actual hardware
        self.declare_parameter(
            'port',
            '/dev/serial/by-id/'
            'usb-1a86_USB_Single_Serial_58CD176774-if00',
        )
        self.declare_parameter('baudrate', 1000000)
        self.declare_parameter('wheel_ids', [0, 0, 0])
        self.declare_parameter('wheel_signs', [1, 1, 1])
        # Encoder counting direction per wheel; defaults to wheel_signs.
        self.declare_parameter('encoder_signs', [0, 0, 0])

        # Conservative initial speed limit
        self.declare_parameter('max_raw_speed', 100)
        self.declare_parameter('timeout', 0.5)
        self.declare_parameter('control_rate_hz', 50.0)

        # No hardware writes unless explicitly enabled
        self.declare_parameter('enable_hardware', False)

        # Odometry: 'encoder' measures the wheels, 'command' dead-reckons
        # the commanded velocity (useful for dry runs), 'none' disables it.
        self.declare_parameter('odom_source', 'encoder')
        self.declare_parameter('odom_topic', '/wheel/odom')
        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('publish_odom_tf', False)
        self.declare_parameter('odom_linear_stddev', 0.08)
        self.declare_parameter('odom_angular_stddev', 0.15)

        self.wheel_radius = float(
            self.get_parameter('wheel_radius').value
        )
        self.base_radius = float(
            self.get_parameter('base_radius').value
        )
        self.ids = list(self.get_parameter('wheel_ids').value)
        self.signs = list(
            self.get_parameter('wheel_signs').value
        )
        self.max_raw = int(
            self.get_parameter('max_raw_speed').value
        )
        self.timeout = float(
            self.get_parameter('timeout').value
        )
        self.control_rate_hz = float(
            self.get_parameter('control_rate_hz').value
        )
        self.enabled = bool(
            self.get_parameter('enable_hardware').value
        )

        if self.wheel_radius <= 0 or self.base_radius <= 0:
            raise ValueError('Wheel dimensions must be positive')
        # The STS3215 (12 V) turns at most 45 rpm, 3072 steps/s, unloaded.
        # Above that a servo silently falls short while the others do not,
        # so the wheels stop matching and the base drives off course.
        if self.max_raw <= 0 or self.max_raw > 3000:
            raise ValueError('Invalid max_raw_speed')
        if self.timeout <= 0:
            raise ValueError('Timeout must be positive')
        if (
            not math.isfinite(self.control_rate_hz)
            or self.control_rate_hz <= 0
        ):
            raise ValueError('control_rate_hz must be positive and finite')
        if len(self.signs) != 3 or any(
            s not in (-1, 1) for s in self.signs
        ):
            raise ValueError('wheel_signs must contain three +/-1 values')

        angles_deg = list(self.get_parameter('wheel_angles_deg').value)
        if len(angles_deg) != 3:
            raise ValueError('wheel_angles_deg must contain three values')
        self.angles = [math.radians(float(a)) for a in angles_deg]
        self.matrix = kin.wheel_matrix(self.angles, self.base_radius)
        self.inverse_matrix = np.linalg.inv(self.matrix)

        encoder_signs = list(self.get_parameter('encoder_signs').value)
        if len(encoder_signs) != 3 or any(
            s not in (-1, 0, 1) for s in encoder_signs
        ):
            raise ValueError('encoder_signs must contain three 0/+/-1 values')
        # Zero means "same direction as the drive sign for that wheel".
        self.encoder_signs = [
            drive if encoder == 0 else encoder
            for encoder, drive in zip(encoder_signs, self.signs)
        ]

        self.odom_source = str(self.get_parameter('odom_source').value)
        if self.odom_source not in ('encoder', 'command', 'none'):
            raise ValueError(
                "odom_source must be 'encoder', 'command' or 'none'"
            )
        self.odom_frame = str(self.get_parameter('odom_frame').value)
        self.base_frame = str(self.get_parameter('base_frame').value)
        if self.odom_frame == self.base_frame:
            raise ValueError('odom_frame and base_frame must differ')
        self.publish_odom_tf = bool(
            self.get_parameter('publish_odom_tf').value
        )
        self.linear_stddev = float(
            self.get_parameter('odom_linear_stddev').value
        )
        self.angular_stddev = float(
            self.get_parameter('odom_angular_stddev').value
        )
        if self.linear_stddev <= 0 or self.angular_stddev <= 0:
            raise ValueError('Odometry standard deviations must be positive')

        if self.odom_source == 'encoder' and not self.enabled:
            self.get_logger().warn(
                'odom_source=encoder needs the serial bus; falling back to '
                "'command' because enable_hardware is false"
            )
            self.odom_source = 'command'

        self.port_handler = None
        self.servo = None
        self.sync_read = None

        self.cmd = (0.0, 0.0, 0.0)
        self.last_cmd = None

        self.pose = (0.0, 0.0, 0.0)
        self.body_velocity = (0.0, 0.0, 0.0)
        self.last_ticks = None
        self.last_odom_time = None
        self.encoder_failures = 0

        if self.enabled:
            if (
                len(self.ids) != 3
                or len(set(self.ids)) != 3
                or any(i < 1 or i > 253 for i in self.ids)
            ):
                raise ValueError(
                    'Specify three distinct wheel_ids in [1, 253]'
                )
            self.connect_motors()
        else:
            self.get_logger().warn(
                'DRY RUN: Motor writes disabled'
            )

        self.sub = self.create_subscription(
            Twist, '/cmd_vel', self.cmd_callback, 100
        )

        self.pub = self.create_publisher(
            Int32MultiArray, '/wheel_speeds', 100
        )

        self.odom_pub = None
        self.tf_broadcaster = None
        if self.odom_source != 'none':
            self.odom_pub = self.create_publisher(
                Odometry,
                str(self.get_parameter('odom_topic').value),
                QoSProfile(depth=10,
                           reliability=ReliabilityPolicy.RELIABLE),
            )
            if self.publish_odom_tf:
                self.tf_broadcaster = TransformBroadcaster(self)

        self.timer = self.create_timer(1.0 / self.control_rate_hz, self.update)

        self.get_logger().info(
            f'Omni drive ready; odometry source: {self.odom_source}'
        )

    def connect_motors(self):
        """Open the bus, verify every servo, and enable torque."""
        port = str(self.get_parameter('port').value)
        baud = int(self.get_parameter('baudrate').value)

        self.port_handler = PortHandler(port)
        if not self.port_handler.openPort():
            raise RuntimeError(f'Cannot open {port}')

        try:
            if not self.port_handler.setBaudRate(baud):
                raise RuntimeError('Cannot set baud rate')

            self.servo = sms_sts(self.port_handler)

            # Verify every servo before sending any motor commands
            for motor_id in self.ids:
                model, result, error = self.servo.ping(motor_id)
                if result != COMM_SUCCESS or error != 0:
                    raise RuntimeError(
                        f'Servo ID {motor_id} not responding'
                    )

                mode, result, error = self.servo.read1ByteTxRx(
                    motor_id, ADDR_MODE
                )
                if result != COMM_SUCCESS or error != 0:
                    raise RuntimeError(
                        f'Cannot read mode of servo {motor_id}'
                    )
                if mode != 1:
                    raise RuntimeError(
                        f'Servo {motor_id} is in Mode {mode}, '
                        'not Wheel Mode (1)'
                    )

                self.get_logger().info(
                    f'Servo {motor_id}: model {model}, wheel mode OK'
                )

            self.sync_read = GroupSyncRead(
                self.servo, ADDR_PRESENT_POSITION, PRESENT_BLOCK_LENGTH
            )
            for motor_id in self.ids:
                if not self.sync_read.addParam(motor_id):
                    raise RuntimeError(
                        f'Cannot add servo {motor_id} to the sync read'
                    )

            # Zero targets before enabling torque
            self.write_speeds([0, 0, 0])

            for motor_id in self.ids:
                result = self.servo.write1ByteTxOnly(
                    motor_id, ADDR_TORQUE_ENABLE, 1
                )
                if result != COMM_SUCCESS:
                    raise RuntimeError(
                        f'Failed to enable servo {motor_id}'
                    )

        except Exception:
            self.stop_motors()
            self.port_handler.closePort()
            self.port_handler = None
            raise

        self.get_logger().info('Motors connected')

    def cmd_callback(self, msg):
        """Store the latest finite body velocity request."""
        values = (
            float(msg.linear.x),
            float(msg.linear.y),
            float(msg.angular.z)
        )

        if not all(math.isfinite(v) for v in values):
            self.get_logger().warn('Ignoring invalid /cmd_vel')
            return

        self.cmd = values
        self.last_cmd = time.monotonic()

    def inverse_kinematics(self, vx, vy, wz):
        """Return raw wheel speed registers for a body velocity."""
        tangential = kin.body_to_wheel(self.matrix, (vx, vy, wz))

        speeds = [
            sign * kin.ticks_to_raw_speed(speed / self.wheel_radius)
            for speed, sign in zip(tangential, self.signs)
        ]

        # Scale all wheel speeds equally to preserve direction
        largest = max(abs(s) for s in speeds)
        if largest > self.max_raw:
            scale = self.max_raw / largest
            speeds = [s * scale for s in speeds]

        return [int(round(s)) for s in speeds]

    def write_speeds(self, speeds):
        """Write the three goal speed registers."""
        if self.servo is None:
            return

        for motor_id, speed in zip(self.ids, speeds):
            # Feetech signed-magnitude 15-bit representation
            encoded = self.servo.scs_toscs(int(speed), 15)

            result = self.servo.write2ByteTxOnly(
                motor_id, ADDR_GOAL_SPEED, encoded
            )
            if result != COMM_SUCCESS:
                raise RuntimeError(
                    f'Speed write failed for servo {motor_id}'
                )

    def read_encoders(self):
        """
        Return per-wheel ``(position, raw_speed)`` or ``None`` on error.

        One sync-read transaction covers all three servos, which keeps the
        bus time well inside a 50 Hz control period.
        """
        if self.sync_read is None:
            return None
        if self.sync_read.txRxPacket() != COMM_SUCCESS:
            return None

        readings = []
        for motor_id in self.ids:
            available, error = self.sync_read.isAvailable(
                motor_id, ADDR_PRESENT_POSITION, PRESENT_BLOCK_LENGTH
            )
            if not available or error != 0:
                return None
            position = self.sync_read.getData(
                motor_id, ADDR_PRESENT_POSITION, 2
            ) & POSITION_MASK
            raw_speed = self.servo.scs_tohost(
                self.sync_read.getData(motor_id, ADDR_PRESENT_SPEED, 2), 15
            )
            readings.append((position, raw_speed))
        return readings

    def measure_body_velocity(self, dt):
        """
        Estimate the body velocity from encoder motion over ``dt``.

        Returns ``None`` when no usable sample is available yet, which
        happens on the first cycle and after a bus read error.
        """
        readings = self.read_encoders()
        if readings is None:
            self.encoder_failures += 1
            if self.encoder_failures in (1, 10) or \
                    self.encoder_failures % 100 == 0:
                self.get_logger().warn(
                    f'Encoder read failed ({self.encoder_failures} in a row); '
                    'odometry is paused'
                )
            self.last_ticks = None
            return None

        if self.encoder_failures:
            self.get_logger().info('Encoder reads recovered')
            self.encoder_failures = 0

        ticks = [position for position, _ in readings]
        previous = self.last_ticks
        self.last_ticks = ticks
        if previous is None or dt <= 0.0:
            return None

        # Tangential ground speed of each wheel, in the body sign convention.
        tangential = [
            sign * kin.tick_delta(old, new)
            * (2.0 * math.pi / kin.TICKS_PER_REVOLUTION)
            * self.wheel_radius / dt
            for old, new, sign in zip(previous, ticks, self.encoder_signs)
        ]
        return tuple(kin.wheel_to_body(self.inverse_matrix, tangential))

    def update_odometry(self, commanded, stamp):
        """Integrate the pose and publish odometry for this cycle."""
        if self.odom_source == 'none':
            return

        now = stamp.sec + stamp.nanosec * 1e-9
        dt = 0.0 if self.last_odom_time is None else now - self.last_odom_time
        self.last_odom_time = now
        # Guard against a clock jump or a badly overrun timer callback.
        if not math.isfinite(dt) or dt <= 0.0 or dt > 1.0:
            dt = 0.0

        if self.odom_source == 'encoder':
            measured = self.measure_body_velocity(dt)
            if measured is None:
                # Hold the previous velocity estimate but do not integrate
                # motion we did not observe.
                self.body_velocity = (0.0, 0.0, 0.0)
                dt = 0.0
            else:
                self.body_velocity = measured
        else:
            self.body_velocity = tuple(float(v) for v in commanded)

        if dt > 0.0:
            self.pose = kin.integrate_pose(
                self.pose, self.body_velocity, dt
            )

        self.publish_odometry(stamp)

    def publish_odometry(self, stamp):
        """Publish the current pose and velocity, and TF if configured."""
        vx, vy, wz = self.body_velocity
        x, y, theta = self.pose
        quaternion = kin.yaw_to_quaternion(theta)
        var_x, var_y, var_yaw = kin.velocity_covariance(
            self.body_velocity, self.linear_stddev, self.angular_stddev
        )

        message = Odometry()
        message.header.stamp = stamp
        message.header.frame_id = self.odom_frame
        message.child_frame_id = self.base_frame
        message.pose.pose.position.x = x
        message.pose.pose.position.y = y
        (message.pose.pose.orientation.x, message.pose.pose.orientation.y,
         message.pose.pose.orientation.z,
         message.pose.pose.orientation.w) = quaternion
        message.twist.twist.linear.x = vx
        message.twist.twist.linear.y = vy
        message.twist.twist.angular.z = wz

        # Row-major 6x6 covariances. The EKF is configured to consume the
        # twist only, so the pose block simply grows a fixed amount per
        # second and the unobserved axes are marked as unknown.
        unknown = 1e6
        pose_cov = [0.0] * 36
        twist_cov = [0.0] * 36
        for index, value in enumerate(
            (0.05, 0.05, unknown, unknown, unknown, 0.1)
        ):
            pose_cov[index * 6 + index] = value
        for index, value in enumerate(
            (var_x, var_y, unknown, unknown, unknown, var_yaw)
        ):
            twist_cov[index * 6 + index] = value
        message.pose.covariance = pose_cov
        message.twist.covariance = twist_cov

        self.odom_pub.publish(message)

        if self.tf_broadcaster is not None:
            transform = TransformStamped()
            transform.header.stamp = stamp
            transform.header.frame_id = self.odom_frame
            transform.child_frame_id = self.base_frame
            transform.transform.translation.x = x
            transform.transform.translation.y = y
            (transform.transform.rotation.x, transform.transform.rotation.y,
             transform.transform.rotation.z,
             transform.transform.rotation.w) = quaternion
            self.tf_broadcaster.sendTransform(transform)

    def update(self):
        """Run one control cycle: measure, publish, then command."""
        if (
            self.last_cmd is None
            or time.monotonic() - self.last_cmd > self.timeout
        ):
            velocities = (0.0, 0.0, 0.0)
        else:
            velocities = self.cmd

        stamp = self.get_clock().now().to_msg()
        speeds = self.inverse_kinematics(*velocities)

        # Read before writing so the pose reflects the motion that the
        # previous command actually produced.
        try:
            self.update_odometry(velocities, stamp)
        except Exception as exc:
            self.get_logger().error(f'Odometry update failed: {exc}')

        self.pub.publish(Int32MultiArray(data=speeds))

        if self.enabled:
            try:
                self.write_speeds(speeds)
            except Exception as exc:
                self.get_logger().fatal(f'Motor error: {exc}')
                self.stop_motors()
                raise

    def stop_motors(self):
        """Command zero speed and drop torque on every wheel."""
        if self.servo is None:
            return

        try:
            self.write_speeds([0, 0, 0])
            for motor_id in self.ids:
                self.servo.write1ByteTxOnly(motor_id, ADDR_TORQUE_ENABLE, 0)
        except Exception as exc:
            self.get_logger().error(f'Stop attempt failed: {exc}')

    def close(self):
        """Stop the wheels and release the serial port."""
        self.stop_motors()
        if self.port_handler is not None:
            self.port_handler.closePort()


def main(args=None):
    """Run the omni drive node."""
    rclpy.init(args=args)
    node = None

    try:
        node = OmniDrive()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
