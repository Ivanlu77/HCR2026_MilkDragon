import math
import time

from geometry_msgs.msg import Twist
import rclpy
from rclpy.node import Node
from scservo_sdk import COMM_SUCCESS, PortHandler, sms_sts
from std_msgs.msg import Int32MultiArray


class OmniDrive(Node):
    def __init__(self):
        super().__init__('omni_drive')

        # LeKiwi / Bambot-style 3-wheel geometry
        self.declare_parameter('wheel_radius', 0.05)
        self.declare_parameter('base_radius', 0.125)

        # Configure these from your actual hardware
        self.declare_parameter(
            'port',
            '/dev/serial/by-id/'
            'usb-1a86_USB_Single_Serial_58CD176774-if00',
        )
        self.declare_parameter('baudrate', 1000000)
        self.declare_parameter('wheel_ids', [0, 0, 0])
        self.declare_parameter('wheel_signs', [1, 1, 1])

        # Conservative initial speed limit
        self.declare_parameter('max_raw_speed', 100)
        self.declare_parameter('timeout', 0.5)
        self.declare_parameter('control_rate_hz', 50.0)

        # No hardware writes unless explicitly enabled
        self.declare_parameter('enable_hardware', False)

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
        if self.max_raw <= 0 or self.max_raw > 2500:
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

        self.port_handler = None
        self.servo = None

        self.cmd = (0.0, 0.0, 0.0)
        self.last_cmd = None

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

        self.timer = self.create_timer(1.0 / self.control_rate_hz, self.update)

        self.get_logger().info('Omni drive ready')

    def connect_motors(self):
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
                    motor_id, 33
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

            # Zero targets before enabling torque
            self.write_speeds([0, 0, 0])

            for motor_id in self.ids:
                result = self.servo.write1ByteTxOnly(
                    motor_id, 40, 1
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
        # Wheel order: left, back, right
        # Tangential wheel orientations in degrees
        angles = [150.0, -90.0, 30.0]

        speeds = []
        for angle, sign in zip(angles, self.signs):
            a = math.radians(angle)

            linear_speed = (
                math.cos(a) * vx
                + math.sin(a) * vy
                + self.base_radius * wz
            )

            angular_speed = linear_speed / self.wheel_radius

            # STS3215: 4096 encoder steps per revolution
            raw = angular_speed * 4096.0 / (2.0 * math.pi)

            speeds.append(sign * raw)

        # Scale all wheel speeds equally to preserve direction
        largest = max(abs(s) for s in speeds)
        if largest > self.max_raw:
            scale = self.max_raw / largest
            speeds = [s * scale for s in speeds]

        return [int(round(s)) for s in speeds]

    def write_speeds(self, speeds):
        if self.servo is None:
            return

        for motor_id, speed in zip(self.ids, speeds):
            # Feetech signed-magnitude 15-bit representation
            encoded = self.servo.scs_toscs(int(speed), 15)

            result = self.servo.write2ByteTxOnly(
                motor_id, 46, encoded
            )
            if result != COMM_SUCCESS:
                raise RuntimeError(
                    f'Speed write failed for servo {motor_id}'
                )

    def update(self):
        if (
            self.last_cmd is None
            or time.monotonic() - self.last_cmd > self.timeout
        ):
            velocities = (0.0, 0.0, 0.0)
        else:
            velocities = self.cmd

        speeds = self.inverse_kinematics(*velocities)

        self.pub.publish(Int32MultiArray(data=speeds))

        if self.enabled:
            try:
                self.write_speeds(speeds)
            except Exception as exc:
                self.get_logger().fatal(f'Motor error: {exc}')
                self.stop_motors()
                raise

    def stop_motors(self):
        if self.servo is None:
            return

        try:
            self.write_speeds([0, 0, 0])
            for motor_id in self.ids:
                self.servo.write1ByteTxOnly(motor_id, 40, 0)
        except Exception as exc:
            self.get_logger().error(f'Stop attempt failed: {exc}')

    def close(self):
        self.stop_motors()
        if self.port_handler is not None:
            self.port_handler.closePort()


def main(args=None):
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
