r"""
Drive straight until the odometry mouse has counted a fixed distance.

Closed loop on the mouse itself: the base drives forward (or backward)
until the mouse reports ``counts`` counts along its forward axis, slowing
down near the end, then stops and prints the exact count total. Measure
how far the robot really moved with a tape measure; metres / counts is
the mouse scale (counts per inch = counts / metres * 0.0254).

The mouse is read directly (exclusively grabbed), so no ``mouse_odom``
node may be running. The base must be up (``base.launch.py
enable_hardware:=true 'wheel_ids:=[7,8,9]' use_mouse:=false``), because
motion goes through ``/cmd_vel`` and ``omni_drive``.

Heading is held on the wheel-odometry yaw, and sideways mouse counts are
steered back toward zero, so the path stays straight and the mouse's
forward axis carries the distance.

Example (about 0.4 m forward, then back to the start):

    ros2 run mlkdrg_control mouse_distance_test --ros-args -p counts:=10000
    ros2 run mlkdrg_control mouse_distance_test --ros-args \
        -p counts:=10000 -p direction:=-1
"""

import math
import time

from geometry_msgs.msg import Twist
from mlkdrg_control.mouse_odom import MouseReader
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node


def yaw_of(q):
    """Yaw of a geometry_msgs Quaternion."""
    return math.atan2(2 * (q.w * q.z + q.x * q.y),
                      1 - 2 * (q.y * q.y + q.z * q.z))


def speed_for(remaining, max_speed, min_speed, slow_counts):
    """Forward speed for the counts still to go: full, then a ramp down."""
    if remaining <= 0:
        return 0.0
    return max(min_speed, min(max_speed, max_speed * remaining / slow_counts))


class MouseDistanceTest(Node):
    """Closed-loop straight drive measured by the mouse."""

    def __init__(self):
        super().__init__('mouse_distance_test')
        self.declare_parameter('counts', 10000)
        self.declare_parameter('direction', 1)
        self.declare_parameter('max_speed', 0.05)
        self.declare_parameter('min_speed', 0.01)
        self.declare_parameter('slow_counts', 2000)
        self.declare_parameter('heading_gain', 1.5)
        self.declare_parameter('lateral_gain', 0.00002)
        self.declare_parameter('timeout_s', 60.0)
        self.declare_parameter(
            'device',
            '/dev/input/by-path/platform-3610000.usb-usb-0:1.1:1.0-event-mouse',
        )
        param = self.get_parameter
        self.target = int(param('counts').value)
        self.direction = 1 if int(param('direction').value) >= 0 else -1
        self.max_speed = float(param('max_speed').value)
        self.min_speed = float(param('min_speed').value)
        self.slow_counts = float(param('slow_counts').value)
        self.heading_gain = float(param('heading_gain').value)
        self.lateral_gain = float(param('lateral_gain').value)
        self.timeout = float(param('timeout_s').value)

        self.reader = MouseReader(
            param('device').value, True, self.get_logger()
        )
        self.cmd = self.create_publisher(Twist, '/cmd_vel', 10)
        self.create_subscription(Odometry, '/wheel/odom', self.on_wheel, 10)
        self.wheel_pose = None
        self.forward = 0   # mouse counts along robot forward (= -dy)
        self.lateral = 0   # mouse counts toward robot left (= -dx)
        self.yaw_ref = None
        self.wheel_start = None
        self.state = 'waiting'
        self.t0 = time.monotonic()
        self.last_count_time = None
        self.stop_time = None
        self.done = False
        self.create_timer(0.02, self.tick)

    def on_wheel(self, message):
        p = message.pose.pose
        self.wheel_pose = (p.position.x, p.position.y, yaw_of(p.orientation))

    def stop(self):
        self.cmd.publish(Twist())

    def tick(self):
        dx, dy = self.reader.take()
        now = time.monotonic()
        if dx or dy:
            self.last_count_time = now
        if self.state != 'waiting':
            self.forward += -dy
            self.lateral += -dx

        if self.state == 'waiting':
            if not self.reader.connected or self.wheel_pose is None:
                if now - self.t0 > 10.0:
                    self.get_logger().error(
                        'Mouse or /wheel/odom not available; is the base '
                        'running and no mouse_odom node holding the mouse?'
                    )
                    self.finish(aborted=True)
                return
            self.yaw_ref = self.wheel_pose[2]
            self.wheel_start = self.wheel_pose
            self.state = 'driving'
            self.t0 = now
            self.last_count_time = now
            self.get_logger().info(
                f'Driving {"forward" if self.direction > 0 else "backward"}'
                f' until the mouse counts {self.target} ...'
            )
            return

        if self.state == 'driving':
            progress = self.direction * self.forward
            remaining = self.target - progress
            if remaining <= 0:
                self.stop()
                self.state = 'settling'
                self.stop_time = now
                return
            if now - self.t0 > self.timeout:
                self.get_logger().error('Timed out; stopping.')
                self.finish(aborted=True)
                return
            if now - self.last_count_time > 1.5:
                self.get_logger().error(
                    'Mouse reports no motion while driving (lifted or '
                    'lost the floor?); stopping.'
                )
                self.finish(aborted=True)
                return
            twist = Twist()
            twist.linear.x = self.direction * speed_for(
                remaining, self.max_speed, self.min_speed, self.slow_counts
            )
            twist.linear.y = max(-0.01, min(
                0.01, -self.lateral_gain * self.lateral
            ))
            yaw_error = math.atan2(
                math.sin(self.wheel_pose[2] - self.yaw_ref),
                math.cos(self.wheel_pose[2] - self.yaw_ref),
            )
            twist.angular.z = max(-0.2, min(
                0.2, -self.heading_gain * yaw_error
            ))
            self.cmd.publish(twist)
            return

        if self.state == 'settling':
            self.stop()
            # Count any coasting after the stop command too.
            if now - self.stop_time > 1.5:
                self.finish(aborted=False)

    def finish(self, aborted):
        self.stop()
        if self.done:
            return
        self.done = True
        sx, sy, syaw = self.wheel_start or (0.0, 0.0, 0.0)
        ex, ey, eyaw = self.wheel_pose or (sx, sy, syaw)
        wheel_dist = math.hypot(ex - sx, ey - sy)
        print('\n=========== mouse distance test ===========')
        print('ABORTED - partial result' if aborted else 'Finished.')
        print(f'Mouse forward counts : {self.forward:+d}  '
              f'(target {self.direction * self.target:+d})')
        print(f'Mouse sideways counts: {self.lateral:+d}')
        print(f'Wheel odometry moved : {wheel_dist:.3f} m, yaw change '
              f'{math.degrees(eyaw - syaw):+.1f} deg')
        if self.forward:
            old = abs(self.forward) / 587.9 * 0.0254
            print(f'(Current 587.9 CPI calibration says {old:.3f} m)')
        print('Now measure the real distance moved and report it.')
        print('===========================================\n', flush=True)


def main(args=None):
    rclpy.init(args=args)
    node = MouseDistanceTest()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        node.finish(aborted=True)
    finally:
        for _ in range(5):
            node.stop()
            time.sleep(0.02)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
