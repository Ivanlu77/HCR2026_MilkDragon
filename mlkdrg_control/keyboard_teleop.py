"""Terminal keyboard control for the omnidirectional base."""

import os
import select
import sys
import termios
import tty

from geometry_msgs.msg import Twist
import rclpy
from rclpy.node import Node


# Body frame: +x forward, +y left, +z counterclockwise.
MOVEMENT = {
    'w': (1, 0, 0),
    's': (-1, 0, 0),
    'a': (0, 1, 0),
    'd': (0, -1, 0),
    'q': (0, 0, 1),
    'e': (0, 0, -1),
}


def twist_for_key(key, linear_speed, angular_speed):
    """Return the velocity selected by one key, or zero for other keys."""
    forward, left, turn = MOVEMENT.get(key.lower(), (0, 0, 0))
    twist = Twist()
    twist.linear.x = forward * linear_speed
    twist.linear.y = left * linear_speed
    twist.angular.z = turn * angular_speed
    return twist


def main(args=None):
    """Read single keys from a terminal and publish body velocity commands."""
    rclpy.init(args=args)
    node = Node('keyboard_teleop')
    node.declare_parameter('speed', 0.25)
    node.declare_parameter('turn', 1.6)
    linear_speed = float(node.get_parameter('speed').value)
    angular_speed = float(node.get_parameter('turn').value)
    if linear_speed <= 0 or angular_speed <= 0:
        raise ValueError('speed and turn must be positive')
    publisher = node.create_publisher(Twist, 'cmd_vel', 10)

    if not sys.stdin.isatty():
        raise RuntimeError('keyboard_teleop requires a terminal')
    fd = sys.stdin.fileno()
    original_settings = termios.tcgetattr(fd)
    print('W/S: forward/back  A/D: strafe left/right  Q/E: turn left/right')
    print('R/F: linear speed +/-  T/G: turn speed +/-')
    print('Space or any other key: stop  Ctrl-C: quit')
    print('Keep this window focused. Commands expire if no key is pressed.')
    try:
        tty.setraw(fd)
        while rclpy.ok():
            ready, _, _ = select.select([fd], [], [], 0.1)
            if not ready:
                continue
            data = os.read(fd, 1)
            if not data:
                break
            key = data.decode('utf-8', errors='ignore')
            if key == '\x03':
                break
            if key.lower() in ('r', 'f', 't', 'g'):
                if key.lower() == 'r':
                    linear_speed *= 1.1
                elif key.lower() == 'f':
                    linear_speed /= 1.1
                elif key.lower() == 't':
                    angular_speed *= 1.1
                else:
                    angular_speed /= 1.1
                print(f'\r\nLinear: {linear_speed:.3f} m/s, '
                      f'turn: {angular_speed:.3f} rad/s\r')
                publisher.publish(Twist())
                continue
            publisher.publish(twist_for_key(key, linear_speed, angular_speed))
    finally:
        if rclpy.ok():
            publisher.publish(Twist())
        termios.tcsetattr(fd, termios.TCSADRAIN, original_settings)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
