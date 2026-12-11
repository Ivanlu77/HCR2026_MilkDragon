"""
Drive the base from a terminal with W/S, A/D and Q/E.

    ros2 run mlkdrg_control keyboard_teleop

The keys are the same as the debug console's "Keyboard drive": hold W/S
to drive forward and back, A/D to slide left and right, Q/E to turn left
and right. ``+`` and ``-`` raise and lower the speed, forward and turning
together, by 10 % a press. Releasing the key stops the base; any other
key stops it at once, and Ctrl+C quits.

A terminal reports no key releases, only the repeats of a held key. A key
therefore counts as held for ``FIRST_HOLD_S`` after it is pressed (long
enough to reach the first repeat) and for ``REPEAT_HOLD_S`` after each
repeat. A single tap is a short nudge. Only the last key pressed repeats,
so two keys cannot be held together here; the debug console page can.
"""

import math
import select
import sys
import termios
import threading
import time
import tty

from geometry_msgs.msg import Twist
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool

# key -> (axis, direction): x is forward, y is left, turn is
# counter-clockwise.
KEYS = {
    'w': ('x', 1.0), 's': ('x', -1.0),
    'a': ('y', 1.0), 'd': ('y', -1.0),
    'q': ('turn', 1.0), 'e': ('turn', -1.0),
}
# key -> object_approach controller on (True) / off (False).
CONTROLLER_KEYS = {'c': True, 'v': False}
# key -> speed factor. '=' and '_' are '+' and '-' without Shift.
SPEED_KEYS = {'+': 1.1, '=': 1.1, '-': 1 / 1.1, '_': 1 / 1.1}
# The speed stays within these multiples of the starting speed.
MIN_SCALE, MAX_SCALE = 0.2, 2.5
FIRST_HOLD_S = 0.6      # desktops start repeating a key after 0.25-0.5 s
REPEAT_HOLD_S = 0.2     # repeats then come every 30 ms or so
RATE_HZ = 20.0

HELP = """
Keyboard drive (this window must have the focus)

      Q   W   E        W / S   forward / back
      A   S   D        A / D   slide left / right
                       Q / E   turn left / right
                       + / -   faster / slower (10 % a press)
                       C / V   object controller on / off

Hold a key to move, release it to stop. Any other key stops at once.
A drive key always overrides the object controller.
Ctrl+C quits.
"""


class HeldKeys:
    """Work out which keys are held from the key presses a terminal sends."""

    def __init__(self):
        self.until = {}     # key -> when it stops counting as held

    def press(self, key, now):
        """Note a key press or repeat. Returns False for an unknown key."""
        key = key.lower()
        if key not in KEYS:
            self.until.clear()
            return False
        repeating = self.until.get(key, 0.0) > now
        self.until[key] = now + (REPEAT_HOLD_S if repeating else FIRST_HOLD_S)
        return True

    def direction(self, now):
        """Return (x, y, turn), each -1 to 1, or None when nothing is held."""
        self.until = {k: t for k, t in self.until.items() if t > now}
        if not self.until:
            return None
        axes = {'x': 0.0, 'y': 0.0, 'turn': 0.0}
        for key in self.until:
            axis, sign = KEYS[key]
            axes[axis] += sign
        # Moving diagonally is no faster than moving straight.
        scale = 1.0 / max(1.0, math.hypot(axes['x'], axes['y']))
        return (axes['x'] * scale, axes['y'] * scale, axes['turn'])


class KeyboardTeleop(Node):
    """Publish velocity commands for the keys held in this terminal."""

    def __init__(self):
        super().__init__('keyboard_teleop')
        # Named as teleop_twist_keyboard's, which this node replaced.
        self.declare_parameter('speed', 0.15)   # m/s
        self.declare_parameter('turn', 0.8)     # rad/s
        self.base_speed = abs(float(self.get_parameter('speed').value))
        self.base_turn = abs(float(self.get_parameter('turn').value))
        self.scale = 1.0
        self.lock = threading.Lock()
        self.keys = HeldKeys()
        self.moving = False
        self.publisher = self.create_publisher(Twist, 'cmd_vel', 10)
        self.controller_pub = self.create_publisher(
            Bool, '/object_approach/enable', 10)
        self.create_timer(1.0 / RATE_HZ, self.tick)

    @property
    def speed(self):
        """Return the forward and sideways speed now, m/s."""
        return self.base_speed * self.scale

    @property
    def turn(self):
        """Return the turning speed now, rad/s."""
        return self.base_turn * self.scale

    def change_speed(self, factor):
        """Scale both speeds by ``factor``, within the limits."""
        with self.lock:
            self.scale = min(MAX_SCALE, max(MIN_SCALE, self.scale * factor))
        return self.speed, self.turn

    def on_key(self, key):
        """
        Take a key read from the terminal.

        Returns the new (speed, turn) for a speed key, True/False for a
        controller key, else None. Speed and controller keys do not stop
        the base.
        """
        if key in SPEED_KEYS:
            return self.change_speed(SPEED_KEYS[key])
        if key.lower() in CONTROLLER_KEYS:
            on = CONTROLLER_KEYS[key.lower()]
            self.controller_pub.publish(Bool(data=on))
            return on
        with self.lock:
            self.keys.press(key, time.monotonic())
        return None

    def tick(self):
        """Publish while a key is held, then one stop."""
        with self.lock:
            direction = self.keys.direction(time.monotonic())
        if direction is None and not self.moving:
            return
        message = Twist()
        if direction is not None:
            message.linear.x = direction[0] * self.speed
            message.linear.y = direction[1] * self.speed
            message.angular.z = direction[2] * self.turn
        self.moving = direction is not None
        self.publisher.publish(message)

    def stop(self):
        """Stop the base."""
        self.publisher.publish(Twist())


def read_keys(node, done):
    """Pass the terminal's key presses to the node until Ctrl+C."""
    while not done.is_set():
        ready, _, _ = select.select([sys.stdin], [], [], 0.1)
        if not ready:
            continue
        key = sys.stdin.read(1)
        if key in ('', '\x03', '\x04'):     # closed, Ctrl+C, Ctrl+D
            done.set()
            return
        speeds = node.on_key(key)
        if isinstance(speeds, bool):
            sys.stdout.write('\rObject controller '
                             + ('ON\r\n' if speeds else 'OFF\r\n'))
            sys.stdout.flush()
        elif speeds is not None:
            # Raw mode: a newline does not return the carriage.
            sys.stdout.write(f'\rSpeed {speeds[0]:.2f} m/s, turn '
                             f'{speeds[1]:.2f} rad/s\r\n')
            sys.stdout.flush()


def main(args=None):
    """Drive from the terminal until Ctrl+C."""
    if not sys.stdin.isatty():
        sys.exit('keyboard_teleop needs a terminal: start it with ros2 run '
                 'in a terminal window, not in the background')
    rclpy.init(args=args)
    node = KeyboardTeleop()
    print(HELP)
    print(f'Speed {node.speed:.2f} m/s, turn {node.turn:.2f} rad/s, '
          f'publishing on {node.publisher.topic_name}')
    saved = termios.tcgetattr(sys.stdin)
    done = threading.Event()
    reader = threading.Thread(
        target=read_keys, args=(node, done), daemon=True
    )
    try:
        # Keys arrive one at a time and unechoed; Ctrl+C arrives as a key.
        tty.setraw(sys.stdin, termios.TCSANOW)
        reader.start()
        while rclpy.ok() and not done.is_set():
            rclpy.spin_once(node, timeout_sec=0.1)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        done.set()
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, saved)
        if rclpy.ok():
            node.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
