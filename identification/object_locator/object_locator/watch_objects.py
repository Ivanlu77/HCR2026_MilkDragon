"""Print object positions from the camera continuously.

    ros2 run object_locator watch_objects               # every object
    ros2 run object_locator watch_objects pill_bottle   # only this class
    ros2 run object_locator watch_objects pill_bottle --log   # one line each

Positions are metres from the camera: x forward, y left (+) / right (-),
z up (+) / down (-). Ctrl+C to stop.
"""

import argparse
import math
import sys
import time

import rclpy
from rclpy.qos import qos_profile_sensor_data

from object_locator_interfaces.msg import DetectedObjectArray


def describe(objects, target):
    """One line describing the objects in a frame."""
    if not objects:
        return f'no {target or "objects"} in view'
    parts = []
    for obj in objects:
        p = obj.position
        side = 'left' if p.y >= 0 else 'right'
        height = 'above' if p.z >= 0 else 'below'
        parts.append(
            f'{obj.label} ({obj.confidence:.2f}): x {p.x:5.2f}  '
            f'y {p.y:+5.2f}  z {p.z:+5.2f} m  | {obj.distance:4.2f} m away, '
            f'{abs(p.y):.2f} m {side}, {abs(p.z):.2f} m {height}'
        )
    return '   '.join(parts)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Print object positions from the camera continuously.')
    parser.add_argument('target', nargs='?', default='',
                        help='class name, e.g. pill_bottle (default: any)')
    parser.add_argument('--log', action='store_true',
                        help='print a new line per update instead of '
                             'refreshing one line')
    parser.add_argument('--rate', type=float, default=5.0,
                        help='maximum prints per second (default 5)')
    parser.add_argument('--topic', default='/object_locator/detections')
    args, ros_args = parser.parse_known_args(argv)

    rclpy.init(args=ros_args)
    node = rclpy.create_node('watch_objects')
    state = {'last_print': 0.0, 'width': 0, 'got': False}
    target = args.target.strip().lower()

    def on_detections(msg):
        state['got'] = True
        now = time.monotonic()
        if args.rate > 0 and now - state['last_print'] < 1.0 / args.rate:
            return
        state['last_print'] = now
        objects = [o for o in msg.objects
                   if not target or o.label.lower() == target]
        objects = [o for o in objects if math.isfinite(o.distance)]
        line = describe(objects, args.target)
        if args.log:
            print(f'{time.strftime("%H:%M:%S")}  {line}', flush=True)
        else:
            pad = max(0, state['width'] - len(line))
            sys.stdout.write('\r' + line + ' ' * pad)
            sys.stdout.flush()
            state['width'] = len(line)

    node.create_subscription(DetectedObjectArray, args.topic, on_detections,
                             qos_profile_sensor_data)
    print(f'Watching {args.topic} '
          f'({"only " + args.target if args.target else "all objects"}); '
          'x forward, y left, z up, metres. Ctrl+C to stop.')
    started = time.monotonic()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.5)
            if not state['got'] and time.monotonic() - started > 5.0:
                print('No detections yet: is object_locator running?',
                      file=sys.stderr)
                started = time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        print()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
