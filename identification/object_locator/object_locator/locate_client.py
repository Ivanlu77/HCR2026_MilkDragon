"""Ask the object_locator node for an object and print where it is.

    ros2 run object_locator locate_object            # every object
    ros2 run object_locator locate_object bottle     # only bottles
    ros2 run object_locator locate_object cup -c 0.3 # lower confidence
"""

import argparse
import sys

import rclpy

from object_locator_interfaces.srv import LocateObject


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('target', nargs='?', default='',
                        help='class name, e.g. bottle (default: any)')
    parser.add_argument('-c', '--min-confidence', type=float, default=0.0,
                        help='0 to 1; 0 uses the node default')
    parser.add_argument('-s', '--service', default='/object_locator/locate')
    parser.add_argument('-w', '--wait', type=float, default=10.0,
                        help='seconds to wait for the service')
    args, ros_args = parser.parse_known_args(argv)

    rclpy.init(args=ros_args)
    node = rclpy.create_node('locate_object_client')
    try:
        client = node.create_client(LocateObject, args.service)
        if not client.wait_for_service(timeout_sec=args.wait):
            print(f'Service {args.service} not available. Is the '
                  'object_locator node running?', file=sys.stderr)
            return 1
        request = LocateObject.Request(
            target=args.target, min_confidence=args.min_confidence
        )
        future = client.call_async(request)
        rclpy.spin_until_future_complete(node, future, timeout_sec=30.0)
        response = future.result()
        if response is None:
            print('No response from the service', file=sys.stderr)
            return 1

        print(response.message)
        if response.objects:
            print(f'\nRelative to the camera ({response.header.frame_id}): '
                  'x forward, y left, z up, metres')
            print(f'{"label":<14}{"conf":>6}{"x":>8}{"y":>8}{"z":>8}'
                  f'{"dist":>8}')
            for obj in response.objects:
                p = obj.position
                print(f'{obj.label:<14}{obj.confidence:>6.2f}{p.x:>8.2f}'
                      f'{p.y:>+8.2f}{p.z:>+8.2f}{obj.distance:>8.2f}')
        return 0 if response.success else 2
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    sys.exit(main())
