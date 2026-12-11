"""Take photos with the OAK-D through the object_locator node.

    ros2 run object_locator take_photo                    # one, default folder
    ros2 run object_locator take_photo ~/photos/mug       # into a folder
    ros2 run object_locator take_photo ~/photos/mug -p mug -n 50 -i 1.0
    ros2 run object_locator take_photo ~/shots --depth    # with depth images

-n/-i take a series (e.g. 50 photos, one per second) for training data:
move the object or camera between shots. Ctrl+C stops early.
"""

import argparse
import sys
import time

import rclpy

from object_locator_interfaces.srv import CapturePhoto


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Take photos with the OAK-D and save them as PNGs.'
    )
    parser.add_argument('folder', nargs='?', default='',
                        help='where to save (default: node photo_dir)')
    parser.add_argument('-p', '--prefix', default='',
                        help='file name start (default: photo)')
    parser.add_argument('-d', '--depth', action='store_true',
                        help='also save depth images')
    parser.add_argument('-n', '--count', type=int, default=1,
                        help='number of photos (default 1)')
    parser.add_argument('-i', '--interval', type=float, default=1.0,
                        help='seconds between photos (default 1.0)')
    parser.add_argument('-s', '--service', default='/object_locator/capture')
    args, ros_args = parser.parse_known_args(argv)
    if args.count < 1 or args.interval < 0:
        parser.error('--count must be >= 1 and --interval >= 0')

    rclpy.init(args=ros_args)
    node = rclpy.create_node('take_photo_client')
    saved = 0
    try:
        client = node.create_client(CapturePhoto, args.service)
        if not client.wait_for_service(timeout_sec=10.0):
            print(f'Service {args.service} not available. Is the '
                  'object_locator node running?', file=sys.stderr)
            return 1
        for index in range(args.count):
            started = time.monotonic()
            future = client.call_async(CapturePhoto.Request(
                folder=args.folder, prefix=args.prefix,
                include_depth=args.depth,
            ))
            rclpy.spin_until_future_complete(node, future, timeout_sec=15.0)
            response = future.result()
            if response is None:
                print('No response from the service', file=sys.stderr)
                return 1
            if not response.success:
                print(f'Failed: {response.message}', file=sys.stderr)
                return 1
            saved += 1
            counter = f'[{index + 1}/{args.count}] ' if args.count > 1 else ''
            print(counter + response.files[0])
            for extra in response.files[1:]:
                print(' ' * len(counter) + extra)
            if index + 1 < args.count:
                time.sleep(max(0.0, args.interval
                               - (time.monotonic() - started)))
        return 0
    except KeyboardInterrupt:
        print(f'\nStopped after {saved} photo(s)')
        return 0
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    sys.exit(main())
