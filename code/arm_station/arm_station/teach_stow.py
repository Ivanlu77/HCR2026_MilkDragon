"""
Save where the arms are now as their stow pose.

    ros2 run arm_station teach_stow            # arms where they rest
    ros2 run arm_station teach_stow --release  # first let go of them

The station must be running: it owns the servo boards. ``--release``
turns the torque off first, so the arms can be put on their rests by
hand; press Enter when they are there.
"""

import argparse
import sys

import rclpy
from std_srvs.srv import Trigger


def call(node, name, timeout_s=90.0):
    """Call one Trigger service; return the response or None."""
    client = node.create_client(Trigger, name)
    if not client.wait_for_service(timeout_sec=5.0):
        print(f'{name} is not there: is arm_station running?')
        return None
    future = client.call_async(Trigger.Request())
    rclpy.spin_until_future_complete(node, future, timeout_sec=timeout_s)
    return future.result()


def main(argv=None):
    """Release the arms if asked, then save the stow pose."""
    parser = argparse.ArgumentParser(description='Save the stow pose.')
    parser.add_argument('--release', action='store_true',
                        help='turn the torque off first')
    args, ros_args = parser.parse_known_args(argv)
    rclpy.init(args=ros_args)
    node = rclpy.create_node('arm_station_teach_stow')
    try:
        if args.release:
            reply = call(node, '/arm_station/release')
            if reply is None or not reply.success:
                print(reply.message if reply else 'release failed')
                return 1
            input('Torque is off. Put both arms on their rests, then press '
                  'Enter...')
        reply = call(node, '/arm_station/teach_stow')
        if reply is None:
            return 1
        print(reply.message)
        return 0 if reply.success else 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    sys.exit(main())
