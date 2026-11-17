"""
Teach the arm its stow pose and the poses of each operation.

Put the arm where it should be (for example with the leader arm or a
policy), then save the measured pose:

    ros2 run mlkdrg_control arm_teach show
    ros2 run mlkdrg_control arm_teach stow            # this pose is "stowed"
    ros2 run mlkdrg_control arm_teach add PICK_TO_TRAY
    ros2 run mlkdrg_control arm_teach undo PICK_TO_TRAY
    ros2 run mlkdrg_control arm_teach clear PICK_TO_TRAY

``arm_task_server`` replays an operation's poses in the order they were
added and then returns to the stow pose. Needs ``so101_bridge`` running.
"""

import argparse
import sys
import time

from mlkdrg_control import arm_motions
import rclpy
from rclpy.qos import qos_profile_sensor_data
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import JointState


def read_pose(timeout=5.0):
    """Return the measured joints, or None if the bridge is silent."""
    rclpy.init()
    node = rclpy.create_node('arm_teach')
    seen = []
    node.create_subscription(
        JointState, '/so101/joint_states',
        lambda message: seen.append(list(message.position)),
        qos_profile_sensor_data,
    )
    end = time.monotonic() + timeout
    while len(seen) < 3 and time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_node()
    rclpy.shutdown()
    count = len(arm_motions.JOINTS)
    return seen[-1][:count] if seen and len(seen[-1]) >= count else None


def main(args=None):
    """Run one teaching command."""
    parser = argparse.ArgumentParser(
        description='Teach the arm its stow pose and operation poses.'
    )
    parser.add_argument('command',
                        choices=['show', 'stow', 'add', 'undo', 'clear'])
    parser.add_argument('operation', nargs='?',
                        choices=arm_motions.OPERATIONS)
    parser.add_argument('--file', default=str(arm_motions.DEFAULT_PATH))
    options = parser.parse_args(remove_ros_args(args or sys.argv)[1:])
    if options.command in ('add', 'undo', 'clear') and not options.operation:
        parser.error(f'{options.command} needs an operation')
    motions = arm_motions.load(options.file)
    poses = None
    if options.operation:
        poses = motions['operations'].setdefault(options.operation, [])
    if options.command in ('stow', 'add'):
        pose = read_pose()
        if pose is None:
            sys.exit('No /so101/joint_states: is so101_bridge running?')
        if options.command == 'stow':
            motions['stow'] = pose
        else:
            poses.append(pose)
    elif options.command == 'undo' and poses:
        poses.pop()
    elif options.command == 'clear':
        poses.clear()
    if options.command != 'show':
        arm_motions.save(motions, options.file)
    print(options.file)
    print('  joints:', ', '.join(arm_motions.JOINTS))
    stow = motions['stow']
    print('  stow:', 'not taught' if stow is None
          else ' '.join(f'{v:.1f}' for v in stow))
    for name in arm_motions.OPERATIONS:
        taught = motions['operations'].get(name) or []
        print(f'  {name}: {len(taught)} poses')
        for pose in taught:
            print('    ' + ' '.join(f'{v:.1f}' for v in pose))


if __name__ == '__main__':
    main()
