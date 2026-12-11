"""
Run the odometry EKF, and change what it fuses while the robot is up.

robot_localization reads its sensor list once, at start. To change the
odometry mode without restarting the whole robot, this node owns the
``ekf_node`` process: on a request it stops the filter, starts it again
with the other mode's file from ``config/``, and puts it back at the pose
the old one had reached, so ``odom -> base_link`` does not jump to zero.

    /odom/set_mode   std_msgs/String   in: a mode name (see odom_modes)
    /odom/mode       std_msgs/String   out, latched: JSON
                     {"mode", "file", "switching", "running", "error"}

For about a second during a change nothing publishes ``/odometry/filtered``
or ``odom -> base_link``. Do it with the robot standing still.
"""

import ctypes
import json
import math
from pathlib import Path
import signal
import subprocess

from ament_index_python.packages import (
    get_package_prefix,
    get_package_share_directory,
)
from geometry_msgs.msg import PoseWithCovarianceStamped
from mlkdrg_control import odom_modes
from nav_msgs.msg import Odometry
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String

# After a start, the pose is sent this many times, this far apart: the new
# filter needs a moment before it listens.
RESTORE_FIRST = 1.0
RESTORE_REPEAT = 3
RESTORE_PERIOD = 0.3
PR_SET_PDEATHSIG = 1


def ekf_command(executable, params_file):
    """Return the command line of the filter for one parameter file."""
    return [
        str(executable), '--ros-args',
        '-r', '__node:=ekf_filter_node',
        '--params-file', str(params_file),
        '-r', 'odometry/filtered:=/odometry/filtered',
    ]


def _die_with_parent():
    # If this node is killed outright, the filter must not live on and keep
    # publishing odom -> base_link next to the next launch's filter.
    try:
        ctypes.CDLL('libc.so.6').prctl(PR_SET_PDEATHSIG, signal.SIGTERM)
    except OSError:
        pass


class OdomSelect(Node):

    def __init__(self):
        super().__init__('odom_select')
        self.declare_parameter('mode', 'auto')
        # A file name from config/ that replaces the first mode's own.
        self.declare_parameter('ekf_config', '')
        self.declare_parameter(
            'config_dir',
            str(Path(get_package_share_directory('mlkdrg_control')) / 'config'),
        )
        self.config_dir = Path(str(self.get_parameter('config_dir').value))
        self.executable = (
            Path(get_package_prefix('robot_localization'))
            / 'lib' / 'robot_localization' / 'ekf_node'
        )
        self.child = None
        self.mode = ''
        self.file = ''
        self.error = ''
        self.pose = None            # (x, y, yaw) last reported by the filter
        self.restore = None         # the pose to give the new filter
        self.restore_left = 0
        self.restore_timer = None

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.state_pub = self.create_publisher(String, '/odom/mode', latched)
        self.pose_pub = self.create_publisher(
            PoseWithCovarianceStamped, '/set_pose', 5)
        self.create_subscription(
            Odometry, '/odometry/filtered', self.on_odometry, 10)
        self.create_subscription(String, '/odom/set_mode', self.on_request, 5)
        self.create_timer(1.0, self.watch)

        mode = odom_modes.resolve(str(self.get_parameter('mode').value))
        override = str(self.get_parameter('ekf_config').value).strip()
        self.start(mode, override or odom_modes.FILES[mode])

    # ---- the filter process ----------------------------------------------

    def start(self, mode, file):
        path = self.config_dir / file
        self.mode, self.file, self.error = mode, file, ''
        if not path.is_file():
            self.error = f'{path} does not exist'
            self.get_logger().error(f'Odometry mode {mode}: {self.error}')
            self.publish_state()
            return
        self.child = subprocess.Popen(
            ekf_command(self.executable, path), preexec_fn=_die_with_parent)
        self.get_logger().info(f'Odometry mode: {mode} ({file})')
        self.publish_state()

    def stop(self):
        child, self.child = self.child, None
        if child is None or child.poll() is not None:
            return
        child.send_signal(signal.SIGINT)
        try:
            child.wait(3.0)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()

    def running(self):
        return self.child is not None and self.child.poll() is None

    def watch(self):
        """Start the filter again if it died by itself."""
        if self.child is not None and self.child.poll() is not None \
                and not self.error:
            self.get_logger().error(
                f'The odometry filter stopped (exit {self.child.returncode}); '
                'starting it again')
            self.switch_to(self.mode, self.file)

    # ---- changing mode ---------------------------------------------------

    def on_odometry(self, message):
        pose = message.pose.pose
        q = pose.orientation
        yaw = math.atan2(
            2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose = (pose.position.x, pose.position.y, yaw)

    def on_request(self, message):
        try:
            mode = odom_modes.resolve(message.data)
        except ValueError as problem:
            self.get_logger().warn(str(problem))
            return
        if mode == self.mode and self.running():
            self.publish_state()
            return
        self.switch_to(mode, odom_modes.FILES[mode])

    def switch_to(self, mode, file):
        self.restore = self.pose
        self.restore_left = RESTORE_REPEAT if self.restore else 0
        self.stop()
        self.start(mode, file)
        if self.restore_timer is not None:
            self.restore_timer.cancel()
            self.restore_timer = None
        if self.restore_left and not self.error:
            self.restore_timer = self.create_timer(
                RESTORE_FIRST, self.send_restore)
            self.publish_state()

    def send_restore(self):
        """Give the new filter the pose the old one ended at."""
        x, y, yaw = self.restore
        message = PoseWithCovarianceStamped()
        message.header.frame_id = 'odom'
        message.header.stamp = self.get_clock().now().to_msg()
        message.pose.pose.position.x = x
        message.pose.pose.position.y = y
        message.pose.pose.orientation.z = math.sin(yaw / 2)
        message.pose.pose.orientation.w = math.cos(yaw / 2)
        for index in (0, 7, 35):
            message.pose.covariance[index] = 1e-9
        self.pose_pub.publish(message)
        self.restore_left -= 1
        self.restore_timer.cancel()
        self.restore_timer = None
        if self.restore_left > 0:
            self.restore_timer = self.create_timer(
                RESTORE_PERIOD, self.send_restore)
        else:
            self.publish_state()

    def publish_state(self):
        self.state_pub.publish(String(data=json.dumps({
            'mode': self.mode, 'file': self.file,
            'switching': self.restore_timer is not None,
            'running': self.running(), 'error': self.error,
        })))


def main(args=None):
    rclpy.init(args=args)
    node = OdomSelect()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.stop()
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
