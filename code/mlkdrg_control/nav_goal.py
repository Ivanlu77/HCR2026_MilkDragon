"""
Send the robot to a point in the saved map and report the outcome.

Usage, with the navigation stack already running::

    ros2 run mlkdrg_control nav_goal --ros-args -p waypoint:=kitchen
    ros2 run mlkdrg_control nav_goal --ros-args -p 'pose:=[1.5, -0.4, 90.0]'

``pose`` is ``[x, y, yaw_degrees]`` in the ``map`` frame. ``waypoint``
names an entry in the waypoint file of the active map set (see
``map_sets``; the debug console's map writes it), or in the packaged
``config/waypoints.yaml`` when that set has none.

Before sending anything the node waits for proof that RTAB-Map has
actually recognized where it is. A ``map -> base_link`` transform alone
is not proof: on startup RTAB-Map republishes the last correction saved
in the database, so the robot can look confidently localized while
standing somewhere else entirely. This node therefore also waits for a
nonzero ``loop_closure_id`` or ``proximity_detection_id`` on
RTAB-Map's ``/info``, which only appears when a live camera view has been
matched to a saved map node. Pass ``require_localization:=false`` to
skip the check when you know the pose is right.

Ctrl+C cancels the active goal rather than leaving the robot driving.
"""

import math
from pathlib import Path

from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped
from mlkdrg_control import map_sets
from nav2_msgs.action import NavigateToPose
import rclpy
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rtabmap_msgs.msg import Info
from tf2_ros import Buffer, TransformListener
import yaml


# Where RTAB-Map reports each camera frame it compared with the map. The
# node is named "rtabmap" but runs in the root namespace (its services
# are /rtabmap/..., its topics are not), so this is not /rtabmap/info:
# nothing is ever published there, and waiting on it never ends.
RTABMAP_INFO = '/info'


def waypoint_file(configured=''):
    """
    Return the waypoint file to read.

    ``configured`` (the ``waypoint_file`` parameter, which the launch
    files set from their ``map`` argument) wins when set. Then comes the
    active map set's file, and last the file packaged with this node.
    """
    if configured:
        return str(configured)
    chosen = map_sets.resolve()['waypoints']
    if Path(chosen).exists():
        return chosen
    return str(
        Path(get_package_share_directory('mlkdrg_control'))
        / 'config' / 'waypoints.yaml'
    )


def load_waypoint(path, name):
    """
    Return ``(x, y, yaw_degrees)`` for a named waypoint.

    :raises FileNotFoundError: if the waypoint file is missing.
    :raises KeyError: if the file has no entry with that name.
    :raises ValueError: if the entry is malformed.
    """
    document = yaml.safe_load(Path(path).read_text()) or {}
    waypoints = document.get('waypoints') or {}
    if name not in waypoints:
        known = ', '.join(sorted(waypoints)) or '(none defined)'
        raise KeyError(f'Unknown waypoint {name!r}; known: {known}')
    entry = waypoints[name]
    try:
        values = (
            float(entry['x']), float(entry['y']), float(entry['yaw_degrees'])
        )
    except (TypeError, KeyError) as exc:
        raise ValueError(
            f'Waypoint {name!r} needs x, y and yaw_degrees'
        ) from exc
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f'Waypoint {name!r} has non-finite values')
    return values


def make_goal_pose(x, y, yaw_degrees, frame, stamp):
    """Build a ``PoseStamped`` goal in the map frame."""
    yaw = math.radians(float(yaw_degrees))
    pose = PoseStamped()
    pose.header.frame_id = frame
    pose.header.stamp = stamp
    pose.pose.position.x = float(x)
    pose.pose.position.y = float(y)
    pose.pose.orientation.z = math.sin(yaw / 2.0)
    pose.pose.orientation.w = math.cos(yaw / 2.0)
    return pose


class NavGoal(Node):
    """Wait for localization, then drive to one goal pose."""

    def __init__(self):
        """Resolve the requested goal and start the action client."""
        super().__init__('nav_goal')
        self.declare_parameter('waypoint', '')
        self.declare_parameter('pose', [float('nan')] * 3)
        # Empty: see waypoint_file().
        self.declare_parameter('waypoint_file', '')
        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('require_localization', True)
        self.declare_parameter('localization_timeout_s', 60.0)
        self.declare_parameter('server_timeout_s', 30.0)

        name = str(self.get_parameter('waypoint').value)
        pose = [float(value) for value in self.get_parameter('pose').value]
        if name and all(math.isfinite(value) for value in pose):
            raise ValueError('Set either waypoint or pose, not both')
        if name:
            self.target = load_waypoint(
                waypoint_file(self.get_parameter('waypoint_file').value),
                name,
            )
            self.label = f'waypoint {name!r}'
        elif len(pose) == 3 and all(math.isfinite(value) for value in pose):
            self.target = tuple(pose)
            self.label = 'pose'
        else:
            raise ValueError(
                'Provide waypoint:=<name> or pose:=[x, y, yaw_degrees]'
            )

        self.map_frame = str(self.get_parameter('map_frame').value)
        self.base_frame = str(self.get_parameter('base_frame').value)
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.matched = False
        self.create_subscription(
            Info, RTABMAP_INFO, self._on_info, qos_profile_sensor_data
        )
        self.client = ActionClient(self, NavigateToPose, 'navigate_to_pose')

    def _on_info(self, message):
        """Record that RTAB-Map matched a live view to the saved map."""
        if message.loop_closure_id or message.proximity_detection_id:
            self.matched = True

    def wait_for_localization(self):
        """
        Block until the robot's map pose is trustworthy.

        :returns: ``True`` when localized, ``False`` on timeout.
        """
        if not bool(self.get_parameter('require_localization').value):
            self.get_logger().warn(
                'Skipping the localization check; the goal will be sent '
                'against whatever map pose is currently published'
            )
            return True

        timeout = float(self.get_parameter('localization_timeout_s').value)
        deadline = self.get_clock().now() + Duration(seconds=timeout)
        self.get_logger().info(
            'Waiting for RTAB-Map to recognize a saved place. Keep the '
            'camera aimed at an area that was surveyed during mapping.'
        )
        while rclpy.ok() and self.get_clock().now() < deadline:
            rclpy.spin_once(self, timeout_sec=0.2)
            transform_ready = self.buffer.can_transform(
                self.map_frame, self.base_frame, rclpy.time.Time()
            )
            if self.matched and transform_ready:
                self.get_logger().info('Localized in the saved map')
                return True
        self.get_logger().error(
            f'Not localized after {timeout:.0f} s. Move to a mapped, '
            'well-lit area, or extend the map with mapping.launch.py.'
        )
        return False

    def send(self):
        """Send the goal and block until it finishes. Returns a status."""
        timeout = float(self.get_parameter('server_timeout_s').value)
        if not self.client.wait_for_server(timeout_sec=timeout):
            self.get_logger().error(
                'navigate_to_pose action server is not available; is '
                'navigation.launch.py running and activated?'
            )
            return GoalStatus.STATUS_UNKNOWN

        x, y, yaw = self.target
        goal = NavigateToPose.Goal()
        goal.pose = make_goal_pose(
            x, y, yaw, self.map_frame, self.get_clock().now().to_msg()
        )
        self.get_logger().info(
            f'Navigating to {self.label}: x={x:.2f} y={y:.2f} '
            f'yaw={yaw:.1f} deg in {self.map_frame}'
        )

        send_future = self.client.send_goal_async(
            goal, feedback_callback=self._on_feedback
        )
        rclpy.spin_until_future_complete(self, send_future)
        handle = send_future.result()
        if handle is None or not handle.accepted:
            self.get_logger().error('Goal rejected by Nav2')
            return GoalStatus.STATUS_ABORTED

        result_future = handle.get_result_async()
        try:
            rclpy.spin_until_future_complete(self, result_future)
        except KeyboardInterrupt:
            # Leaving a goal active would keep the robot driving after
            # this process exits.
            self.get_logger().warn('Interrupted; cancelling the goal')
            rclpy.spin_until_future_complete(self, handle.cancel_goal_async())
            return GoalStatus.STATUS_CANCELED

        result = result_future.result()
        return GoalStatus.STATUS_UNKNOWN if result is None else result.status

    def _on_feedback(self, message):
        """Log the remaining distance as the robot drives."""
        feedback = message.feedback
        self.get_logger().info(
            f'{feedback.distance_remaining:.2f} m remaining, '
            f'{feedback.number_of_recoveries} recoveries',
            throttle_duration_sec=2.0,
        )


def main(args=None):
    """Run one navigation goal and exit with its outcome."""
    rclpy.init(args=args)
    node = None
    status = GoalStatus.STATUS_UNKNOWN
    try:
        node = NavGoal()
        if node.wait_for_localization():
            status = node.send()
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            if status == GoalStatus.STATUS_SUCCEEDED:
                node.get_logger().info('Goal reached')
            else:
                node.get_logger().error(f'Goal did not succeed ({status})')
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0 if status == GoalStatus.STATUS_SUCCEEDED else 1


if __name__ == '__main__':
    main()
