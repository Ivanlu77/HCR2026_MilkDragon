"""
Navigation action server: ``/navigation/move_to`` (``MoveTo.action``).

Four kinds of goal, chosen by ``target_type``:

``TURN``
    Turn in place by ``yaw_degrees`` (counter-clockwise positive), closed
    loop on the heading. Needs only the base (``base.launch.py``): no map
    and no Nav2. Heading is the wheel encoders, corrected by the compass
    that ``turn_heading`` names while it is publishing; see
    ``base_turn.HeadingEstimator``:

    * ``wheel``: the wheel encoders alone.
    * ``phone``: corrected by the phone compass (``phone_compass``,
      ``/phone/imu``).
    * ``bno``: corrected by the BNO08x board (``esp32_imu``,
      ``/bno/imu``).

    ``turn_heading`` may be changed at run time (the debug console does),
    but not while a goal runs.

``BACK``
    Drive straight back ``x`` metres (positive), measured on
    ``back_odom_topic`` (the EKF's position: the floor mouse), at
    ``back_speed`` m/s. Used after the arm has worked: the
    base then stands right at the object, and Nav2 would see it as an
    obstacle ahead and refuse to start. Needs only the base; it is not
    simulated by ``simulate_navigation``, like ``TURN``.

``WAYPOINT`` / ``POSE``
    Drive to a named waypoint or a map pose with Nav2's
    ``navigate_to_pose``, after RTAB-Map has confirmed where the robot
    is. Needs ``navigation.launch.py``. Nav2 stops within its yaw goal
    tolerance (about 11 degrees), so afterwards the heading is measured
    in the map and, when it is off by more than
    ``final_heading_tolerance_deg``, corrected with a ``TURN``-style
    measured turn: the base ends facing the waypoint's own heading.
    With ``simulate_navigation:=true``
    these goals succeed after a delay without moving, for testing task
    flows before the map and waypoints exist.

Cancelling a goal stops the base. One goal runs at a time; a new goal is
rejected while another is running.

Asleep while the arm works (``/navigation/enable`` false, from
``quiet_mode``): no turn timer and no odometry, IMU or RTAB-Map callbacks,
which take about a third of a core here. A goal wakes it by itself and
waits for fresh wheel odometry first.

Everything runs in one thread. The goal callback is a coroutine that
waits with ``await``, so sensor messages and cancel requests are handled
while a goal is in progress; all callbacks share one reentrant group for
that reason.
"""

import math
import time

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import Twist
from mlkdrg_control import base_turn
from mlkdrg_control.async_util import sleep
from mlkdrg_control.nav_goal import (
    load_waypoint,
    make_goal_pose,
    RTABMAP_INFO,
    waypoint_file,
)
from mlkdrg_control.quiet_mode import NAV_ENABLE_TOPIC
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import SetParametersResult
import rclpy
from rclpy.action import ActionClient, ActionServer
from rclpy.action import CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rclpy.task import Future
from rclpy.time import Time
from rtabmap_msgs.msg import Info
from sensor_msgs.msg import Imu
from std_msgs.msg import Bool
from tf2_ros import Buffer, TransformListener
from xlerobot_interfaces.action import MoveTo


def yaw_of(orientation):
    """Return the yaw of a quaternion that rotates about +z."""
    return 2.0 * math.atan2(orientation.z, orientation.w)


def heading_error(goal_degrees, yaw_radians):
    """Return the turn (degrees, -180..180) from ``yaw`` to the goal."""
    error = math.radians(goal_degrees) - yaw_radians
    return math.degrees(math.atan2(math.sin(error), math.cos(error)))


def stamp_seconds(stamp):
    """Return a message stamp as float seconds."""
    return stamp.sec + stamp.nanosec * 1e-9


# turn_heading -> how the log names it.
TURN_HEADINGS = {
    'wheel': 'wheel encoders',
    'phone': 'wheels + phone compass',
    'bno': 'wheels + BNO08x compass',
}


class GoalError(Exception):
    """A goal ended without success; the message is the error code."""


class MoveToServer(Node):
    """Serve MoveTo goals with in-place turns and Nav2."""

    def __init__(self):
        super().__init__('move_to_server')
        declare = self.declare_parameter
        # Empty: the active map set's file. See nav_goal.waypoint_file.
        declare('waypoint_file', '')
        declare('map_frame', 'map')
        declare('base_frame', 'base_link')
        declare('require_localization', True)
        declare('localization_timeout_s', 60.0)
        declare('server_timeout_s', 30.0)
        declare('nav_timeout_s', 180.0)
        declare('simulate_navigation', False)
        declare('simulated_navigation_s', 3.0)
        # Turning.
        declare('cmd_vel_topic', '/cmd_vel')
        declare('wheel_odom_topic', '/wheel/odom')
        declare('compass_topic', '/phone/imu')
        declare('bno_topic', '/bno/imu')
        # Which compass corrects the wheel heading in turns: wheel (none),
        # phone or bno. use_compass:=false is the old way to say wheel.
        declare('turn_heading', 'bno')
        declare('use_compass', True)
        declare('turn_max_rate', base_turn.MAX_RATE)
        declare('turn_min_rate', base_turn.MIN_RATE)
        declare('turn_gain', base_turn.GAIN)
        declare('turn_tolerance_deg', math.degrees(base_turn.TOLERANCE))
        declare('control_rate_hz', 50.0)
        declare('odom_timeout_s', 0.5)
        # After Nav2: turn to the goal's heading if off by more than this
        # (degrees, measured in the map). 0 switches the correction off.
        declare('final_heading_tolerance_deg', 2.0)
        declare('back_speed', 0.1)          # m/s, BACK goals
        declare('back_max_m', 1.0)          # longer BACK goals are refused
        declare('back_odom_topic', '/odometry/filtered')

        self.map_frame = str(self.get_parameter('map_frame').value)
        self.base_frame = str(self.get_parameter('base_frame').value)
        self.group = ReentrantCallbackGroup()
        self.busy = False
        self.turn = None      # the turn in progress, run by _turn_tick
        self.estimator = base_turn.HeadingEstimator()
        self.matched = False
        self.position = None   # (received at, x, y) from back_odom_topic
        heading = str(self.get_parameter('turn_heading').value)
        if heading not in TURN_HEADINGS:
            raise ValueError(
                f"turn_heading must be one of {', '.join(TURN_HEADINGS)}")
        if not bool(self.get_parameter('use_compass').value):
            heading = 'wheel'
            self.set_parameters([Parameter(
                'turn_heading', Parameter.Type.STRING, heading)])
        self.turn_heading = heading
        self.add_on_set_parameters_callback(self._on_parameters)

        self.cmd_pub = self.create_publisher(
            Twist, str(self.get_parameter('cmd_vel_topic').value), 10
        )
        self.awake = True
        self.woke_at = None      # a goal woke it: wait for fresh odometry
        self.inputs = []
        self._subscribe()
        self.create_subscription(
            Bool, NAV_ENABLE_TOPIC,
            lambda message: self._set_awake(bool(message.data)), 10,
            callback_group=self.group,
        )
        self.buffer = Buffer()
        # Its own thread: the listener's callbacks would otherwise wait
        # for a goal in progress.
        self.listener = TransformListener(
            self.buffer, self, spin_thread=True
        )
        self.nav_client = ActionClient(
            self, NavigateToPose, 'navigate_to_pose',
            callback_group=self.group,
        )
        self.server = ActionServer(
            self, MoveTo, '/navigation/move_to',
            execute_callback=self._execute,
            goal_callback=self._on_goal,
            cancel_callback=lambda _goal: CancelResponse.ACCEPT,
            callback_group=self.group,
        )
        self.tick_timer = self.create_timer(
            1.0 / float(self.get_parameter('control_rate_hz').value),
            self._turn_tick, callback_group=self.group,
        )
        self.get_logger().info(
            'MoveTo server ready on /navigation/move_to; turn heading: '
            + TURN_HEADINGS[self.turn_heading]
        )

    def _on_parameters(self, parameters):
        for parameter in parameters:
            if parameter.name != 'turn_heading':
                continue
            value = str(parameter.value)
            if value not in TURN_HEADINGS:
                return SetParametersResult(
                    successful=False,
                    reason='turn_heading must be one of '
                           f"{', '.join(TURN_HEADINGS)}",
                )
            if value == self.turn_heading:
                continue
            if self.busy:
                return SetParametersResult(
                    successful=False,
                    reason='a goal is running; change it when idle',
                )
            # The new compass's first reading sets the offset outright.
            self.estimator.forget_compass()
            self.turn_heading = value
            self.get_logger().info(
                f'Turn heading: {TURN_HEADINGS[value]}')
        return SetParametersResult(successful=True)

    # ---- sensors -----------------------------------------------------

    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    # ---- asleep and awake ------------------------------------------------

    def _subscribe(self):
        """Subscribe to odometry, both compasses and RTAB-Map's info."""
        sub = self.create_subscription
        self.inputs = [
            sub(Odometry, str(self.get_parameter('wheel_odom_topic').value),
                self._on_wheel_odom, 50, callback_group=self.group),
            sub(Odometry, str(self.get_parameter('back_odom_topic').value),
                self._on_position, 50, callback_group=self.group),
            sub(Info, RTABMAP_INFO, self._on_info, qos_profile_sensor_data,
                callback_group=self.group),
        ]
        # Both compasses, so that either can be chosen at run time; only
        # the chosen one is used.
        for source, topic in (('phone', 'compass_topic'),
                              ('bno', 'bno_topic')):
            self.inputs.append(sub(
                Imu, str(self.get_parameter(topic).value),
                lambda message, source=source:
                self._on_compass(message, source),
                50, callback_group=self.group))

    def _set_awake(self, awake):
        """Wake (subscribe, timer on) or sleep (neither); not in a goal."""
        if awake == self.awake or (not awake and self.busy):
            return
        self.awake = awake
        if awake:
            self._subscribe()
            self.tick_timer.reset()
            self.get_logger().info('Awake')
        else:
            for subscription in self.inputs:
                self.destroy_subscription(subscription)
            self.inputs = []
            self.tick_timer.cancel()
            self.get_logger().info('Asleep while the arm works')

    def _on_position(self, message):
        position = message.pose.pose.position
        self.position = (self._now(), position.x, position.y)

    def _on_wheel_odom(self, message):
        self.estimator.add_wheel(
            stamp_seconds(message.header.stamp),
            yaw_of(message.pose.pose.orientation),
        )

    def _on_compass(self, message, source):
        if source != self.turn_heading:
            return
        self.estimator.add_compass(
            stamp_seconds(message.header.stamp),
            yaw_of(message.orientation), self._now(),
        )

    def _on_info(self, message):
        if message.loop_closure_id or message.proximity_detection_id:
            self.matched = True

    # ---- goals -------------------------------------------------------

    def _on_goal(self, _request):
        if self.busy:
            self.get_logger().warn('Rejecting a goal: one is running')
            return GoalResponse.REJECT
        if not self.awake:
            self.get_logger().warn('A goal while asleep: waking')
            self._set_awake(True)
            self.woke_at = time.monotonic()
        self.busy = True
        return GoalResponse.ACCEPT

    def _sleep(self, seconds):
        return sleep(self, seconds, self.group)

    async def _execute(self, handle):
        goal = handle.request
        result = MoveTo.Result()
        label = f'{goal.target_type} [{goal.command_id}]'
        try:
            if self.woke_at is not None:
                await self._fresh_odometry()
            if goal.target_type == 'TURN':
                result.turned_degrees = await self._turn(
                    handle, goal.yaw_degrees, goal.timeout_s)
            elif goal.target_type == 'BACK':
                await self._back_off(handle, goal.x, goal.timeout_s)
            elif goal.target_type in ('WAYPOINT', 'POSE'):
                await self._navigate(handle)
            else:
                raise GoalError('INVALID_TARGET')
            result.success = True
        except GoalError as failure:
            result.error = str(failure)
            turned = getattr(failure, 'turned_degrees', 0.0)
            result.turned_degrees = turned
        except Exception as failure:  # noqa: B902
            self.get_logger().error(f'{label} crashed: {failure!r}')
            result.error = 'INTERNAL_ERROR'
        finally:
            self.turn = None
            self._stop_base()
            self.busy = False

        if result.success:
            self.get_logger().info(f'{label} succeeded')
            handle.succeed()
        elif result.error == 'CANCELED' and handle.is_cancel_requested:
            self.get_logger().warn(f'{label} canceled')
            handle.canceled()
        else:
            self.get_logger().error(f'{label} failed: {result.error}')
            handle.abort()
        return result

    async def _fresh_odometry(self, wait_s=2.0):
        """After waking: wait for wheel odometry newer than the wake."""
        woke, self.woke_at = self.woke_at, None
        limit = float(self.get_parameter('odom_timeout_s').value)
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            age = self.estimator.wheel_age(self._now())
            if (age is not None and age <= limit
                    and time.monotonic() - woke >= age):
                return
            await self._sleep(0.05)

    def _stop_base(self):
        # omni_drive also stops by itself 0.5 s after the last command.
        for _ in range(3):
            self.cmd_pub.publish(Twist())

    # ---- turning -----------------------------------------------------

    async def _turn(self, handle, degrees, timeout_s=0.0):
        """Turn in place by ``degrees``; return the measured turn."""
        if not math.isfinite(degrees):
            raise GoalError('INVALID_TARGET')
        param = self.get_parameter
        max_rate = float(param('turn_max_rate').value)
        odom_timeout = float(param('odom_timeout_s').value)
        target = math.radians(degrees)
        timeout = timeout_s if timeout_s > 0 else (
            base_turn.turn_timeout(target, max_rate)
        )

        # Wait briefly for the first wheel reading.
        deadline = time.monotonic() + 2.0
        while True:
            heading = self.estimator.heading()
            age = self.estimator.wheel_age(self._now())
            if heading is not None and age <= odom_timeout:
                break
            if time.monotonic() > deadline:
                raise GoalError('NO_ODOMETRY')
            await self._sleep(0.05)

        source = self.estimator.source(self._now())
        if self.turn_heading != 'wheel':
            source = (f'{self.turn_heading} compass + wheels'
                      if source != 'wheels' else
                      f'wheels ({self.turn_heading} compass silent)')
        self.get_logger().info(
            f'Turning {degrees:+.1f} deg, heading from {source}'
        )
        progress = base_turn.TurnProgress(heading, target)
        done = Future(executor=self.executor)
        self.turn = {
            'handle': handle,
            'progress': progress,
            'epoch': self.estimator.epoch,
            'deadline': time.monotonic() + timeout,
            'max_rate': max_rate,
            'min_rate': float(param('turn_min_rate').value),
            'gain': float(param('turn_gain').value),
            'tolerance': math.radians(
                float(param('turn_tolerance_deg').value)
            ),
            'odom_timeout': odom_timeout,
            'ticks': 0,
            'done': done,
        }
        failure = await done   # _turn_tick drives the turn from here
        epoch = self.turn['epoch']
        self.turn = None

        self._stop_base()
        # Let the base settle so the reported turn includes its run-on.
        await self._sleep(0.2)
        if self.estimator.epoch == epoch:
            progress.update(self.estimator.heading())
        turned = math.degrees(progress.turned)
        self.get_logger().info(
            f'Turned {turned:+.1f} of {degrees:+.1f} deg'
        )
        if failure:
            problem = GoalError(failure)
            problem.turned_degrees = turned
            raise problem
        return turned

    def _turn_tick(self):
        """Advance the turn in progress by one control step."""
        turn = self.turn
        if turn is None or turn['done'].done():
            return
        heading = self.estimator.heading()
        if self.estimator.epoch != turn['epoch']:
            # The compass appeared or came back: the heading jumped to
            # its reference. That is not rotation.
            turn['epoch'] = self.estimator.epoch
            turn['progress'].rebase(heading)
        error = turn['progress'].update(heading)
        if abs(error) <= turn['tolerance']:
            failure = ''
        elif turn['handle'].is_cancel_requested:
            failure = 'CANCELED'
        elif self.estimator.wheel_age(self._now()) > turn['odom_timeout']:
            failure = 'NO_ODOMETRY'
        elif time.monotonic() > turn['deadline']:
            failure = 'TIMEOUT'
        else:
            failure = None
        if failure is not None:
            self.cmd_pub.publish(Twist())
            turn['done'].set_result(failure)
            return
        command = Twist()
        command.angular.z = base_turn.turn_rate(
            error, turn['gain'], turn['max_rate'], turn['min_rate']
        )
        self.cmd_pub.publish(command)
        turn['ticks'] += 1
        if turn['ticks'] % 10 == 0:
            turn['handle'].publish_feedback(MoveTo.Feedback(
                stage='TURNING',
                angle_remaining_degrees=math.degrees(error),
            ))

    # ---- backing off -------------------------------------------------

    async def _back_off(self, handle, distance, timeout_s=0.0):
        """Drive straight back ``distance`` metres on back_odom_topic."""
        param = self.get_parameter
        if (not math.isfinite(distance) or distance <= 0
                or distance > float(param('back_max_m').value)):
            raise GoalError('INVALID_TARGET')
        speed = abs(float(param('back_speed').value))
        if speed <= 0:
            raise GoalError('INVALID_TARGET')
        odom_timeout = float(param('odom_timeout_s').value)
        period = 1.0 / float(param('control_rate_hz').value)
        timeout = timeout_s if timeout_s > 0 else 3.0 * distance / speed + 3.0

        def position():
            if self.position is None:
                return None
            received, x, y = self.position
            if self._now() - received > odom_timeout:
                return None
            return x, y

        deadline = time.monotonic() + 2.0
        start = position()
        while start is None:
            if time.monotonic() > deadline:
                raise GoalError('NO_ODOMETRY')
            await self._sleep(0.05)
            start = position()

        self.get_logger().info(
            f'Backing off {distance:.2f} m at {speed:.2f} m/s')
        feedback = MoveTo.Feedback(stage='MOVING')
        deadline = time.monotonic() + timeout
        command = Twist()
        command.linear.x = -speed
        travelled = 0.0
        ticks = 0
        while True:
            now = position()
            if now is None:
                failure = 'NO_ODOMETRY'
            else:
                travelled = math.hypot(now[0] - start[0], now[1] - start[1])
                failure = None
            if failure is None and travelled >= distance:
                break
            if handle.is_cancel_requested:
                failure = 'CANCELED'
            elif failure is None and time.monotonic() > deadline:
                failure = 'TIMEOUT'
            if failure:
                self._stop_base()
                self.get_logger().info(
                    f'Backed off {travelled:.2f} of {distance:.2f} m')
                raise GoalError(failure)
            self.cmd_pub.publish(command)
            ticks += 1
            if ticks % 10 == 0:
                feedback.distance_remaining_m = float(distance - travelled)
                handle.publish_feedback(feedback)
            await self._sleep(period)
        self._stop_base()
        self.get_logger().info(f'Backed off {travelled:.2f} m')

    # ---- navigation --------------------------------------------------

    def _target_pose(self, goal):
        if goal.target_type == 'WAYPOINT':
            if not goal.waypoint:
                raise GoalError('INVALID_TARGET')
            # Looked up for every goal: the debug console may have
            # created or changed the file since the last one.
            path = waypoint_file(self.get_parameter('waypoint_file').value)
            try:
                return load_waypoint(path, goal.waypoint)
            except (OSError, KeyError, ValueError) as problem:
                self.get_logger().error(str(problem))
                raise GoalError('UNKNOWN_WAYPOINT') from problem
        pose = (goal.x, goal.y, goal.yaw_degrees)
        if not all(math.isfinite(value) for value in pose):
            raise GoalError('INVALID_TARGET')
        return pose

    async def _wait(self, handle, seconds):
        """Pause, but raise as soon as the goal is cancelled."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if handle.is_cancel_requested:
                raise GoalError('CANCELED')
            await self._sleep(0.05)

    async def _navigate(self, handle):
        goal = handle.request
        param = self.get_parameter
        timeout = goal.timeout_s if goal.timeout_s > 0 else (
            float(param('nav_timeout_s').value)
        )
        deadline = time.monotonic() + timeout
        feedback = MoveTo.Feedback()

        if bool(param('simulate_navigation').value):
            # No map or waypoints are needed to rehearse a task flow.
            target = goal.waypoint or f'({goal.x:.2f}, {goal.y:.2f})'
            self.get_logger().warn(
                f'SIMULATED navigation to {target}: not moving'
            )
            feedback.stage = 'MOVING'
            handle.publish_feedback(feedback)
            await self._wait(
                handle, float(param('simulated_navigation_s').value)
            )
            return

        x, y, yaw = self._target_pose(goal)
        if bool(param('require_localization').value):
            feedback.stage = 'LOCALIZING'
            handle.publish_feedback(feedback)
            limit = min(deadline, time.monotonic() + float(
                param('localization_timeout_s').value
            ))
            while not (self.matched and self.buffer.can_transform(
                    self.map_frame, self.base_frame, Time())):
                if time.monotonic() > limit:
                    raise GoalError('NOT_LOCALIZED')
                await self._wait(handle, 0.2)

        limit = time.monotonic() + float(param('server_timeout_s').value)
        while not self.nav_client.server_is_ready():
            if time.monotonic() > min(limit, deadline):
                raise GoalError('NAV_UNAVAILABLE')
            await self._wait(handle, 0.2)

        nav_goal = NavigateToPose.Goal()
        nav_goal.pose = make_goal_pose(
            x, y, yaw, self.map_frame, self.get_clock().now().to_msg()
        )
        feedback.stage = 'MOVING'

        def on_feedback(message):
            feedback.distance_remaining_m = (
                message.feedback.distance_remaining
            )
            feedback.number_of_recoveries = (
                message.feedback.number_of_recoveries
            )
            handle.publish_feedback(feedback)

        send_future = self.nav_client.send_goal_async(
            nav_goal, feedback_callback=on_feedback
        )
        limit = time.monotonic() + 10.0
        while not send_future.done():
            if time.monotonic() > limit:
                raise GoalError('NAV_UNAVAILABLE')
            await self._sleep(0.05)
        nav_handle = send_future.result()
        if nav_handle is None or not nav_handle.accepted:
            raise GoalError('REJECTED')

        result_future = nav_handle.get_result_async()
        stop_reason = None
        while not result_future.done():
            if stop_reason is None:
                if handle.is_cancel_requested:
                    stop_reason = 'CANCELED'
                elif time.monotonic() > deadline:
                    stop_reason = 'TIMEOUT'
                if stop_reason:
                    nav_handle.cancel_goal_async()
                    # Nav2 should confirm within a few seconds.
                    deadline = time.monotonic() + 5.0
            elif time.monotonic() > deadline:
                break
            await self._sleep(0.05)
        if stop_reason:
            raise GoalError(stop_reason)
        status = result_future.result().status
        if status == GoalStatus.STATUS_CANCELED:
            raise GoalError('CANCELED')
        if status != GoalStatus.STATUS_SUCCEEDED:
            raise GoalError('ABORTED')
        await self._face(handle, yaw, feedback)

    def _map_yaw(self):
        """Return the base's heading in the map (radians), or None."""
        try:
            transform = self.buffer.lookup_transform(
                self.map_frame, self.base_frame, Time())
        except Exception:  # noqa: B902  no transform yet
            return None
        return yaw_of(transform.transform.rotation)

    async def _face(self, handle, yaw_degrees, feedback):
        """Turn to the goal's heading if Nav2 stopped short of it."""
        tolerance = float(
            self.get_parameter('final_heading_tolerance_deg').value)
        if tolerance <= 0:
            return
        await self._wait(handle, 0.3)   # let the base come to rest
        now = self._map_yaw()
        if now is None:
            self.get_logger().warn(
                'No map heading after Nav2; heading not corrected')
            return
        error = heading_error(yaw_degrees, now)
        if abs(error) <= tolerance:
            return
        self.get_logger().info(
            f'Facing the goal heading: {error:+.1f} deg off after Nav2')
        feedback.stage = 'TURNING'
        handle.publish_feedback(feedback)
        await self._turn(handle, error)


def main(args=None):
    """Run the MoveTo action server."""
    rclpy.init(args=args)
    node = MoveToServer()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
