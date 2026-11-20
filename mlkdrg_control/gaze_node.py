"""
Gaze node: which table the user looks at while giving a command.

The robot has one OAK-D, and navigation owns it (the DepthAI ROS driver,
for RTAB-Map and the obstacle cloud). Gaze needs the camera to itself: it
crops the eyes from the full 4056x3040 sensor image on the camera, which
the driver's topics cannot give. Gaze is only needed while the robot
listens, and then the base stands still facing the user. So the camera
is lent to gaze for that time:

    /task/status LISTENING   ->  stop the driver (/oak/stop_camera)
                             ->  open the gaze session, robot heading from TF
    voice_node: /gaze/decide ->  the table looked at while the user spoke
    voice_node: /gaze/release
      (before it submits)    ->  close the session, start the driver
                                 (/oak/start_camera), wait for its images
    the task drives          ->  navigation has its camera back

If the state leaves LISTENING without a release (no command, a stop), the
node releases by itself.

The gaze program itself is ``gaze/gaze.py`` from the oakd-gaze project. It
runs as a child process with the Python that has DepthAI and MediaPipe
(``gaze_python``, normally the workspace venv), started once with
``--on-demand``: its models stay loaded, and it opens the camera only for
a session. Its page shows what it sees: http://127.0.0.1:8091 (``port``).

Interfaces:

* ``/gaze/decide`` (``xlerobot_interfaces/GazeDecision``): the table
  looked at most in a time window (see ``gaze_fusion.decide``).
* ``/gaze/release`` (``std_srvs/Trigger``): close the session and give
  the camera back to navigation; answers once its images arrive again.
* ``/gaze/state`` (``std_msgs/String``, JSON): the session and the gaze
  program's latest answer, for the console and for debugging.

The table ids and where they are come from ``gaze/field.json``, measured
with the robot at its home waypoint and home heading. ``home_yaw_deg`` is
the robot's yaw at that heading (default: the ``home`` waypoint's).
"""

from collections import deque
import json
import math
from pathlib import Path
import subprocess
import threading
import time
import urllib.error
import urllib.request

from mlkdrg_control import gaze_fusion
from mlkdrg_control.xvf_service import default_repo_dir
import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy, qos_profile_sensor_data, QoSProfile, ReliabilityPolicy,
)
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener
from xlerobot_interfaces.msg import TaskStatus
from xlerobot_interfaces.srv import GazeDecision

# Samples older than this are dropped (a session lasts one command).
KEEP_S = 120.0


class GazeNode(Node):
    """Lend the OAK-D to gaze while the robot listens."""

    def __init__(self):
        super().__init__('gaze_node')
        declare = self.declare_parameter
        declare('gaze_dir', str(default_repo_dir() / 'gaze'))
        declare('gaze_python', 'python3')
        # false: use a gaze.py --on-demand that is already running at port.
        declare('start_process', True)
        declare('host', '127.0.0.1')
        declare('port', 8091)
        declare('faces', 2)
        declare('fps', 30)
        declare('field_file', '')        # '': gaze/field.json
        # The DepthAI ROS driver's services and a topic it publishes.
        # A missing service means no driver runs: the camera is free.
        declare('camera_stop_service', '/oak/stop_camera')
        declare('camera_start_service', '/oak/start_camera')
        declare('camera_ready_topic', '/oak/rgb/camera_info')
        declare('camera_ready_timeout_s', 20.0)
        declare('session_timeout_s', 20.0)
        # Task states in which gaze runs.
        declare('session_states', ['LISTENING'])
        # Robot heading for the field model: the first frame of these
        # that TF has, relative to base_frame.
        declare('heading_frames', ['map', 'odom'])
        declare('base_frame', 'base_link')
        # Yaw (deg, map frame) at the heading field.json was measured at.
        # NaN: the home waypoint's yaw_degrees. The odom frame starts at
        # 0 where the robot was switched on, assumed the home heading.
        declare('home_yaw_deg', math.nan)
        declare('waypoint_file', '')
        declare('poll_hz', 10.0)

        self.group = ReentrantCallbackGroup()
        self.base_url = (f'http://{self.get_parameter("host").value}:'
                         f'{int(self.get_parameter("port").value)}')
        self.samples = deque()
        self.samples_lock = threading.Lock()
        self.session = 'idle'          # idle/acquiring/running/releasing/error
        self.session_started = 0.0
        self.wanted = False            # a session is wanted (LISTENING)
        self.driver_stopped = False    # we stopped the ROS camera driver
        self.camera_seen = threading.Event()
        self.op_lock = threading.Lock()  # one acquire or release at a time
        self.task_state = ''
        self.last_pose = {}
        self.process = None
        self.stopping = False

        field = self._field_path()
        try:
            camera = json.loads(field.read_text())['camera']
            self.home_facing = float(camera.get('facing_deg', 180.0))
        except (OSError, ValueError, KeyError) as problem:
            self.get_logger().warning(f'{field}: {problem}; home facing 180')
            self.home_facing = 180.0

        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.stop_client = self.create_client(
            Trigger, str(self.get_parameter('camera_stop_service').value),
            callback_group=self.group)
        self.start_client = self.create_client(
            Trigger, str(self.get_parameter('camera_start_service').value),
            callback_group=self.group)
        self.create_subscription(
            CameraInfo, str(self.get_parameter('camera_ready_topic').value),
            lambda _message: self.camera_seen.set(),
            qos_profile_sensor_data, callback_group=self.group)
        self.create_subscription(
            TaskStatus, '/task/status', self._on_status,
            QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL),
            callback_group=self.group)
        self.state_pub = self.create_publisher(String, '/gaze/state', 10)
        self.create_service(GazeDecision, '/gaze/decide', self._on_decide,
                            callback_group=self.group)
        self.create_service(Trigger, '/gaze/release', self._on_release,
                            callback_group=self.group)

        if bool(self.get_parameter('start_process').value):
            self._start_process()
        threading.Thread(target=self._poll_loop, daemon=True).start()
        self.get_logger().info(
            f'Gaze ready; page {self.base_url}, runs while the task state '
            f'is {list(self.get_parameter("session_states").value)}')

    # ---- the gaze program --------------------------------------------

    def _field_path(self):
        configured = str(self.get_parameter('field_file').value)
        return (Path(configured) if configured
                else Path(str(self.get_parameter('gaze_dir').value))
                / 'field.json')

    def _start_process(self):
        gaze_dir = Path(str(self.get_parameter('gaze_dir').value))
        command = [
            str(self.get_parameter('gaze_python').value), 'gaze.py',
            '--on-demand',
            '--host', str(self.get_parameter('host').value),
            '--port', str(int(self.get_parameter('port').value)),
            '--faces', str(int(self.get_parameter('faces').value)),
            '--fps', str(int(self.get_parameter('fps').value)),
            '--field', str(self._field_path()),
        ]
        if not (gaze_dir / 'gaze.py').exists():
            self.get_logger().error(f'gaze.py not found in {gaze_dir}')
            return
        if not (gaze_dir / 'models' / 'face_landmarker.task').exists():
            self.get_logger().error(
                f'Gaze models missing: run {command[0]} '
                f'{gaze_dir / "download_models.py"}')
        self.get_logger().info('Starting ' + ' '.join(command))
        self.process = subprocess.Popen(command, cwd=str(gaze_dir))

    def _http(self, path, body=None, timeout=1.0):
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(
            self.base_url + path, data=data,
            method='GET' if body is None else 'POST')
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            return json.loads(reply.read() or b'{}')

    def _poll_loop(self):
        """Read /pose, keep one sample per new frame, publish the state."""
        period = 1.0 / max(float(self.get_parameter('poll_hz').value), 1.0)
        last_frame = None
        restart_at = None
        while rclpy.ok() and not self.stopping:
            time.sleep(period)
            if self.process is not None and self.process.poll() is not None:
                # Say so: the console shows it instead of "starting".
                self._publish_state({}, problem=(
                    f'gaze.py exited ({self.process.returncode})'))
                if restart_at is None:
                    self.get_logger().error(
                        f'gaze.py exited ({self.process.returncode}); '
                        'restarting in 5 s')
                    restart_at = time.monotonic() + 5.0
                elif time.monotonic() > restart_at:
                    restart_at = None
                    self._start_process()
                continue
            try:
                pose = self._http('/pose', timeout=0.5)
            except (OSError, ValueError):
                continue    # still starting
            self.last_pose = pose
            target = pose.get('target') or {}
            if (pose.get('session') == 'running'
                    and pose.get('frame') != last_frame):
                last_frame = pose.get('frame')
                with self.samples_lock:
                    self.samples.append({
                        'time': float(pose.get('time') or time.time()),
                        'table': target.get('table'),
                        'via_robot': bool(target.get('via_robot')),
                        'source': target.get('source'),
                    })
                    while (self.samples
                           and self.samples[0]['time'] < time.time() - KEEP_S):
                        self.samples.popleft()
            self._publish_state(pose)

    def _publish_state(self, pose, problem=''):
        """Publish /gaze/state; ``problem`` when gaze.py is not running."""
        target = pose.get('target') or {}
        self.state_pub.publish(String(data=json.dumps({
            'session': self.session,
            'gaze_session': pose.get('session'),
            'table': target.get('table'),
            'source': target.get('source'),
            'via_robot': target.get('via_robot'),
            'person': pose.get('person'),
            'robot': pose.get('robot'),
            'fps': pose.get('fps'),
            'page': self.base_url,
            'problem': problem,
        })))

    # ---- lending the camera ------------------------------------------

    def _on_status(self, message):
        self.task_state = message.state
        states = list(self.get_parameter('session_states').value)
        wanted = message.state in states
        if wanted == self.wanted:
            return
        self.wanted = wanted
        target = self._acquire if wanted else self._release
        threading.Thread(target=target, daemon=True).start()

    def _trigger(self, client, timeout):
        """Call a Trigger service; None if it is not there."""
        if not client.wait_for_service(timeout_sec=1.0):
            return None
        done = threading.Event()
        future = client.call_async(Trigger.Request())
        future.add_done_callback(lambda _future: done.set())
        if not done.wait(timeout):
            return False
        result = future.result()
        if not result.success:
            self.get_logger().warning(
                f'{client.srv_name}: {result.message}')
        return result.success

    def _robot_facing(self):
        """Return the facing for the field model, or None if unknown."""
        for frame in self.get_parameter('heading_frames').value:
            try:
                transform = self.tf.lookup_transform(
                    frame, str(self.get_parameter('base_frame').value),
                    Time())
            except TransformException:
                continue
            q = transform.transform.rotation
            yaw = math.degrees(math.atan2(
                2.0 * (q.w * q.z + q.x * q.y),
                1.0 - 2.0 * (q.y * q.y + q.z * q.z)))
            home = 0.0
            if frame == 'map':
                home = float(self.get_parameter('home_yaw_deg').value)
                if not math.isfinite(home):
                    # Here, not at the top: it brings in Nav2's messages.
                    from mlkdrg_control.nav_goal import (
                        load_waypoint, waypoint_file,
                    )
                    try:
                        home = load_waypoint(waypoint_file(str(
                            self.get_parameter('waypoint_file').value)),
                            'home')[2]
                    except (OSError, KeyError, ValueError) as problem:
                        self.get_logger().warning(
                            f'No home heading ({problem}); using 0')
                        home = 0.0
            facing = gaze_fusion.facing_from_yaw(yaw, home, self.home_facing)
            self.get_logger().info(
                f'Robot heading {yaw:+.0f} deg in {frame} (home {home:+.0f})'
                f': facing {facing:.0f} deg in the gaze field')
            return facing
        self.get_logger().warning(
            'No robot heading from TF: gaze assumes the home heading')
        return None

    def _acquire(self):
        with self.op_lock:
            if not self.wanted or self.session == 'running':
                return
            self.session = 'acquiring'
            started = time.monotonic()
            stopped = self._trigger(self.stop_client, 10.0)
            if stopped is None:
                self.get_logger().info(
                    'No camera driver running: the camera is free')
            elif stopped:
                self.driver_stopped = True
            else:
                self.get_logger().error(
                    'The camera driver did not stop: gaze may not get the '
                    'camera')
            facing = self._robot_facing()
            with self.samples_lock:
                self.samples.clear()
            self.session_started = time.time()
            body = {'active': True}
            if facing is not None:
                body['facing_deg'] = facing
            try:
                self._http('/session', body)
            except (OSError, ValueError) as problem:
                self.get_logger().error(f'gaze.py unreachable: {problem}')
                self.session = 'error'
                return
            if self._wait_session(('running', 'error')) == 'running':
                self.session = 'running'
                self.get_logger().info(
                    f'Gaze is watching ({time.monotonic() - started:.1f} s '
                    'to get the camera)')
            else:
                self.session = 'error'
                self.get_logger().error(
                    f'Gaze could not open the camera: '
                    f'{self.last_pose.get("error")}')
        if not self.wanted:     # the listening ended while we started
            self._release()

    def _wait_session(self, states):
        deadline = time.monotonic() + float(
            self.get_parameter('session_timeout_s').value)
        while time.monotonic() < deadline:
            try:
                state = self._http('/pose', timeout=0.5).get('session')
            except (OSError, ValueError):
                state = None
            if state in states:
                return state
            time.sleep(0.1)
        return None

    def _release(self):
        """Close the session and give the camera back. Returns a message."""
        with self.op_lock:
            if self.session == 'idle' and not self.driver_stopped:
                return True, 'camera already with navigation'
            self.session = 'releasing'
            try:
                self._http('/session', {'active': False})
                self._wait_session(('idle', 'error'))
            except (OSError, ValueError) as problem:
                self.get_logger().warning(f'gaze.py unreachable: {problem}')
            self.session = 'idle'
            if not self.driver_stopped:
                return True, 'camera released (no driver to restart)'
            self.camera_seen.clear()
            started = self._trigger(self.start_client, 15.0)
            self.driver_stopped = False
            if not started:
                self.get_logger().error('The camera driver did not start')
                return False, 'camera driver did not start'
            timeout = float(
                self.get_parameter('camera_ready_timeout_s').value)
            if not self.camera_seen.wait(timeout):
                self.get_logger().error(
                    f'No camera images {timeout:.0f} s after the restart')
                return False, 'no camera images after the restart'
            self.get_logger().info('Camera back with navigation')
            return True, 'camera back with navigation'

    # ---- services ----------------------------------------------------

    def _on_decide(self, request, response):
        start = request.start_time or self.session_started or None
        end = request.end_time or None
        deadline = time.monotonic() + max(float(request.wait_s), 0.0)
        while True:
            with self.samples_lock:
                samples = list(self.samples)
            if self.session != 'running' and not request.start_time:
                # No window given and no session: the frames left over
                # are from an earlier command.
                samples = []
            result = gaze_fusion.decide(samples, start, end)
            if result['found'] or time.monotonic() >= deadline \
                    or self.session != 'running':
                break
            end = None      # the user is likely still looking: take later
            time.sleep(0.1)
        response.found = result['found']
        response.table = result['table']
        response.share = float(result['share'])
        response.frames = int(result['frames'])
        response.via_robot = result['via_robot']
        response.session = self.session
        response.error = result['error']
        if not result['found'] and self.session != 'running':
            response.error = 'NOT_RUNNING'
        self.get_logger().info(
            f'Gaze decision: {result["table"] or "none"} '
            f'(share {result["share"]:.0%} of {result["frames"]} frames'
            f'{", via the robot" if result["via_robot"] else ""}'
            f'{", " + response.error if response.error else ""})')
        return response

    def _on_release(self, _request, response):
        self.wanted = False
        response.success, response.message = self._release()
        return response

    def shutdown(self):
        """Stop the gaze program; its exit closes the camera."""
        self.stopping = True
        if self.driver_stopped:
            # ROS is shutting down: nothing would answer a restart.
            self.get_logger().warning(
                'Stopping with the camera driver stopped by gaze')
        try:
            self._http('/session', {'active': False}, timeout=0.5)
        except (OSError, ValueError):
            pass
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(5.0)
            except subprocess.TimeoutExpired:
                self.process.kill()


def main(args=None):
    """Run the gaze node."""
    rclpy.init(args=args)
    node = GazeNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            node.shutdown()
        except Exception:  # noqa: B902 - ROS may already be down
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
