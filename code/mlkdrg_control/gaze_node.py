"""
Gaze node: which region the user looks at while giving a command.

Gaze needs an OAK-D to itself: it crops the eyes from the full 4056x3040
sensor image on the camera, which the driver's topics cannot give. The
robot has two OAK-Ds (``oak_devices``): ``device`` for gaze, plugged in
directly, and ``nav_device`` behind the hub for navigation and the arm.
Three ways to run, shown as ``mode`` in /gaze/state:

* ``on_demand`` (the default): its own camera. A session starts on
  any wake word and ends once the command is decided
  (``/gaze/release``) or the robot stops listening.
  ``open_on_request``: start only on ``/gaze/open`` ("Hey Nailong").
  ``warm_camera``: keep the camera open and only start and stop
  tracking; turned off on a USB 2 link.
* ``always``: its own camera and ``keep_open``: the session stays open,
  both cameras run at once. If either camera links at less than USB 3,
  there is not enough bandwidth for both: gaze falls back to
  ``on_demand``.
* ``lent``: one camera for both (``device`` empty or the same as
  ``nav_device``). Navigation owns it and lends it while the robot
  listens; the base then stands still facing the user:

    /task/status LISTENING   ->  stop the driver (/oak/stop_camera)
                             ->  open the gaze session, robot heading from TF
    voice_node: /gaze/decide ->  the region looked at while the user spoke
    voice_node: /gaze/release
      (before it submits)    ->  close the session, start the driver
                                 (/oak/start_camera), wait for its images
    the task drives          ->  navigation has its camera back

If the state leaves LISTENING without a release (no command, a stop), the
node releases by itself. With its own camera nothing is lent: there is
no driver to stop, and /gaze/release answers at once.

The gaze program itself is ``gaze/gaze.py`` from the oakd-gaze project. It
runs as a child process with the Python that has DepthAI and MediaPipe
(``gaze_python``, normally the workspace venv), started once with
``--on-demand``: its models stay loaded, and it opens the camera only for
a session. Its page shows what it sees: http://127.0.0.1:8091 (``port``).

Interfaces:

* ``/gaze/decide`` (``xlerobot_interfaces/GazeDecision``): the region
  looked at most in a time window (see ``gaze_fusion.decide``).
* ``/gaze/open`` (``std_srvs/Trigger``): open the camera for this
  listening; answers at once, ``session`` in /gaze/state says when it
  runs. Closed again by itself if the robot does not start listening.
* ``/gaze/release`` (``std_srvs/Trigger``): close the session and give
  the camera back to navigation; answers once its images arrive again.
* ``/gaze/dwell`` (``std_msgs/String``, JSON ``table``, ``held_s``,
  ``time``): while the robot listens, the user looked at one of
  ``dwell_tables`` for ``dwell_s`` without a break. Sent once per
  listening.
* ``/gaze/state`` (``std_msgs/String``, JSON): the session and the gaze
  program's latest answer, for the console and for debugging.

The region ids (``left`` light switch, ``table`` pick-from table, ``box``
pick-from box, ``right`` rubbish bin) and where they are come from
``gaze/field.json``, measured with the robot at its home waypoint and
home heading. ``home_yaw_deg`` is the robot's yaw at that heading
(default: the ``home`` waypoint's).
"""

from collections import deque
import json
import math
from pathlib import Path
import re
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request

from mlkdrg_control import gaze_fusion, oak_devices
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
        declare('fps', 10)               # gaze.py caps it at 15
        declare('field_file', '')        # '': gaze/field.json
        # The OAK-D serials (oak_devices); device '' = the first free one.
        declare('device', oak_devices.GAZE_OAK)
        declare('nav_device', oak_devices.NAV_OAK)
        # true: with its own camera on USB 3, keep watching all the time.
        # false (the default): open the camera at the wake word and close
        # it once the command is decided, so gaze.py uses no CPU between
        # commands.
        declare('keep_open', False)
        # Keep the camera open between sessions; track only during them.
        declare('warm_camera', True)
        # The DepthAI ROS driver's services and a topic it publishes.
        # A missing service means no driver runs: the camera is free.
        declare('camera_stop_service', '/oak/stop_camera')
        declare('camera_start_service', '/oak/start_camera')
        declare('camera_ready_topic', '/oak/rgb/camera_info')
        declare('camera_ready_timeout_s', 20.0)
        declare('session_timeout_s', 20.0)
        # Task states in which gaze runs. With its own camera it opens
        # during the turn to the user already: opening takes 3-7 s. A lent
        # camera is taken only once the base stands still (LISTENING).
        declare('session_states', ['TURNING_TO_USER', 'LISTENING'])
        # True: open only on /gaze/open ("Hey Nailong"), not on any wake word.
        declare('open_on_request', False)
        # Looking at one of these regions for dwell_s without a break,
        # while the robot listens, is a decision by itself: /gaze/dwell
        # says which (voice_node turns it into a task).
        declare('dwell_tables', ['left', 'right', 'table', 'box'])
        declare('dwell_s', gaze_fusion.DWELL_S)
        # Robot heading for the field model: the first frame of these
        # that TF has, relative to base_frame.
        declare('heading_frames', ['map', 'odom'])
        declare('base_frame', 'base_link')
        # Yaw (deg, map frame) at the heading field.json was measured at.
        # NaN: the home waypoint's yaw_degrees. The odom frame starts at
        # 0 where the robot was switched on, assumed the home heading.
        declare('home_yaw_deg', math.nan)
        # With no turn asked since the wake word, a heading further than
        # this from home is odometry drift: the home facing is used.
        declare('max_unturned_offset_deg', 30.0)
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
        self.turn_asked = False        # TURNING_TO_USER since the wake word
        self.driver_stopped = False    # we stopped the ROS camera driver
        self.camera_seen = threading.Event()
        self.op_lock = threading.Lock()  # one acquire or release at a time
        self.task_state = ''
        self.listen_started = 0.0      # when the state entered LISTENING
        self.dwell_sent = False        # /gaze/dwell sent for this listening
        device = str(self.get_parameter('device').value)
        self.own_camera = bool(device) and device != str(
            self.get_parameter('nav_device').value)
        self.keep_open = self.own_camera and bool(
            self.get_parameter('keep_open').value)
        self.wanted = self.keep_open
        self.warm = (self.own_camera and not self.keep_open
                     and bool(self.get_parameter('warm_camera').value))
        self.opened_at = 0.0           # monotonic time of the last /gaze/open
        self.slow_link = ''            # why both cameras cannot run at once
        self.last_pose = {}
        self.process = None
        self.stopping = False
        self.port_problem = ''         # gaze.py's port is taken: by whom
        self.port_retry_at = 0.0

        field = self._field_path()
        try:
            camera = json.loads(field.read_text())['camera']
            self.home_facing = float(camera.get('facing_deg', 180.0))
        except (OSError, ValueError, KeyError) as problem:
            self.get_logger().warning(f'{field}: {problem}; home facing 180')
            self.home_facing = 180.0

        # TF only while a session is wanted (_tf_on/_tf_off): a Python
        # listener decodes every /tf message, about a fifth of a core on
        # the Jetson with nothing to look at.
        self.tf = Buffer()
        self.tf_listener = None
        self.tf_since = 0.0
        self.tf_lock = threading.Lock()
        if self.keep_open:
            self._tf_on()
        self.stop_client = self.create_client(
            Trigger, str(self.get_parameter('camera_stop_service').value),
            callback_group=self.group)
        self.start_client = self.create_client(
            Trigger, str(self.get_parameter('camera_start_service').value),
            callback_group=self.group)
        if not self.own_camera:
            # Only a lent camera waits for the driver's images again.
            self.create_subscription(
                CameraInfo,
                str(self.get_parameter('camera_ready_topic').value),
                lambda _message: self.camera_seen.set(),
                qos_profile_sensor_data, callback_group=self.group)
        self.create_subscription(
            TaskStatus, '/task/status', self._on_status,
            QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL),
            callback_group=self.group)
        self.state_pub = self.create_publisher(String, '/gaze/state', 10)
        self.dwell_pub = self.create_publisher(String, '/gaze/dwell', 10)
        self.create_service(GazeDecision, '/gaze/decide', self._on_decide,
                            callback_group=self.group)
        self.create_service(Trigger, '/gaze/release', self._on_release,
                            callback_group=self.group)
        self.create_service(Trigger, '/gaze/open', self._on_open,
                            callback_group=self.group)

        if bool(self.get_parameter('start_process').value):
            self._start_process()
        threading.Thread(target=self._poll_loop, daemon=True).start()
        threading.Thread(target=self._keep_loop, daemon=True).start()
        self.get_logger().info(
            f'Gaze ready; page {self.base_url}, camera '
            f'{device or "first free"}, mode {self.mode()}'
            f'{" (camera kept warm)" if self.warm else ""}; watches while '
            f'the task state is {self._session_states()}; a look of '
            f'{float(self.get_parameter("dwell_s").value):.1f} s at '
            f'{list(self.get_parameter("dwell_tables").value)} decides')

    def _session_states(self):
        states = list(self.get_parameter('session_states').value)
        if not self.own_camera:
            # Lent: navigation needs its camera while the base turns.
            states = [state for state in states if state != 'TURNING_TO_USER']
        return states

    def mode(self):
        """Return always / on_demand / lent (see the module docstring)."""
        if not self.own_camera:
            return 'lent'
        return 'always' if self.keep_open else 'on_demand'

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
        if str(self.get_parameter('device').value):
            command += ['--device', str(self.get_parameter('device').value)]
        if self.warm:
            command.append('--warm-camera')
        if not (gaze_dir / 'gaze.py').exists():
            self.get_logger().error(f'gaze.py not found in {gaze_dir}')
            return
        if not (gaze_dir / 'models' / 'face_landmarker.task').exists():
            self.get_logger().error(
                f'Gaze models missing: run {command[0]} '
                f'{gaze_dir / "download_models.py"}')
        port = int(self.get_parameter('port').value)
        owner = port_owner(str(self.get_parameter('host').value), port)
        if owner:
            # Usually an older gaze.py still running: starting another
            # would only fail on the port, again and again.
            problem = f'port {port} is taken by {owner}'
            if problem != self.port_problem:
                self.get_logger().error(
                    f'gaze.py cannot start: {problem}. Stop that program '
                    f'(an older gaze.py: kill -INT <its gaze_node>); '
                    f'retrying every 5 s')
            self.port_problem = problem
            self.port_retry_at = time.monotonic() + 5.0
            return
        if self.port_problem:
            self.get_logger().info(f'Port {port} is free again')
        self.port_problem = ''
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
            idle = (self.session == 'idle' and not self.wanted
                    and not self.keep_open)
            # Idle: once a second is enough for the console (stale at 3 s).
            time.sleep(max(period, 1.0) if idle else period)
            if self.port_problem:
                # Not /pose: what answers there is the other program.
                self._publish_state({}, problem=self.port_problem)
                if time.monotonic() > self.port_retry_at:
                    self._start_process()
                continue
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
                        'yaw': target.get('yaw_from_camera'),
                        'person': (target.get('origin_cm') or [None])[:2]
                        if target.get('origin_cm') else None,
                    })
                    while (self.samples
                           and self.samples[0]['time'] < time.time() - KEEP_S):
                        self.samples.popleft()
                self._check_dwell()
            self._publish_state(pose)

    def _check_dwell(self):
        """Publish /gaze/dwell once a region is held long enough."""
        if (self.dwell_sent or self.task_state != 'LISTENING'
                or not self.listen_started):
            return
        with self.samples_lock:
            samples = list(self.samples)
        table, held = gaze_fusion.dwell(
            samples, list(self.get_parameter('dwell_tables').value),
            start=self.listen_started,
            hold_s=float(self.get_parameter('dwell_s').value))
        if table is None:
            return
        self.dwell_sent = True
        self.get_logger().info(f'Gaze held on {table} for {held:.1f} s')
        self.dwell_pub.publish(String(data=json.dumps(
            {'table': table, 'held_s': held, 'time': time.time()})))

    def _publish_state(self, pose, problem=''):
        """Publish /gaze/state; ``problem`` when gaze.py is not running."""
        target = pose.get('target') or {}
        self.state_pub.publish(String(data=json.dumps({
            'session': self.session,
            'gaze_session': pose.get('session'),
            'table': target.get('table'),
            'source': target.get('source'),
            'via_robot': target.get('via_robot'),
            # Where the eyes (or the head) point: degrees from the camera,
            # yaw towards the image right, pitch up; raw is the table
            # this frame alone points at, name the table's name.
            'yaw': target.get('yaw_from_camera'),
            'pitch': target.get('pitch_deg'),
            'raw': target.get('raw'),
            'name': target.get('name'),
            'person': pose.get('person'),
            'robot': pose.get('robot'),
            'fps': pose.get('fps'),
            'mode': self.mode(),
            'camera_warm': self.warm,
            'camera': pose.get('camera'),
            'device': pose.get('device') or str(
                self.get_parameter('device').value),
            'usb_speed': pose.get('usb_speed'),
            'slow_link': self.slow_link,
            'page': self.base_url,
            'problem': problem,
        })))

    # ---- lending the camera ------------------------------------------

    def _on_status(self, message):
        states = self._session_states()
        listening = (message.state == 'LISTENING'
                     and self.task_state != 'LISTENING')
        previous, self.task_state = self.task_state, message.state
        if message.state == 'TURNING_TO_USER':
            self.turn_asked = True
        elif message.state in ('WAIT_WAKE', 'IDLE'):
            self.turn_asked = False
        if listening:
            # Only frames from here on count: the robot faces the user.
            self.listen_started = time.time()
            self.dwell_sent = False
            if self.session == 'running':
                # The robot has turned to the user: say where it faces.
                threading.Thread(target=self._send_facing,
                                 daemon=True).start()
        if self.keep_open:
            return
        if self._on_request():
            # Opened by /gaze/open; closed once the listening is over.
            if (self.wanted and message.state not in states
                    and previous in states):
                self.wanted = False
                threading.Thread(target=self._release, daemon=True).start()
            return
        wanted = message.state in states
        if wanted == self.wanted:
            return
        self.wanted = wanted
        target = self._acquire if wanted else self._release
        threading.Thread(target=target, daemon=True).start()

    def _send_facing(self):
        facing = self._robot_facing()
        if facing is None:
            return
        try:
            self._http('/robot', {'facing_deg': facing})
        except (OSError, ValueError) as problem:
            self.get_logger().warning(f'gaze.py unreachable: {problem}')

    def _keep_loop(self):
        """With keep_open: open the session, reopen it, watch the links."""
        while rclpy.ok() and not self.stopping:
            time.sleep(2.0)
            if not self.keep_open:
                if self.warm and self.session == 'idle' and not self.wanted:
                    slow = self._slow_link()
                    if slow:
                        self._cool(slow)
                # Opened for a wake word the Task Manager then refused:
                # the robot never listened, so close it again.
                if (self._on_request() and self.wanted and self.task_state
                        not in self._session_states()
                        and time.monotonic() - self.opened_at > 10.0):
                    self.get_logger().info(
                        'Opened, but the robot did not listen: closing')
                    self.wanted = False
                    self._release()
                continue
            slow = self._slow_link()
            if slow:
                self._fall_back(slow)
                continue
            if self.last_pose.get('session') not in (
                    None, 'running', 'starting') and self.session in (
                    'running', 'error'):
                # gaze.py restarted or lost the camera: open it again.
                self.session = 'idle'
            if self.last_pose and self.session == 'idle':
                self._acquire()

    def _slow_link(self):
        """Return why both cameras cannot run at once, or ''."""
        speed = oak_devices.DAI_SPEEDS.get(self.last_pose.get('usb_speed'))
        least = oak_devices.CONCURRENT_MIN_MBPS
        if ((self.session == 'running' or self.warm) and speed is not None
                and speed < least):
            return f'gaze camera on USB {speed:.0f} Mbit/s'
        nav = oak_devices.usb_speed(
            str(self.get_parameter('nav_device').value))
        if nav is not None and nav < least:
            return f'navigation camera on USB {nav:.0f} Mbit/s'
        return ''

    def _cool(self, reason):
        """Link too slow to keep streaming: open the camera per session."""
        self.slow_link = reason
        self.warm = False
        self.get_logger().warning(
            f'{reason}: too slow to keep the gaze camera streaming beside '
            'navigation; it now opens only for a session')
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(5.0)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self._start_process()

    def _fall_back(self, reason):
        """Too little bandwidth for both cameras: watch only on demand."""
        self.slow_link = reason
        self.keep_open = False
        self.get_logger().warning(
            f'{reason}: too slow for both cameras at once; gaze now opens '
            'its camera only while the robot listens')
        self.wanted = (not self._on_request()
                       and self.task_state in self._session_states())
        if not self.wanted:
            self._release()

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

    def _tf_on(self):
        """Listen to TF (again), with a fresh buffer: no stale poses."""
        with self.tf_lock:
            if self.tf_listener is None:
                self.tf = Buffer()
                self.tf_listener = TransformListener(self.tf, self)
                self.tf_since = time.monotonic()

    def _tf_off(self):
        """Stop listening to TF unless a session still needs it."""
        with self.tf_lock:
            if (self.tf_listener is None or self.keep_open or self.wanted
                    or self.session != 'idle'):
                return
            self.tf_listener.unregister()
            self.tf_listener = None

    def _wait_tf(self, frames, base, wait_s=1.0):
        """Wait, after _tf_on, for the first of frames to reach TF."""
        deadline = self.tf_since + wait_s
        while time.monotonic() < deadline:
            if self.tf.can_transform(frames[0], base, Time()):
                return
            time.sleep(0.05)

    def _robot_facing(self):
        """Return the facing for the field model, or None if unknown."""
        self._tf_on()
        frames = list(self.get_parameter('heading_frames').value)
        if frames:
            self._wait_tf(frames, str(self.get_parameter('base_frame').value))
        for frame in frames:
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
            limit = float(
                self.get_parameter('max_unturned_offset_deg').value)
            facing, turned, trusted = gaze_fusion.trusted_facing(
                yaw, home, self.home_facing, self.turn_asked, limit)
            if not trusted:
                self.get_logger().warning(
                    f'Robot heading {yaw:+.0f} deg in {frame} is '
                    f'{turned:+.0f} deg from home (+{home:.0f}) but no turn '
                    f'was asked: odometry drift, more than {limit:.0f} deg. '
                    f'Gaze uses the home facing {facing:.0f} deg')
                return facing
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
            self._tf_on()     # fills while the camera driver stops
            started = time.monotonic()
            stopped = None if self.own_camera else self._trigger(
                self.stop_client, 10.0)
            if self.own_camera:
                pass
            elif stopped is None:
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
                    f'to open the camera, {self.mode()})')
                if self.task_state == 'LISTENING':
                    # Opened during the turn: the facing sent above was
                    # taken before the base stopped.
                    self._send_facing()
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
        try:
            return self._release_session()
        finally:
            self._tf_off()

    def _release_session(self):
        with self.op_lock:
            if self.session == 'idle' and not self.driver_stopped:
                return True, 'camera already with navigation'
            self.session = 'releasing'
            with self.samples_lock:
                samples = list(self.samples)
            self.get_logger().info(
                'Gaze session: ' + gaze_fusion.session_summary(
                    samples, start=self.session_started or None))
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
        # Always watching: the frames since the robot began to listen.
        start = (request.start_time or self.listen_started
                 or self.session_started or None)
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

    def _on_request(self):
        """Whether only /gaze/open opens the camera (own camera only)."""
        return self.own_camera and bool(
            self.get_parameter('open_on_request').value)

    def _on_open(self, _request, response):
        response.success = True
        if self.keep_open:
            response.message = 'always open'
            return response
        if not self._on_request():
            # The task state opens it.
            response.message = 'opens with the task state'
            return response
        self.wanted = True
        self.opened_at = time.monotonic()
        threading.Thread(target=self._acquire, daemon=True).start()
        response.message = 'opening'
        return response

    def _on_release(self, _request, response):
        if self.own_camera and self.keep_open:
            response.success = True
            response.message = ('gaze has its own camera: navigation '
                                'keeps its own')
            return response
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


def port_owner(host, port):
    """Return what holds this TCP port ('pid N (command)'), or ''."""
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, port))
            return ''
        except OSError:
            pass
    try:
        listing = subprocess.run(
            ['ss', '-Htlnp', f'sport = :{port}'], capture_output=True,
            text=True, timeout=2.0).stdout
        pid = re.search(r'pid=(\d+)', listing).group(1)
        command = Path(f'/proc/{pid}/cmdline').read_bytes()
        command = command.replace(b'\0', b' ').decode(errors='replace')
        return f'pid {pid} ({command.strip()[:60]})'
    except (OSError, AttributeError, subprocess.SubprocessError):
        return 'another program'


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
