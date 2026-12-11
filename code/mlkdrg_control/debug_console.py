"""
Browser console: run a task, debug its flow one stage at a time.

    ros2 run mlkdrg_control debug_console
    # then open http://127.0.0.1:8090

This node is the page's backend. The page itself is ``console_app``
(six workspaces: Run, Tasks, Map, Manual, Policy, System); the page
before it, ``debug_console.html`` with ``console_skin``, is served at
``/classic``.
The top bar's Stop and E-stop buttons publish ``/stop`` and ``/estop``
for ``safety_stop``.

The page shows, live, which devices are plugged in and which modules are
running, lets the user pick a task, set breakpoints on its steps and the
step to start at, and starts the run with one button. While a task runs
it shows the current step and offers CONTINUE, CONFIRM, CANCEL and RESET.

The page also has switches for modules that can be started from it. The
phone compass is one: switching it on starts ``phone_compass`` as a child
of this node, and the page shows the addresses of this machine (to type
into the phone app), which phone is sending, and whether its readings
are being used. A module that something else started (a launch file) is
shown as running but cannot be switched off from the page. To add a
switch, add an entry to ``SWITCHES``. The BNO08x board's compass
(``esp32_imu``, a GY-BNO08X on a USB ESP32-C3) is another.

The page also chooses what corrects the wheel heading when the MoveTo
server turns in place (``turn_heading``, see ``TURN_HEADINGS``): the
wheels alone, the phone compass or the BNO08x board. It can only be
changed while nothing is running; choosing a compass starts its node.

It only uses the Task Manager's public interface (``/task/control``,
``/task/status`` and the two debug parameters) and the voice node's
``understand`` parameters, so it
can be started and stopped at any time. It works with
nothing else running, in which case it shows the devices only.

The page never wakes the robot and never asks it to turn. "Start" sets
the breakpoints, tells the voice node how to understand the command
(by the LLM, or always as the task chosen on the page) and sends ``ARM``:
the state machine then waits in WAIT_WAKE for the wake word heard on the
microphone. The robot turns and listens the same way for every task;
the voice node submits the task. Without Start a wake word starts
nothing, when the Task Manager runs with ``wake_needs_start``.

The page can also drive the base by hand: with its "Keyboard drive"
switch on, W/S drive forward and back, A/D slide left and right, and Q/E
turn left and right. The page repeats the held keys several times a
second and this node publishes them as velocity commands; when the page
stops sending (keys released, tab closed, network lost) the base is
stopped within ``DRIVE_HOLD_S``. With ``twist_mux`` running (navigation)
the commands go to ``/cmd_vel_teleop`` and override Nav2 like the
keyboard window does; otherwise they go straight to ``/cmd_vel``.

The page's map shows the 2D occupancy grid from ``/map`` with the robot
on it, the global costmap over it in RViz's colours (Nav2's while
navigating, the display-only one while mapping), and the poses the task
flows drive to. A pose is placed as in
RViz: press where the robot should stand and drag towards where it should
face. Placing a pose only writes the waypoint file (see ``map_view``).
"Go" beside a pose sends the robot there through the MoveTo server, as a
task would, and is refused while a task runs. The map set (see
``map_sets``) can be changed from the page: RTAB-Map loads that set's
database, and the page and the MoveTo server use its waypoints.

The server listens on 127.0.0.1 unless ``host`` says otherwise. Anyone
who can reach it can move the robot, so only open it up (``host:=0.0.0.0``)
on a network you trust.
"""

import collections
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
from urllib.parse import parse_qs
import urllib.request

from ament_index_python.packages import (
    get_package_prefix,
    get_package_share_directory,
)
from geometry_msgs.msg import Twist
from mlkdrg_control import (
    align_slots,
    arm_instructions,
    console_app,
    console_arm,
    console_camera,
    console_data,
    console_load,
    console_prereq,
    console_probe,
    console_skin,
    console_tools,
    map_sets,
    map_view,
    odom_modes,
    robot_env,
    wake_thresholds,
)
from mlkdrg_control.nav_goal import RTABMAP_INFO
from mlkdrg_control.quiet_mode import QuietMode
from mlkdrg_control.xvf_service import default_repo_dir
from mlkdrg_control.task_fsm import (
    INTERACTION_STEPS, LOCATION_STEPS, TASK_FLOWS,
)
from nav2_msgs.action import NavigateToPose
from nav2_msgs.msg import SpeedLimit
from nav2_msgs.srv import ClearEntireCostmap
from nav_msgs.msg import OccupancyGrid, Odometry
from rcl_interfaces.msg import Log
from rcl_interfaces.srv import GetParameters, SetParameters
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import (
    DurabilityPolicy,
    qos_profile_sensor_data,
    QoSProfile,
    ReliabilityPolicy,
)
from rtabmap_msgs.msg import Info as RtabmapInfo
from rtabmap_msgs.srv import LoadDatabase
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, Imu
from std_msgs.msg import Bool, Empty, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener
from xlerobot_interfaces.action import ApproachObject, ArmTask, MoveTo
from xlerobot_interfaces.msg import ArmStationStatus, RobotState, TaskStatus
from xlerobot_interfaces.srv import ArmCommand, SubmitTask, TaskControl

try:    # the identification packages are built separately
    from object_locator_interfaces.msg import DetectedObjectArray
except ImportError:
    DetectedObjectArray = None

PAGE = Path(__file__).with_suffix('.html')
CAMERA_KEEP_S = 3.0             # a camera nobody asks for is unsubscribed
# Training photos taken from the page: <root>/<object>/<time>.jpg.
PHOTO_ROOT = '~/HCR_ws/photos'
PHOTO_MAX_AGE_S = 1.0           # a newer camera picture than this, or none
# The wake-word turn tool: the voice log follower in the source checkout.
WAKE_TURN_SCRIPT = default_repo_dir() / 'voice' / 'turn_demo.py'
LOAD_EVERY_S = 1.0              # CPU share is measured over this long
GAZE_PANELS = ('camera', 'field', 'wall', 'top', 'eyes')   # gaze.py's
PHOTO_COUNT_S = 2.0             # how often the folders are counted again
PREREQ_KEEP_S = 3.0             # how long the files read for it are trusted
DETECTION_STALE_S = 1.5
MAX_TURN_DEG = 360.0
ARM_MODEL_NAME = re.compile(r'^[A-Za-z0-9_-]{1,40}$')   # LOAD's model

OAK_USB = ('03e7', None)        # Luxonis, any product: it changes on boot
MIC_USB = ('2886', '001a')      # reSpeaker XVF3800

STALE_S = 1.5                   # a topic silent this long has stopped
CALL_TIMEOUT_S = 3.0
LOAD_TIMEOUT_S = 90.0           # RTAB-Map reading a large database
LOGGED_NODES = (
    'task_manager', 'move_to_server', 'voice_node', 'sim_robot',
    'phone_compass', 'esp32_imu', 'safety_stop', 'robot_state',
    'arm_head_camera',
)
# Where the global costmap comes from: Nav2 while navigating, the
# display-only costmap while mapping (launch/mapping_costmap.launch.py).
COSTMAP_TOPICS = ('/global_costmap/costmap', '/mapping_costmap/costmap')
COSTMAP_STALE_S = 5.0           # they are republished every second or so
COMPASS_PORT = 5005             # until the compass node reports its own

# Driving from the page. The page asks for a speed; these are the most it
# can get (the keyboard launch's top speeds).
DRIVE_MAX_LINEAR = 0.25         # m/s
DRIVE_MAX_ANGULAR = 1.6         # rad/s
DRIVE_HOLD_S = 0.4              # a command not repeated for this long ends
DRIVE_RATE_HZ = 20.0
DRIVE_TOPIC = '/cmd_vel'                # straight to omni_drive
DRIVE_MUX_TOPIC = '/cmd_vel_teleop'     # twist_mux's keyboard input

# Navigation speed chosen on the page, as a percentage of the controller's
# top speed (config/nav2.yaml). Nav2's controller_server listens for it;
# it is republished every second so that a restarted controller gets it.
SPEED_LIMIT_TOPIC = '/speed_limit'
NAV_SPEED_MIN_PERCENT = 10.0
NAV_SPEED_MAX_PERCENT = 100.0

# What corrects the wheel heading in in-place turns: the MoveTo server's
# turn_heading -> (name on the page, the switch whose node it needs).
TURN_HEADINGS = {
    'wheel': ('Wheel encoders only', None),
    'phone': ('Phone IMU compass', 'compass'),
    'bno': ('BNO08x compass', 'bno'),
}

# Modules the page can start and stop: id -> name on the page, the node
# name that shows it is running, and either its executable in this
# package with the parameter file to give it (relative to the package
# share), if any, or a ``ros2 launch`` of a launch file in this package
# with its arguments.
SWITCHES = {
    'compass': {
        'name': 'Phone compass',
        'node': 'phone_compass',
        'executable': 'phone_compass',
        'params_file': 'config/odometry_sensors.yaml',
    },
    'bno': {
        'name': 'BNO08x compass',
        'node': 'esp32_imu',
        'executable': 'esp32_imu',
        'params_file': 'config/odometry_sensors.yaml',
    },
    # Where the user looks while giving a command (gaze_node, see
    # code/gaze/README.md#ros-integration). Switching it also sets the voice node's
    # use_gaze, so the two never disagree: with one shared camera, a gaze
    # node without the voice asking it would take the camera while
    # listening and give it back only when the task has already started
    # driving.
    'gaze': {
        'name': 'Gaze (where the user looks)',
        'node': 'gaze_node',
        'executable': 'gaze_node',
        'voice_flag': 'use_gaze',
    },
    # The viewer windows open on this machine's screen. start.sh starts
    # the robot without them.
    'rtabmap_viz': {
        'name': 'RTAB-Map window',
        'node': 'rtabmap_viz',
        'launch': ['viewer.launch.py', 'window:=rtabmap_viz'],
    },
    'rviz': {
        'name': 'RViz window',
        'node': 'rviz2',
        'launch': ['viewer.launch.py', 'window:=rviz'],
    },
}

# What each kind of step needs, as ids of the checks below.
STEP_NEEDS = {
    'TURN': ['task_manager', 'move_to', 'base'],
    'BACK': ['task_manager', 'move_to', 'base'],
    'LISTEN': ['task_manager'],
    'NAVIGATE': ['task_manager', 'move_to', 'navigation'],
    'MANIPULATE': ['task_manager', 'arm_server'],
    'WAIT_LOAD': ['task_manager'],
    'WAIT_TAKE': ['task_manager'],
}


def usb_devices(root='/sys/bus/usb/devices'):
    """Return the plugged-in USB devices as dicts of their sysfs values."""
    found = []
    try:
        entries = sorted(Path(root).iterdir())
    except OSError:
        return found
    for entry in entries:
        device = {}
        for key in ('idVendor', 'idProduct', 'product', 'busnum', 'devnum'):
            try:
                device[key] = (entry / key).read_text().strip()
            except OSError:
                device[key] = ''
        if device['idVendor']:
            found.append(device)
    return found


def find_usb(devices, vendor, product=None):
    """Return the first device with these ids, or None."""
    for device in devices:
        if device['idVendor'] == vendor and product in (
            None, device['idProduct']
        ):
            return device
    return None


def local_addresses(text=None):
    """
    Return this machine's IPv4 addresses as (interface, address) pairs.

    ``text`` is the output of ``ip -4 -o addr show scope global``; it is
    read from the system when not given.
    """
    if text is None:
        try:
            text = subprocess.run(
                ['ip', '-4', '-o', 'addr', 'show', 'scope', 'global'],
                capture_output=True, text=True, timeout=2.0,
            ).stdout
        except (OSError, subprocess.SubprocessError):
            return []
    found = []
    for line in text.splitlines():
        words = line.split()
        if 'inet' in words:
            address = words[words.index('inet') + 1].split('/')[0]
            found.append((words[1], address))
    return found


def drive_velocity(body):
    """
    Return the (vx, vy, wz) a drive request from the page asks for.

    ``x`` (forward), ``y`` (left) and ``turn`` (counter-clockwise) are
    each between -1 and 1; ``linear`` (m/s) and ``angular`` (rad/s) are
    the speeds at 1. Moving diagonally is no faster than moving straight.
    Raises ValueError for anything that is not a finite number.
    """
    def number(name, default, low, high):
        value = body.get(name, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(name)
        if not math.isfinite(value):
            raise ValueError(name)
        return min(max(float(value), low), high)

    x = number('x', 0.0, -1.0, 1.0)
    y = number('y', 0.0, -1.0, 1.0)
    turn = number('turn', 0.0, -1.0, 1.0)
    linear = number('linear', 0.15, 0.0, DRIVE_MAX_LINEAR)
    angular = number('angular', 0.8, 0.0, DRIVE_MAX_ANGULAR)
    scale = linear / max(1.0, math.hypot(x, y))
    return (x * scale, y * scale, turn * angular)


def nav_speed_percent(body):
    """
    Return the navigation speed a request from the page asks for.

    ``percent`` of the controller's top speed, kept between
    NAV_SPEED_MIN_PERCENT and NAV_SPEED_MAX_PERCENT. Raises ValueError for
    anything that is not a finite number.
    """
    value = body.get('percent')
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError('percent')
    if not math.isfinite(value):
        raise ValueError('percent')
    return min(max(float(value), NAV_SPEED_MIN_PERCENT),
               NAV_SPEED_MAX_PERCENT)


def flows():
    """Return every task's steps, with the interaction's two in front."""
    kinds = dict(zip(INTERACTION_STEPS, ('TURN', 'LISTEN')))
    interaction = [
        {'name': name, 'kind': kinds[name], 'target': '',
         'needs': STEP_NEEDS[kinds[name]]}
        for name in INTERACTION_STEPS
    ]
    return {
        'interaction': interaction,
        # Tasks that can be sent to another place by location: step name
        # -> {location: waypoint}. None by default: gaze picks the task.
        'locations': {
            task: {
                'step': next(name for kind, target, name in TASK_FLOWS[task]
                             if (kind, target) == ('NAVIGATE', source)),
                'waypoints': map_view.location_waypoints(),
            }
            for task, source in LOCATION_STEPS.items()
        },
        'tasks': {
            task: [
                {'name': name, 'kind': kind,
                 'target': '' if target is None else str(target),
                 'needs': STEP_NEEDS[kind]}
                for kind, target, name in steps
            ]
            for task, steps in TASK_FLOWS.items()
        },
    }


class Arrivals:
    """When a topic's messages arrived, for its rate and its silence."""

    def __init__(self):
        self.times = collections.deque(maxlen=40)

    def add(self, now):
        """Record a message that arrived at ``now``."""
        self.times.append(now)

    def age(self, now):
        """Return seconds since the last message, or None if none came."""
        return now - self.times[-1] if self.times else None

    def rate(self, now, window=2.0):
        """Return messages per second over the last ``window`` seconds."""
        recent = [stamp for stamp in self.times if now - stamp <= window]
        return len(recent) / window


VOICE_LINES = (
    ('Wake word', 'wake'), ('Heard', 'heard'),
    ('Understood as: ', 'understood'), ('Result: ', 'result'),
    # With gaze: where the user looked, and the region of a FETCH_TABLE
    # or FETCH_BOX ('<table|box> | words/gaze/default').
    ('Gaze: ', 'gaze'), ('Gaze unavailable', 'gaze'), ('Table: ', 'table'),
)


def note_voice(latest, line):
    """
    Keep the voice node's latest wake, heard, understood and result lines.

    A new wake word or a new thing heard starts afresh, so the page never
    pairs words with the meaning of an earlier sentence.
    """
    for prefix, kind in VOICE_LINES:
        if not line.startswith(prefix):
            continue
        if kind == 'wake':
            latest.clear()
        elif kind == 'heard':
            for older in ('understood', 'result', 'gaze', 'table'):
                latest.pop(older, None)
        latest[kind] = line[len(prefix):] if prefix.endswith(': ') else line
        return


class DebugConsole(Node):
    """Collect what the page shows and carry out what it asks."""

    def __init__(self):
        super().__init__('debug_console')
        declare = self.declare_parameter
        declare('host', '127.0.0.1')
        declare('port', 8090)
        # The page with the five workspaces (mlkdrg_control/console_app).
        # false: the page before it, which is otherwise at /classic.
        declare('app', True)
        # The classic page's look (mlkdrg_control/console_skin).
        declare('skin', True)
        declare(
            'wheel_port',
            '/dev/serial/by-id/usb-1a86_USB_Single_Serial_58CD176774-if00',
        )
        # The arm: real (nothing here, or a server started elsewhere),
        # remote (the arm Jetson at arm_host, code/arm_station/README.md), local
        # (arm_station on this Jetson) or sim.
        declare('arm_mode', 'local')
        declare('arm_host', '192.168.50.2')
        declare(
            'mouse_device',
            '/dev/input/by-id/usb-PixArt_HP_USB_Optical_Mouse-event-mouse',
        )

        # The HTTP threads read what the ROS thread writes.
        self.lock = threading.Lock()
        self.arrivals = {}
        self.status = None
        self.robot_state = None
        self.remote = {}        # (node, parameter) -> value, None if unknown
        self.nodes = set()
        self.running = {}       # node name -> its namespace
        self.events = collections.deque(maxlen=300)
        self.event_count = 0
        self.voice = {}         # the voice node's latest lines, by kind
        self.children = {}      # switch id -> the process started for it
        self.compass = None     # (arrival time, status from the node)
        self.bno = None         # the same, from esp32_imu
        self.gaze = None        # (arrival time, /gaze/state from gaze_node)
        self.load = console_load.Load()
        self.load_now = (0.0, self.load.read())   # (when, CPU and memory)
        self.addresses = []
        self.driving = None     # (when it ends, (vx, vy, wz)) from the page
        self.going = None       # the drive to a waypoint asked from the page
        self.stop_active = False    # safety_stop is holding the base
        self.estop = False          # the last /estop anyone published
        self.go_count = 0
        # The latest /map and global costmap, as the page needs them.
        self.grids = {'map': None, 'costmap': None}
        self.grid_count = 0
        # Empty: the active map set's file. See map_sets.
        declare('waypoint_file', '')
        declare('map_frame', 'map')
        declare('base_frame', 'base_link')

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        latched = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.create_subscription(
            OccupancyGrid, '/map',
            lambda message: self._on_grid('map', '/map', message), latched,
        )
        for topic in COSTMAP_TOPICS:
            self.create_subscription(
                OccupancyGrid, topic,
                lambda message, topic=topic:
                self._on_grid('costmap', topic, message),
                latched,
            )
        # Localized: RTAB-Map has matched the camera against the saved map
        # at least once since it (or this map set) started, the same test
        # the MoveTo server waits on before driving.
        self.localized_at = None    # monotonic time of the last match
        self.create_subscription(
            RtabmapInfo, RTABMAP_INFO, self._on_rtabmap_info,
            qos_profile_sensor_data,
        )
        self._watch('/wheel/odom', Odometry)
        self._watch('/mouse/odom', Odometry)
        self._watch('/phone/imu', Imu)
        self._watch('/bno/imu', Imu)
        self._watch('/oak/rgb/camera_info', CameraInfo)
        # The arm Jetson (console_arm): its status, and the head camera
        # this Jetson sends it.
        self._watch('/arm/head/image/compressed', CompressedImage)
        self._watch('/arm_station/status', ArmStationStatus,
                    self._on_station)
        self.station = None         # (message, arrival, clock skew)
        # The arm Jetson's own CPU, memory, GPU, temperatures
        # (arm_station's jetson_monitor): (arrival, reading).
        self.jetson = None
        self._watch('/arm_jetson/system', String, self._on_jetson)
        # Recording data (console_data): the station's side, the leader
        # arms here, copying datasets.
        self.data_status = None     # (arrival, decoded JSON)
        self._watch('/arm_station/data/status', String, self._on_data_status)
        self.data_pub = self.create_publisher(
            String, '/arm_station/data/command', 10)
        self.data_count = 0
        self.leader = console_data.LeaderBridge()
        self.sync = console_data.Sync()
        # Whether the arm station wants the head pictures (latched): with
        # every model preloaded it is READY yet asks for none while idle.
        self.head_wanted = None
        self.create_subscription(
            Bool, '/arm/head/enable',
            lambda message: setattr(self, 'head_wanted', bool(message.data)),
            QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.arm_mode = str(self.get_parameter('arm_mode').value)
        self.pinger = console_arm.Pinger(
            str(self.get_parameter('arm_host').value))
        if self.arm_mode == 'remote':
            self.pinger.start()
        self._watch('/robot/state', RobotState, self._on_robot_state)
        self.create_subscription(
            TaskStatus, '/task/status', self._on_status,
            QoSProfile(
                depth=10,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            ),
        )
        self.create_subscription(Log, '/rosout', self._on_log, 100)
        self.create_subscription(
            String, '/phone/compass_status', self._on_compass_status, 1
        )
        self.create_subscription(
            String, '/bno/compass_status', self._on_bno_status, 1
        )
        self.create_subscription(
            String, '/gaze/state', self._on_gaze_state, 1
        )
        # The safety stop (see safety_stop): the page's two stop buttons.
        self.create_subscription(
            Bool, '/safety/stop_active', self._on_stop_active, latched
        )
        self.create_subscription(Bool, '/estop', self._on_estop, 5)
        # Latched by safety_stop: still known after this page restarts.
        self.create_subscription(
            Bool, '/safety/estop_latched', self._on_estop, latched)
        self.stop_pub = self.create_publisher(Empty, '/stop', 5)
        # Which sources the odometry filter fuses; odom_select reports it
        # and changes it.
        self.odom = None
        self.create_subscription(
            String, '/odom/mode', self._on_odom_mode, latched)
        self.odom_pub = self.create_publisher(String, '/odom/set_mode', 5)
        self.estop_pub = self.create_publisher(Bool, '/estop', 5)
        # The voice node's wake-word test (Debug > Voice): the live score
        # and direction, and the wake words heard.
        self.voice_live = None      # (arrival, message)
        # (number, arrival, score, score of each wake word) of every
        # /voice/live, for the graph:
        # the page asks every few tenths of a second for what is new.
        self.voice_scores = collections.deque(maxlen=200)
        self.voice_seq = 0
        self.wake_heard = collections.deque(maxlen=20)
        self.create_subscription(
            String, '/voice/live', self._on_voice_live, 10)
        self.create_subscription(
            String, '/voice/wake_heard', self._on_wake_heard,
            QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL))

        # ---- what the arm, the detector and the tools need ----
        declare('reference_dir', str(Path.home() / '.ros'))
        declare('slots_file', '')       # empty: config/align_slots.yaml
        declare('robot_env_file', str(robot_env.DEFAULT_PATH))
        declare('service_name', 'mlkdrg-robot')
        # A recording script (the DataCollection branch's
        # commands/record.sh); empty: recording is not offered.
        declare('record_script', '')
        # Recording on the arm Jetson (the Data page): the leader arms are
        # plugged in here and leader_bridge sends them over the cable.
        # leader_python: the LeRobot Python here ('': the DataCollection
        # checkout's, ~/HCR2026_MilkDragon/lerobot/.venv).
        declare('leader_python', '')
        declare('leader_left_port',
                '/dev/serial/by-id/usb-1a86_USB_Single_Serial_58FA092587-if00')
        declare('leader_right_port',
                '/dev/serial/by-id/usb-1a86_USB_Single_Serial_5A46084459-if00')
        declare('leader_id', 'leader_arm')
        # This laptop's end of the cable (arm_station's leader_host);
        # 127.0.0.1 with arm:=local.
        declare('leader_bind', '192.168.50.1')
        # Datasets copied from the arm Jetson go here, by rsync over ssh.
        declare('data_local_dir', str(Path.home() / 'HCR_ws' / 'data'))
        declare('arm_ssh', 'milk-dragon@192.168.50.2')
        declare('arm_ssh_key', str(Path.home() / '.ssh' / 'id_ed25519_jetson'))
        self.instructions = None    # the arm's sentences, read once
        self.arm_job = None         # an arm operation asked from the page
        self.arm_count = 0
        self.detections = None      # (arrival time, [objects])
        self.approach_on = False    # the last /object_approach/enable
        self.prereq = (0.0, None)   # (when read, what was read)
        self.camera = {'source': '', 'wanted': '', 'until': 0.0,
                       'subscription': None, 'message': None, 'jpeg': None,
                       'at': 0.0}
        self.photo_counts = (0.0, {})   # (when counted, {object: photos})
        self.tools = console_tools.ToolRunner(self._tool_command)
        if DetectedObjectArray is not None:
            self.create_subscription(
                DetectedObjectArray, '/object_depth/detections',
                self._on_detections, qos_profile_sensor_data,
            )
        self.create_subscription(
            Bool, '/object_approach/enable', self._on_approach, 5)
        self.approach_pub = self.create_publisher(
            Bool, '/object_approach/enable', 5)
        self.select_pub = self.create_publisher(
            String, '/object_depth/select', 5)
        self.capture_client = self.create_client(
            Trigger, '/object_approach/capture_reference')
        self.create_timer(0.5, self._camera_tick)

        self.move_to = ActionClient(self, MoveTo, '/navigation/move_to')
        self.approach = ActionClient(
            self, ApproachObject, '/object_approach/align')
        self.arm = ActionClient(self, ArmTask, '/manipulation/execute')
        self.nav2 = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.submit_client = self.create_client(SubmitTask, '/task/submit')
        self.control_client = self.create_client(
            TaskControl, '/task/control'
        )
        self.set_task_params = self.create_client(
            SetParameters, '/task_manager/set_parameters'
        )
        self.set_voice_params = self.create_client(
            SetParameters, '/voice_node/set_parameters'
        )
        self.set_move_params = self.create_client(
            SetParameters, '/move_to_server/set_parameters'
        )
        self.load_database = self.create_client(
            LoadDatabase, '/rtabmap/load_database'
        )
        self.clear_clients = {}     # costmap clear service -> client
        self.getters = {
            node: self.create_client(
                GetParameters, f'/{node}/get_parameters'
            )
            for node in ('task_manager', 'omni_drive', 'move_to_server',
                         'voice_node', 'controller_server')
        }
        self.wanted = {
            'task_manager': ['debug_pause_after', 'debug_start_at',
                             'wake_needs_start', 'use_arm'],
            'voice_node': ['understand', 'manual_task', 'manual_object',
                           'use_gaze'],
            'omni_drive': ['enable_hardware'],
            'move_to_server': ['simulate_navigation', 'turn_heading'],
            # Regulated Pure Pursuit: forward speed and the in-place turn.
            'controller_server': ['FollowPath.desired_linear_vel',
                                  'FollowPath.rotate_to_heading_angular_vel'],
        }
        self.nav_speed = NAV_SPEED_MAX_PERCENT
        self.speed_limit_pub = self.create_publisher(
            SpeedLimit, SPEED_LIMIT_TOPIC, QoSProfile(
                depth=1, reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            ),
        )
        self.create_timer(1.0, self._publish_speed_limit)
        self.drive_direct = self.create_publisher(Twist, DRIVE_TOPIC, 10)
        self.drive_mux = self.create_publisher(Twist, DRIVE_MUX_TOPIC, 10)
        self.create_timer(1.0 / DRIVE_RATE_HZ, self._drive_tick)
        # The Debug workspace: the one module the page has open.
        self.probe = console_probe.Probe(self)
        self.trigger_clients = {}
        # The arm's policy by hand: load / start / stop / unload.
        self.arm_command = self.create_client(
            ArmCommand, '/arm_station/command')
        # While a run started here acts: Nav2, RTAB-Map and move_to_server
        # paused (quiet_mode), resumed when the station says it is over.
        self.declare_parameter('quiet_during_arm', True)
        self.quiet = QuietMode(
            self, bool(self.get_parameter('quiet_during_arm').value))
        self.quiet_run = None       # {'since': monotonic, 'seen': bool}
        self.create_timer(1.0, self._quiet_watch)
        self.create_timer(0.5, lambda: self.probe.tick(self.running))
        self.create_timer(1.0, self._refresh)
        self._refresh()

    # ---- gathering ---------------------------------------------------

    def _watch(self, topic, message_type, also=None):
        arrivals = self.arrivals[topic] = Arrivals()

        def on_message(message):
            arrivals.add(time.monotonic())
            if also:
                also(message)

        self.create_subscription(
            message_type, topic, on_message, qos_profile_sensor_data
        )

    def _on_compass_status(self, message):
        try:
            self.compass = (time.monotonic(), json.loads(message.data))
        except ValueError:
            pass

    def _on_bno_status(self, message):
        try:
            self.bno = (time.monotonic(), json.loads(message.data))
        except ValueError:
            pass

    def _on_gaze_state(self, message):
        try:
            self.gaze = (time.monotonic(), json.loads(message.data))
        except ValueError:
            pass

    def _on_robot_state(self, message):
        self.robot_state = message

    def _on_station(self, message):
        stamp = (message.header.stamp.sec
                 + message.header.stamp.nanosec * 1e-9)
        self.station = (message, time.monotonic(),
                        console_arm.clock_skew(stamp, console_arm.now_s()))

    def _on_data_status(self, message):
        try:
            self.data_status = (time.monotonic(), json.loads(message.data))
        except ValueError:
            pass

    def _on_jetson(self, message):
        try:
            self.jetson = (time.monotonic(), json.loads(message.data))
        except ValueError:
            pass

    def jetson_state(self):
        """Return the arm Jetson's last system reading for the page."""
        return console_arm.jetson_summary(
            self.jetson, time.monotonic(), console_arm.now_s())

    def station_summary(self, now=None):
        """Return the arm Jetson's last status for the page, or None."""
        if self.station is None:
            return None
        message, at, skew = self.station
        now = time.monotonic() if now is None else now
        return console_arm.station_summary(message, now - at, skew)

    def _on_detections(self, message):
        self.detections = (time.monotonic(), [
            {
                'label': o.label,
                'confidence': round(float(o.confidence), 2),
                'depth_m': round(float(o.position.x), 3),
                'lateral_m': round(float(o.position.y), 3),
            }
            for o in message.objects
        ])

    def _on_approach(self, message):
        self.approach_on = bool(message.data)

    def _on_stop_active(self, message):
        self.stop_active = bool(message.data)

    def _on_estop(self, message):
        self.estop = bool(message.data)

    def _on_status(self, message):
        with self.lock:
            self.status = message

    def _on_log(self, message):
        if message.level >= Log.INFO:
            level = ('ERROR' if message.level >= Log.ERROR else
                     'WARN' if message.level >= Log.WARN else 'INFO')
            self.probe.log(message.name, level, message.msg, time.time())
        if message.name in LOGGED_NODES and message.level >= Log.INFO:
            with self.lock:
                self._event(level, message.name, message.msg)
                if message.name == 'voice_node':
                    note_voice(self.voice, message.msg)

    def _event(self, level, source, text):
        """Add a line to the page's log. Call with the lock held."""
        self.event_count += 1
        self.events.append({
            'id': self.event_count, 'time': time.time(),
            'level': level, 'source': source, 'text': text,
        })

    def _refresh(self):
        self.running = dict(self.get_node_names_and_namespaces())
        self.nodes = set(self.running)
        self.addresses = local_addresses()
        for node, names in self.wanted.items():
            client = self.getters[node]
            if not client.service_is_ready():
                for name in names:
                    self.remote[node, name] = None
                continue
            future = client.call_async(GetParameters.Request(names=names))
            future.add_done_callback(
                lambda done, node=node, names=names:
                self._on_parameters(node, names, done)
            )

    def _on_parameters(self, node, names, future):
        try:
            values = future.result().values
        except Exception:  # noqa: B902  the node went away
            return
        for name, value in zip(names, values):
            self.remote[node, name] = rclpy.parameter.parameter_value_to_python(
                value
            )

    # ---- the checks --------------------------------------------------

    def _topic(self, topic, now):
        """Return (status, detail) for a topic that should keep coming."""
        arrivals = self.arrivals[topic]
        age = arrivals.age(now)
        if age is None:
            return 'off', 'no data'
        if age > STALE_S:
            return 'error', f'no data for {age:.0f} s'
        return 'ok', f'{arrivals.rate(now):.0f} Hz'

    def checks(self):
        """Return the state of every device and module."""
        now = time.monotonic()
        devices = usb_devices()
        hardware, software = [], []

        def add(group, key, name, status, detail, hint=''):
            group.append({
                'id': key, 'name': name, 'status': status,
                'detail': detail, 'hint': hint,
            })

        def path_check(key, name, parameter, hint):
            path = str(self.get_parameter(parameter).value)
            if not os.path.exists(path):
                add(hardware, key, name, 'error', 'not connected', hint)
            elif not os.access(path, os.R_OK | os.W_OK):
                add(hardware, key, name, 'warn', 'connected, no read/write permission', hint)
            else:
                add(hardware, key, name, 'ok', 'connected', path)

        path_check('wheel_serial', 'Wheel servo serial port', 'wheel_port',
                   'Check the servo driver board USB cable')
        path_check('mouse_dev', 'Optical mouse (odometry)', 'mouse_device',
                   'Install config/99-mlkdrg-odom-mouse.rules, then replug')

        oak = find_usb(devices, *OAK_USB)
        add(hardware, 'oak_usb', 'OAK-D camera',
            'ok' if oak else 'error',
            (oak['product'] or 'connected') if oak else 'not connected',
            '' if oak else 'Check the camera USB 3 cable')

        mic = find_usb(devices, *MIC_USB)
        if mic is None:
            add(hardware, 'mic_usb', 'reSpeaker microphone array', 'error',
                'not connected', 'Check the microphone USB cable')
        else:
            try:
                node = '/dev/bus/usb/{:03d}/{:03d}'.format(
                    int(mic['busnum']), int(mic['devnum'])
                )
                allowed = os.access(node, os.R_OK | os.W_OK)
            except ValueError:
                allowed = False
            if allowed:
                add(hardware, 'mic_usb', 'reSpeaker microphone array', 'ok',
                    'connected')
            else:
                add(hardware, 'mic_usb', 'reSpeaker microphone array', 'warn',
                    'connected, cannot read the sound direction',
                    'Install config/99-mlkdrg-respeaker.rules, then replug')

        if (self.arm_mode in ('remote', 'local')
                or self.station is not None):
            head = self.arrivals['/arm/head/image/compressed']
            for row in console_arm.checks(
                    self.station_summary(now),
                    str(self.get_parameter('arm_host').value),
                    self.pinger.ok, head.rate(now),
                    local=self.arm_mode == 'local',
                    head_wanted=self.head_wanted):
                add(hardware, *row)

        def running(ready, detail='running'):
            return ('ok', detail) if ready else ('off', 'not started')

        add(software, 'task_manager', 'Task Manager',
            *running(self.submit_client.service_is_ready()))
        add(software, 'move_to', 'MoveTo server (turns / navigation)',
            *running(self.move_to.server_is_ready()))

        status, detail = self._topic('/wheel/odom', now)
        armed = self.remote.get(('omni_drive', 'enable_hardware'))
        if status == 'ok':
            detail += ', motors enabled' if armed else ', dry run (no motor writes)'
        add(software, 'base', 'Base drive /wheel/odom', status, detail)
        add(software, 'mouse_odom', 'Mouse odometry /mouse/odom',
            *self._topic('/mouse/odom', now))
        compass = self.compass_state(now)
        add(software, 'compass', 'Phone compass /phone/imu',
            compass['status'], compass['detail'],
            hint='Without the compass, turns rely on wheel odometry only')
        bno = self.bno_state(now)
        add(software, 'bno', 'BNO08x compass /bno/imu',
            bno['status'], bno['detail'], hint=bno.get('hint', ''))
        add(software, 'camera', 'OAK-D image /oak/rgb',
            *self._topic('/oak/rgb/camera_info', now))
        add(software, 'localization', 'RTAB-Map localization',
            *self.localization_check(now))

        simulated = self.remote.get(('move_to_server', 'simulate_navigation'))
        if simulated:
            add(software, 'navigation', 'Waypoint navigation', 'ok',
                'simulated (no motion)')
        else:
            add(software, 'navigation', 'Waypoint navigation (Nav2)',
                *running(self.nav2.server_is_ready()))

        add(software, 'arm_server', 'Arm server /manipulation/execute',
            *running(self.arm.server_is_ready(),
                     'simulated' if 'sim_robot' in self.nodes
                     else 'running'))
        status, detail = self._topic('/robot/state', now)
        state = self.robot_state
        if status == 'ok' and state is not None:
            detail = f'tray {state.tray_state}'
            if state.safety_ok_valid and not state.safety_ok:
                status, detail = 'error', 'safety fault (safety_ok = false)'
        add(software, 'robot_state', 'Robot state /robot/state',
            status, detail)
        add(software, 'voice', 'Voice node',
            *running('voice_node' in self.nodes))
        gaze = self.gaze_state(now)
        add(software, 'gaze', 'Gaze (where the user looks)',
            gaze['status'], gaze['detail'], hint=gaze['hint'])
        return {'hardware': hardware, 'software': software}

    # ---- switches ----------------------------------------------------

    def _owned(self, key):
        """Return whether the process this node started is still alive."""
        with self.lock:
            child = self.children.get(key)
        return child is not None and child.poll() is None

    def compass_state(self, now):
        """Return the compass's status, detail and the phone's address."""
        running = 'phone_compass' in self.nodes or self._owned('compass')
        topic_status, rate = self._topic('/phone/imu', now)
        if not running and topic_status != 'ok':
            return {'status': 'off', 'detail': 'off', 'phone': '',
                    'port': COMPASS_PORT, 'connected': False}
        report = None
        if self.compass and now - self.compass[0] < 3.0:
            report = self.compass[1]
        port = report['port'] if report else COMPASS_PORT
        if report is None:
            # Starting, or a compass node that does not report.
            if topic_status == 'ok':
                return {'status': 'ok', 'detail': f'connected, {rate}',
                        'phone': '', 'port': port, 'connected': True}
            return {'status': 'warn', 'detail': 'waiting for phone data',
                    'phone': '', 'port': port, 'connected': False}
        age = report['packet_age_s']
        if age is None or age > 2.0:
            detail = 'waiting for phone data: none received yet' if age is None else (
                f'no phone data for {age:.0f} s')
            if report['ignored_sender']:
                detail += (f' (data from {report["ignored_sender"]} ignored, '
                           f'only {report["phone_ip"]} is accepted)')
            return {'status': 'warn', 'detail': detail, 'phone': '',
                    'port': port, 'connected': False}
        used = report['used_age_s']
        if used is None or used > 2.0:
            return {
                'status': 'warn',
                'detail': 'phone connected, but the magnetic field is '
                          'disturbed; readings are not used'
                          f' (|B| = {report["field_ut"]} uT)',
                'phone': report['sender'], 'port': port, 'connected': True,
            }
        detail = 'connected'
        if topic_status == 'ok':
            detail += f', {rate}'
        if report['bearing_deg'] is not None:
            detail += f', robot heading {report["bearing_deg"]:.0f} deg'
        return {'status': 'ok', 'detail': detail, 'phone': report['sender'],
                'port': port, 'connected': True}

    def gaze_state(self, now):
        """
        Return gaze_node's state for the page.

        ``status``/``detail``/``hint`` as for the checks, plus
        ``running``, ``use_gaze`` (the voice node asks gaze), ``session``
        (idle / acquiring / running / releasing / error: whether the
        camera is lent to gaze), ``table`` (looked at now), ``page``.
        """
        running = 'gaze_node' in self.nodes or self._owned('gaze')
        report = None
        if self.gaze and now - self.gaze[0] < 3.0:
            report = self.gaze[1]
        use_gaze = self.remote.get(('voice_node', 'use_gaze'))
        state = {
            'running': running, 'use_gaze': use_gaze,
            'session': report.get('session', '') if report else '',
            'table': (report.get('table') or '') if report else '',
            'via_robot': bool(report.get('via_robot')) if report else False,
            'person': bool(report.get('person')) if report else False,
            'fps': report.get('fps') if report else None,
            'page': report.get('page', '') if report else '',
            # Where the eyes (or the head) point, from gaze_node.
            'source': (report.get('source') or '') if report else '',
            'yaw': report.get('yaw') if report else None,
            'pitch': report.get('pitch') if report else None,
            'raw': (report.get('raw') or '') if report else '',
            'name': (report.get('name') or '') if report else '',
            # always / on_demand (its own OAK-D) or lent (navigation's).
            'mode': (report.get('mode') or 'lent') if report else '',
            'device': (report.get('device') or '') if report else '',
            'usb_speed': (report.get('usb_speed') or '') if report else '',
            'hint': '',
        }
        if not running:
            state.update(status='off', detail='off')
        elif report is None:
            state.update(status='warn', detail='starting (loading models)')
        elif report.get('problem'):
            state.update(
                status='error', detail=report['problem'],
                hint='An older gaze program still holds the port: stop it '
                     '(kill -INT its gaze_node); gaze starts by itself '
                     'within 5 s' if 'is taken by' in report['problem']
                else 'Install gaze: venv/bin/python -m pip install '
                     'mediapipe==1.1.1, then venv/bin/python '
                     'gaze/download_models.py (code/gaze/README.md#ros-integration, Setup)')
        elif state['session'] == 'error':
            state.update(
                status='error', detail='could not open the camera',
                hint='Check that the camera driver let go of the OAK-D '
                     '(/oak/stop_camera); see the gaze_node log'
                if state['mode'] == 'lent' else
                'Check that the gaze OAK-D (plugged in directly, serial '
                'in oak_devices.py) is connected; see the gaze_node log')
        elif 'voice_node' in self.nodes and use_gaze is False:
            state.update(
                status='warn', detail='voice node does not ask gaze',
                hint='Switch gaze off and on again here, or start with '
                     '--gaze')
        elif state['mode'] == 'lent':
            state.update(status='ok', detail={
                'idle': 'ready: camera with navigation',
                'acquiring': 'taking the camera from navigation',
                'running': 'watching: camera lent to gaze',
                'releasing': 'giving the camera back to navigation',
            }.get(state['session'], state['session'] or 'ready'))
        else:
            state.update(status='ok', detail={
                'idle': 'ready: opens its camera while the robot listens',
                'acquiring': 'opening the gaze camera',
                'running': 'watching: own camera, always on'
                if state['mode'] == 'always' else 'watching: own camera',
                'releasing': 'closing the gaze camera',
            }.get(state['session'], state['session'] or 'ready'))
            if report.get('slow_link'):
                state.update(
                    status='warn',
                    hint=f'{report["slow_link"]}: too slow for both cameras '
                         'at once, so gaze watches only while the robot '
                         'listens. Plug the cameras into USB 3 ports')
        return state

    def load_state(self):
        """Return the CPU share and memory use, read at most each second."""
        when, state = self.load_now
        if time.monotonic() - when >= LOAD_EVERY_S:
            state = self.load.read()
            self.load_now = (time.monotonic(), state)
        return state

    def gaze_jpeg(self, panel):
        """
        Return gaze.py's latest picture of a panel as JPEG bytes, or None.

        ``camera`` is the camera with the face and the gaze drawn on it,
        ``field`` the room from above with the tables and the ray.
        """
        if panel not in GAZE_PANELS or not self.gaze:
            return None
        page = self.gaze[1].get('page') or ''
        if not page.startswith('http://127.0.0.1:'):
            return None
        try:
            with urllib.request.urlopen(
                    f'{page}/frame/{panel}', timeout=1.0) as reply:
                # An older gaze.py answers any path with its page.
                if reply.headers.get_content_type() != 'image/jpeg':
                    return None
                return reply.read()
        except (OSError, urllib.error.URLError):
            return None

    def bno_state(self, now):
        """Return the BNO08x compass's status, detail and info."""
        running = 'esp32_imu' in self.nodes or self._owned('bno')
        topic_status, rate = self._topic('/bno/imu', now)
        report = None
        if self.bno and now - self.bno[0] < 3.0:
            report = self.bno[1]
        port = report['port'] if report else '—'
        info = [['Port', port]]
        if not running and topic_status != 'ok':
            return {'status': 'off', 'detail': 'off', 'info': info}
        if report is None:
            if topic_status == 'ok':
                return {'status': 'ok', 'detail': f'connected, {rate}',
                        'info': info}
            return {'status': 'warn', 'detail': 'starting', 'info': info}
        accuracy = report['accuracy']
        info += [
            ['Accuracy', '—' if accuracy is None else f'{accuracy} / 3'],
            ['Heading axis', '+' + report['axis'].upper()],
        ]
        if not report['open']:
            return {'status': 'error',
                    'detail': f'cannot open the serial port: '
                              f'{report["error"]}',
                    'hint': 'Check the ESP32 USB cable',
                    'info': info}
        age = report['reading_age_s']
        if age is None or age > 2.0:
            detail = ('port open, no readings yet' if age is None
                      else f'no readings for {age:.0f} s')
            if report['log']:
                detail += f' (board: {report["log"]})'
            return {'status': 'warn', 'detail': detail,
                    'hint': 'Check the GY-BNO08X wiring to the ESP32',
                    'info': info}
        if report['bearing_deg'] is None:
            return {'status': 'warn',
                    'detail': 'heading axis points up or down; no heading',
                    'hint': 'Mount the board with its heading axis level',
                    'info': info}
        used = report['used_age_s']
        if used is None or used > 2.0:
            return {'status': 'warn',
                    'detail': f'magnetometer accuracy {accuracy}/3, below '
                              f'{report["min_accuracy"]}; readings are not '
                              'used',
                    'hint': 'Move the board in a figure 8 to calibrate it',
                    'info': info}
        detail = (f'connected, {report["rate_hz"]:.0f} Hz, robot heading '
                  f'{report["bearing_deg"]:.0f} deg, accuracy {accuracy}/3')
        result = {'status': 'ok', 'detail': detail, 'info': info}
        if accuracy is not None and accuracy < 2:
            result['hint'] = ('Low accuracy: move the board in a figure 8 '
                              'to calibrate the magnetometer')
        return result

    def turn_heading_state(self):
        """Return what corrects turns now, and whether it may change."""
        current = self.remote.get(('move_to_server', 'turn_heading'))
        return {
            'current': current or '',
            'available': self.set_move_params.service_is_ready(),
            'idle': not (self._task_running() or self._going_now()),
            'choices': [{'id': key, 'name': name}
                        for key, (name, _) in TURN_HEADINGS.items()],
        }

    def set_turn_heading(self, body):
        """
        Choose what corrects the heading in turns. Returns a reply.

        Only while idle: no task, no drive from the page (the MoveTo
        server also refuses while a goal runs). A compass's node is
        started when it is not running yet.
        """
        source = str(body.get('source', ''))
        if source not in TURN_HEADINGS:
            return {'ok': False, 'error': 'UNKNOWN_TURN_HEADING'}
        if self._task_running() or self._going_now():
            return {'ok': False, 'error': 'BUSY'}
        if not self.set_move_params.service_is_ready():
            return {'ok': False, 'error': 'MOVE_TO_UNAVAILABLE'}
        name, needs = TURN_HEADINGS[source]
        if needs is not None:
            started = self.switch({'id': needs, 'on': True})
            if not started['ok']:
                return started
        response = self._call(self.set_move_params, SetParameters.Request(
            parameters=[Parameter(
                'turn_heading', Parameter.Type.STRING, source,
            ).to_parameter_msg()]
        ))
        if response is None:
            return {'ok': False, 'error': 'MOVE_TO_UNAVAILABLE'}
        result = response.results[0]
        if not result.successful:
            return {'ok': False,
                    'error': f'TURN_HEADING_REFUSED: {result.reason}'}
        self.remote['move_to_server', 'turn_heading'] = source
        self._note('INFO', f'Turn heading: {name}')
        return {'ok': True}

    def switches(self):
        """Return the state of every switch on the page."""
        now = time.monotonic()
        result = []
        for key, switch in SWITCHES.items():
            owned = self._owned(key)
            running = switch['node'] in self.nodes
            entry = {
                'id': key, 'name': switch['name'],
                'on': owned or running,
                # Running, but not ours to stop.
                'locked': running and not owned,
                'status': 'ok' if running else 'warn' if owned else 'off',
                'detail': ('running' if running else
                           'starting' if owned else 'off'),
                'info': [],
            }
            if key == 'compass':
                compass = self.compass_state(now)
                entry['status'] = compass['status']
                entry['detail'] = compass['detail']
                target = '   '.join(
                    f'{address}:{compass["port"]} ({interface})'
                    for interface, address in self.addresses
                ) or 'no network address'
                entry['info'] = [
                    ['This PC', target],
                    ['Phone', compass['phone'] or '—'],
                    ['Link', 'connected' if compass['connected']
                     else 'not connected'],
                ]
                if entry['on'] and not compass['connected']:
                    entry['hint'] = ('In the Phone IMU app, set the target to the '
                                     'address and port above; the phone and the robot '
                                     'must be on the same network')
            if key == 'gaze':
                gaze = self.gaze_state(now)
                entry['status'] = gaze['status']
                entry['detail'] = gaze['detail']
                entry['info'] = [
                    ['Voice asks gaze', {True: 'yes', False: 'no'}.get(
                        gaze['use_gaze'], '—')],
                    ['Looking at', gaze['table'] or '—'],
                    ['Camera', {'always': 'own OAK-D, always on',
                                'on_demand': 'own OAK-D, while listening',
                                'lent': "navigation's OAK-D, lent"}.get(
                        gaze['mode'], '—') + (
                        f' · {gaze["usb_speed"]}' if gaze['usb_speed']
                        else '')],
                ]
                if gaze['hint']:
                    entry['hint'] = gaze['hint']
                elif not gaze['running']:
                    entry['hint'] = (
                        'Gaze has its own OAK-D (plugged in directly) and '
                        'sees where the user looks while giving a command: '
                        'the light switch, the pick-from table, the box or '
                        'the rubbish bin. A look chooses the task when the '
                        'words do not. Needs the voice node')
            if key == 'bno':
                bno = self.bno_state(now)
                entry['status'] = bno['status']
                entry['detail'] = bno['detail']
                entry['info'] = bno['info']
                if bno.get('hint'):
                    entry['hint'] = bno['hint']
            if entry['locked']:
                entry['locked_reason'] = 'Started by the launch file; cannot be switched off here'
            result.append(entry)
        return result

    def switch(self, body):
        """Start or stop a module. Returns a reply dict."""
        key = str(body.get('id', ''))
        switch = SWITCHES.get(key)
        if switch is None:
            return {'ok': False, 'error': 'UNKNOWN_SWITCH'}
        owned = self._owned(key)
        if body.get('on'):
            if owned or switch['node'] in self.nodes:
                return {'ok': True}
            if switch.get('launch'):
                if not (os.environ.get('DISPLAY')
                        or os.environ.get('WAYLAND_DISPLAY')):
                    return {'ok': False, 'error': 'NO_DISPLAY'}
                ros2 = shutil.which('ros2')
                if ros2 is None:
                    return {'ok': False, 'error': 'ros2 not found'}
                command = [ros2, 'launch', 'mlkdrg_control',
                           *switch['launch']]
            else:
                command = [str(
                    Path(get_package_prefix('mlkdrg_control')) / 'lib'
                    / 'mlkdrg_control' / switch['executable']
                )]
            if switch.get('params_file'):
                share = Path(get_package_share_directory('mlkdrg_control'))
                command += ['--ros-args', '--params-file',
                            str(share / switch['params_file'])]
            if key == 'gaze':
                command += ['--ros-args', *self._gaze_args()]
            try:
                # Its own session: Ctrl+C on the launch must not reach it
                # twice, once from the terminal and once from us.
                child = subprocess.Popen(
                    command, start_new_session=True,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            except OSError as error:
                return {'ok': False, 'error': str(error)}
            with self.lock:
                self.children[key] = child
            self._note('INFO', f'Started {switch["name"]}')
            return self._voice_flag(switch, True)
        if not owned:
            if switch['node'] in self.nodes:
                return {'ok': False, 'error': 'NOT_OWNED'}
            return {'ok': True}
        # The voice stops asking first, then the node goes.
        reply = self._voice_flag(switch, False)
        self._stop_child(key)
        self._note('INFO', f'Stopped {switch["name"]}')
        return reply

    def _gaze_args(self):
        """Return gaze_node's ROS arguments, as task_manager.launch.py gives."""
        # The workspace venv has DepthAI and MediaPipe (code/gaze/README.md#ros-integration).
        python = (Path(get_package_prefix('mlkdrg_control')).parent.parent
                  / 'venv' / 'bin' / 'python')
        written, _ = self._waypoint_files()
        return ['-p', f'gaze_python:={python if python.exists() else "python3"}',
                '-p', f'waypoint_file:={written}']

    def _voice_flag(self, switch, value):
        """Set the voice node's flag for a switch (gaze). Returns a reply."""
        name = switch.get('voice_flag')
        if not name:
            return {'ok': True}
        if 'voice_node' not in self.nodes:
            # Nothing to tell; the voice node starts with its own value.
            return {'ok': True, 'voice': False}
        response = self._call(self.set_voice_params, SetParameters.Request(
            parameters=[Parameter(name, Parameter.Type.BOOL, value)
                        .to_parameter_msg()]))
        if response is None:
            return {'ok': False, 'error': 'VOICE_NODE_UNAVAILABLE'}
        result = response.results[0]
        if not result.successful:
            return {'ok': False,
                    'error': result.reason or 'PARAMETER_REJECTED'}
        self.remote['voice_node', name] = value
        self._note('INFO', f'Voice node: {name} = {value}')
        return {'ok': True, 'voice': True}

    def _stop_child(self, key):
        with self.lock:
            child = self.children.pop(key, None)
        if child is None or child.poll() is not None:
            return
        # The whole session: a ros2 launch child has its nodes under it,
        # and killing only the launch would leave them running.
        self._signal_group(child, signal.SIGINT)
        try:
            child.wait(5.0)
        except subprocess.TimeoutExpired:
            self._signal_group(child, signal.SIGKILL)
            child.wait()

    @staticmethod
    def _signal_group(child, sig):
        try:
            os.killpg(child.pid, sig)
        except ProcessLookupError:
            pass

    def stop_children(self):
        """Stop every module this node started."""
        for key in list(self.children):
            self._stop_child(key)

    # ---- the map and its waypoints ------------------------------------

    def _on_grid(self, kind, topic, message):
        info = message.info
        if info.width == 0 or info.height == 0:
            return
        with self.lock:
            self.grid_count += 1
            self.grids[kind] = {
                'version': self.grid_count, 'topic': topic,
                'width': info.width, 'height': info.height,
                'resolution': info.resolution,
                'origin': [info.origin.position.x, info.origin.position.y],
                'cells': bytes(message.data), 'png': None,
                'arrived': time.monotonic(),
            }

    def _grid(self, kind):
        """Return the latest map or costmap, or None when there is none."""
        with self.lock:
            grid = self.grids[kind]
        if grid is None:
            return None
        # The map is published once; a costmap that stopped coming is of
        # a stack that has stopped.
        age = time.monotonic() - grid['arrived']
        if kind == 'costmap' and age > COSTMAP_STALE_S:
            return None
        return grid

    def grid_png(self, kind):
        """Return the map or the costmap as a PNG, or None without one."""
        grid = self._grid(kind)
        if grid is None:
            return None
        if grid['png'] is None:
            encode = (map_view.grid_png if kind == 'map'
                      else map_view.costmap_png)
            grid['png'] = encode(grid['width'], grid['height'], grid['cells'])
        return grid['png']

    def robot_pose(self):
        """Return where the robot is in the map, or None if unknown."""
        try:
            found = self.tf_buffer.lookup_transform(
                str(self.get_parameter('map_frame').value),
                str(self.get_parameter('base_frame').value),
                rclpy.time.Time(),
            )
        except TransformException:
            return None
        stamp = rclpy.time.Time.from_msg(found.header.stamp)
        age = (self.get_clock().now() - stamp).nanoseconds * 1e-9
        if age > 2.0:
            return None     # the last pose of a stack that has stopped
        q = found.transform.rotation
        return {
            'x': found.transform.translation.x,
            'y': found.transform.translation.y,
            'yaw_degrees': math.degrees(math.atan2(
                2.0 * (q.w * q.z + q.x * q.y),
                1.0 - 2.0 * (q.y * q.y + q.z * q.z),
            )),
        }

    def _waypoint_files(self):
        """Return (the file the page writes, the file to start it from)."""
        configured = str(self.get_parameter('waypoint_file').value)
        packaged = str(
            Path(get_package_share_directory('mlkdrg_control'))
            / 'config' / 'waypoints.yaml'
        )
        return configured or map_sets.resolve()['waypoints'], packaged

    def map_state(self):
        """Return the map, the robot and the waypoints for the page."""
        def described(kind):
            grid = self._grid(kind)
            return None if grid is None else {
                key: grid[key] for key in (
                    'version', 'topic', 'width', 'height', 'resolution',
                    'origin',
                )
            }

        written, packaged = self._waypoint_files()
        # Until the page has written its file, show what navigation reads.
        source = written if os.path.exists(written) else packaged
        with self.lock:
            going = self.going and {
                key: self.going[key]
                for key in ('name', 'stage', 'distance_m', 'done', 'error')
            }
        return {
            'going': going,
            'sets': {
                'current': map_sets.name_of(written),
                'names': [
                    {'name': name, 'has_map': os.path.exists(
                        map_sets.resolve(name)['database'])}
                    for name in map_sets.names()
                ],
                'live': self.load_database.service_is_ready(),
            },
            'grid': described('map'),
            'costmap': described('costmap'),
            'robot': self.robot_pose(),
            'waypoints': map_view.load_waypoints(source),
            'waypoint_file': written,
        }

    def waypoint(self, body):
        """Set or clear one waypoint from the page. Returns a reply."""
        name = str(body.get('name', ''))
        if name not in {entry['id'] for entry in map_view.waypoint_table()}:
            return {'ok': False, 'error': 'UNKNOWN_WAYPOINT'}
        pose = None
        if not body.get('clear'):
            pose = [body.get(key) for key in ('x', 'y', 'yaw_degrees')]
            if not all(
                isinstance(value, (int, float))
                and not isinstance(value, bool) and math.isfinite(value)
                for value in pose
            ):
                return {'ok': False, 'error': 'BAD_WAYPOINT_VALUE'}
        written, packaged = self._waypoint_files()
        try:
            map_view.save_waypoint(written, name, pose, seed=packaged)
        except OSError as error:
            return {'ok': False, 'error': f'{written}: {error.strerror}'}
        if pose is None:
            self._note('INFO', f'Waypoint {name} cleared')
        else:
            self._note('INFO', 'Waypoint {} set to x {:.2f}, y {:.2f}, '
                               'facing {:.0f} deg'.format(name, *pose))
        return {'ok': True}

    def _task_running(self):
        """Return whether the Task Manager is in the middle of something."""
        with self.lock:
            state = self.status.state if self.status else ''
        return (self.submit_client.service_is_ready()
                and state not in ('', 'IDLE'))

    def _going_now(self):
        with self.lock:
            return self.going is not None and not self.going['done']

    def go(self, body):
        """
        Drive to a waypoint, or stop that drive. Returns a reply.

        ``name``: a waypoint. ``turn``: degrees to turn in place,
        counter-clockwise positive. ``x``, ``y``, ``yaw_degrees``: a pose
        in the map frame. ``stop``: end the drive this started.

        A waypoint whose place has an object the detector knows and a
        saved distance is followed by the fine positioning there
        (``/object_approach/align``), as a task does: the base strafes
        and drives to the saved distance without turning, so it keeps the
        waypoint's heading. ``align: false`` skips it.
        """
        if body.get('stop'):
            with self.lock:
                going = self.going
            if going is None or going['done']:
                return {'ok': True}
            going['stopping'] = True
            if going['handle'] is not None:
                going['handle'].cancel_goal_async()
            self._note('INFO', f'Stopping the drive to {going["name"]}')
            return {'ok': True}

        target = {'target_type': 'WAYPOINT'}
        align_at = None
        try:
            if 'turn' in body:
                degrees = float(body['turn'])
                if not 0 < abs(degrees) <= MAX_TURN_DEG:
                    raise ValueError
                name = f'turn {degrees:+.0f}°'
                target = {'target_type': 'TURN', 'yaw_degrees': degrees}
            elif 'x' in body:
                target = {'target_type': 'POSE', 'x': float(body['x']),
                          'y': float(body['y']),
                          'yaw_degrees': float(body.get('yaw_degrees', 0))}
                if not all(math.isfinite(target[k])
                           for k in ('x', 'y', 'yaw_degrees')):
                    raise ValueError
                name = f'({target["x"]:.2f}, {target["y"]:.2f})'
            else:
                name = str(body.get('name', ''))
                written, _ = self._waypoint_files()
                if name not in map_view.load_waypoints(written):
                    return {'ok': False, 'error': 'WAYPOINT_NOT_SET'}
                target['waypoint'] = name
                if body.get('align', True):
                    align_at = self._align_slot(name)
        except (TypeError, ValueError, KeyError):
            return {'ok': False, 'error': 'BAD_WAYPOINT_VALUE'}
        if self._task_running():
            return {'ok': False, 'error': 'BUSY'}
        if not self.move_to.server_is_ready():
            return {'ok': False, 'error': 'MOVE_TO_UNAVAILABLE'}
        with self.lock:
            if self.going is not None and not self.going['done']:
                return {'ok': False, 'error': 'ALREADY_GOING'}
            self.go_count += 1
            going = self.going = {
                'name': name, 'stage': 'SENDING', 'distance_m': None,
                'done': False, 'error': '', 'handle': None,
                'stopping': False, 'align': align_at is not None,
            }
        goal = MoveTo.Goal(
            task_id='debug_console',
            command_id=f'console_{self.go_count:03d}', **target,
        )

        def finish(error):
            with self.lock:
                going['done'], going['error'] = True, error
            if error:
                self._note('WARN', f'Drive to {name} ended: {error}')
            else:
                self._note('INFO', f'Arrived at {name}')

        def on_feedback(message):
            feedback = message.feedback
            going['stage'] = feedback.stage
            going['distance_m'] = (
                float(feedback.distance_remaining_m)
                if feedback.stage == 'MOVING' else None
            )

        def ended(result):
            return '' if result.success else (
                'stopped' if going['stopping']
                else result.error or 'FAILED'
            )

        def on_align_result(done):
            error = ended(done.result().result)
            finish(error and f'fine positioning: {error}')

        def on_align_accepted(done):
            handle = done.result()
            if not handle.accepted:
                finish('fine positioning: the server is busy')
                return
            going['handle'] = handle
            if going['stopping']:
                handle.cancel_goal_async()
            handle.get_result_async().add_done_callback(on_align_result)

        def on_result(done):
            error = ended(done.result().result)
            if error or align_at is None:
                finish(error)
                return
            if not self.approach.server_is_ready():
                finish('fine positioning: the server is not running')
                return
            going['stage'], going['distance_m'] = 'ALIGNING', None
            self._note('INFO', f'At {name}: fine positioning on the object')
            self.approach.send_goal_async(ApproachObject.Goal(
                task_id='debug_console', command_id=goal.command_id,
                waypoint=align_at,
            )).add_done_callback(on_align_accepted)

        def on_accepted(done):
            handle = done.result()
            if not handle.accepted:
                finish('the MoveTo server is busy')
                return
            going['handle'] = handle
            if going['stopping']:
                handle.cancel_goal_async()
            handle.get_result_async().add_done_callback(on_result)

        self.move_to.send_goal_async(
            goal, feedback_callback=on_feedback
        ).add_done_callback(on_accepted)
        self._note('INFO', f'Driving to {name}')
        return {'ok': True}

    def map_set(self, body):
        """Change to another map set. Returns a reply dict."""
        try:
            chosen = map_sets.resolve(str(body.get('name', '')))
        except ValueError:
            return {'ok': False, 'error': 'UNKNOWN_MAP_SET'}
        if chosen['name'] not in map_sets.names():
            return {'ok': False, 'error': 'UNKNOWN_MAP_SET'}
        if self._task_running() or self._going_now():
            return {'ok': False, 'error': 'BUSY'}
        live = self.load_database.service_is_ready()
        if live:
            if not os.path.exists(chosen['database']):
                # RTAB-Map would create an empty database and start
                # localizing in nothing.
                return {'ok': False, 'error': 'MAP_SET_HAS_NO_MAP'}
            # Forget the old set's pictures first: RTAB-Map may publish
            # the new map before its service call returns.
            with self.lock:
                previous = self.grids
                self.grids = {'map': None, 'costmap': None}
                self.localized_at = None   # a new map: find it again
            response = self._call(
                self.load_database,
                LoadDatabase.Request(
                    database_path=chosen['database'], clear=False
                ),
                LOAD_TIMEOUT_S,
            )
            if response is None:
                with self.lock:
                    for kind, grid in previous.items():
                        self.grids[kind] = self.grids[kind] or grid
                return {'ok': False, 'error': 'RTABMAP_DID_NOT_ANSWER'}
        # The MoveTo server was given the old set's file by its launch.
        if self.set_move_params.service_is_ready():
            self._call(self.set_move_params, SetParameters.Request(
                parameters=[Parameter(
                    'waypoint_file', Parameter.Type.STRING,
                    chosen['waypoints'],
                ).to_parameter_msg()]
            ))
        map_sets.prepare(chosen['name'])
        self.set_parameters([Parameter(
            'waypoint_file', Parameter.Type.STRING, chosen['waypoints']
        )])
        map_sets.set_active(chosen['name'])
        self._note('INFO', f'Map set {chosen["name"]}: ' + (
            'loaded into RTAB-Map' if live
            else 'chosen; RTAB-Map is not running, so it loads at the '
                 'next launch'
        ))
        return {'ok': True, 'live': live}

    # ---- navigation speed ----------------------------------------------

    def _publish_speed_limit(self):
        message = SpeedLimit()
        message.header.stamp = self.get_clock().now().to_msg()
        message.percentage = True
        with self.lock:
            message.speed_limit = self.nav_speed
        self.speed_limit_pub.publish(message)

    def clear_costmaps(self, body):
        """
        Wipe every Nav2 costmap's live obstacles. Returns a reply.

        Someone who stood in front of the camera stays an obstacle until
        the camera sees through that spot again; this forgets them at
        once. The costmaps refill from the saved map and the live camera
        within a second. Every ClearEntireCostmap service is called
        (global, local, and the mapping costmap when mapping), found by
        type so the namespaces need not be known here.
        """
        del body
        names = sorted(
            name for name, types in self.get_service_names_and_types()
            if 'nav2_msgs/srv/ClearEntireCostmap' in types
        )
        if not names:
            return {'ok': False, 'error': 'NO_COSTMAP'}
        cleared, failed = [], []
        for name in names:
            client = self.clear_clients.get(name)
            if client is None:
                client = self.create_client(ClearEntireCostmap, name)
                self.clear_clients[name] = client
            if not client.service_is_ready():
                client.wait_for_service(timeout_sec=1.0)
            reply = self._call(client, ClearEntireCostmap.Request())
            (failed if reply is None else cleared).append(name)
        self._note('WARN' if failed else 'INFO',
                   f'Costmaps cleared: {", ".join(cleared) or "none"}'
                   + (f'; no answer from {", ".join(failed)}'
                      if failed else ''))
        return {'ok': bool(cleared), 'cleared': cleared, 'failed': failed,
                'error': '' if cleared else 'NO_COSTMAP'}

    def set_nav_speed(self, body):
        """Set the navigation speed, in percent. Returns a reply."""
        try:
            percent = nav_speed_percent(body)
        except ValueError as error:
            return {'ok': False, 'error': f'BAD_NAV_SPEED: {error}'}
        with self.lock:
            self.nav_speed = percent
        self._publish_speed_limit()
        self._note('INFO', f'Navigation speed set to {percent:.0f} %')
        return {'ok': True, 'percent': percent}

    # ---- the odometry mode --------------------------------------------

    def _on_odom_mode(self, message):
        try:
            report = json.loads(message.data)
        except ValueError:
            return
        if isinstance(report, dict):
            with self.lock:
                self.odom = report

    def odom_state(self):
        """Return the odometry modes and the one the filter runs now."""
        with self.lock:
            report = dict(self.odom or {})
        return {
            # False: no odom_select node (EKF off, or an older launch).
            'available': bool(report)
            and self.odom_pub.get_subscription_count() > 0,
            'mode': report.get('mode', ''),
            'file': report.get('file', ''),
            'switching': bool(report.get('switching')),
            'running': bool(report.get('running')),
            'error': report.get('error', ''),
            'modes': odom_modes.choices(),
        }

    def set_odom(self, body):
        """Change what the odometry filter fuses. Returns a reply."""
        mode = str(body.get('mode', ''))
        if mode not in odom_modes.MODES:
            return {'ok': False, 'error': 'UNKNOWN_ODOM_MODE'}
        if self.odom_pub.get_subscription_count() == 0:
            return {'ok': False, 'error': 'NO_ODOM_SELECT'}
        # The filter is away for a second and comes back at the same pose;
        # not something to do under a robot that is navigating.
        if self._task_running():
            return {'ok': False, 'error': 'BUSY'}
        started_compass = False
        if odom_modes.MODES[mode]['compass'] \
                and SWITCHES['compass']['node'] not in self.nodes \
                and not self._owned('compass'):
            reply = self.switch({'id': 'compass', 'on': True})
            if not reply.get('ok'):
                return reply
            started_compass = True
        self.odom_pub.publish(String(data=mode))
        self._note('INFO', f'Odometry mode set to {mode}')
        return {'ok': True, 'mode': mode, 'started_compass': started_compass}

    def nav_speed_state(self):
        """Return the chosen speed and the controller's top speeds."""
        top = {
            axis: self.remote.get(('controller_server', f'FollowPath.{name}'))
            for axis, name in (('linear', 'desired_linear_vel'),
                               ('angular', 'rotate_to_heading_angular_vel'))
        }
        top['lateral'] = 0.0    # the path follower does not strafe
        with self.lock:
            percent = self.nav_speed
        return {
            'percent': percent,
            'min_percent': NAV_SPEED_MIN_PERCENT,
            'listening': self.speed_limit_pub.get_subscription_count() > 0,
            'top': top,
        }

    # ---- driving from the page ---------------------------------------

    def _drive_output(self):
        """Return (publisher, topic, whether anything listens to it)."""
        if self.drive_mux.get_subscription_count() > 0:
            return self.drive_mux, DRIVE_MUX_TOPIC, True
        return (self.drive_direct, DRIVE_TOPIC,
                self.drive_direct.get_subscription_count() > 0)

    def drive(self, body):
        """Take the velocity the page's keys ask for. Returns a reply."""
        try:
            velocity = drive_velocity(body)
        except ValueError as error:
            return {'ok': False, 'error': f'BAD_DRIVE_VALUE: {error}'}
        now = time.monotonic()
        with self.lock:
            if any(velocity):
                self.driving = (now + DRIVE_HOLD_S, velocity)
            elif self.driving is not None:
                # Keys released: end now, so the next tick stops the base.
                self.driving = (now, velocity)
        _, topic, listening = self._drive_output()
        return {'ok': True, 'topic': topic, 'listening': listening}

    def _drive_tick(self):
        """Publish the page's command while it is fresh, then one stop."""
        with self.lock:
            driving = self.driving
            if driving is None:
                return
            ended = time.monotonic() >= driving[0]
            if ended:
                self.driving = None
        message = Twist()
        if not ended:
            (message.linear.x, message.linear.y,
             message.angular.z) = driving[1]
        self._drive_output()[0].publish(message)

    def stop_driving(self):
        """Stop the base if the page was driving it."""
        with self.lock:
            driving, self.driving = self.driving, None
        if driving is not None:
            self._drive_output()[0].publish(Twist())

    # ---- camera pictures ----------------------------------------------

    def _camera_tick(self):
        """Subscribe to the camera the page asks for; drop it when idle."""
        camera = self.camera
        wanted = (camera['wanted']
                  if time.monotonic() < camera['until'] else '')
        if wanted == camera['source']:
            return
        if camera['subscription'] is not None:
            self.destroy_subscription(camera['subscription'])
        camera.update(source=wanted, subscription=None, message=None,
                      jpeg=None)
        if wanted:
            topic, kind, _ = console_camera.SOURCES[wanted]
            camera['subscription'] = self.create_subscription(
                CompressedImage if kind == 'compressed' else Image, topic,
                lambda message: camera.update(
                    message=message, jpeg=None, at=time.monotonic()),
                qos_profile_sensor_data,
            )

    def camera_jpeg(self, source):
        """
        Return the latest picture of a camera as JPEG bytes, or None.

        Asking keeps the camera subscribed for ``CAMERA_KEEP_S`` more
        seconds; the first answers are None until a picture has arrived.
        """
        if source not in console_camera.SOURCES:
            return None
        camera = self.camera
        camera['wanted'] = source
        camera['until'] = time.monotonic() + CAMERA_KEEP_S
        message = camera['message']
        if camera['source'] != source or message is None:
            return None
        if camera['jpeg'] is None:
            if console_camera.SOURCES[source][1] == 'compressed':
                camera['jpeg'] = bytes(message.data)
            else:
                camera['jpeg'] = console_camera.to_jpeg(
                    message.width, message.height, message.encoding,
                    message.step, message.data,
                )
        return camera['jpeg']

    def take_photo(self, body):
        """Save the camera's latest picture for training. Returns a reply."""
        try:
            name = console_camera.photo_object(body.get('object'))
        except ValueError as error:
            return {'ok': False, 'error': f'BAD_PHOTO_NAME: {error}'}
        camera = self.camera
        message = camera['message']
        if camera['source'] != 'rgb' or message is None:
            return {'ok': False, 'error': 'NO_CAMERA_PICTURE: show the '
                    'Camera view (not Detections) and wait for a picture'}
        if time.monotonic() - camera['at'] > PHOTO_MAX_AGE_S:
            return {'ok': False, 'error': 'CAMERA_PICTURE_OLD: the camera '
                    'has not sent a new picture'}
        path = console_camera.save_photo(
            PHOTO_ROOT, name, message.width, message.height,
            message.encoding, message.step, message.data,
        )
        if path is None:
            return {'ok': False, 'error': 'PHOTO_NOT_SAVED'}
        self.photo_counts = (0.0, {})       # count again at the next poll
        return {'ok': True, 'path': str(path), 'object': name}

    def photo_state(self):
        """Return where photos are saved and how many each object has."""
        when, counts = self.photo_counts
        if time.monotonic() - when > PHOTO_COUNT_S:
            counts = console_camera.photo_counts(PHOTO_ROOT)
            self.photo_counts = (time.monotonic(), counts)
        return {'root': str(Path(PHOTO_ROOT).expanduser()), 'counts': counts}

    def camera_sources(self):
        """Return the cameras the page can show: id, name, publishing."""
        return [
            {'id': key, 'name': name,
             'live': self.count_publishers(topic) > 0}
            for key, (topic, _kind, name) in console_camera.SOURCES.items()
        ]

    # ---- the arm, the detector, the tools ----------------------------

    def _slots_file(self):
        configured = str(self.get_parameter('slots_file').value)
        if configured:
            return configured
        return str(Path(get_package_share_directory('mlkdrg_control'))
                   / 'config' / 'align_slots.yaml')

    def prerequisites(self):
        """
        Return what the tasks need beyond running modules.

        The arm's part comes from the arm Jetson's status; the alignment's
        from its files, read at most every ``PREREQ_KEEP_S`` seconds.
        """
        read_at, value = self.prereq
        now = time.monotonic()
        if value is not None and now - read_at < PREREQ_KEEP_S:
            return self._without_arm_gaps(value)
        arm = console_arm.prerequisites(self.station_summary())
        folders = align_slots.model_folders(
            get_package_share_directory('mlkdrg_control'),
            Path(get_package_prefix('mlkdrg_control')).parent.parent,
        )
        slots = console_prereq.align_state(
            self._slots_file(), folders,
            str(self.get_parameter('reference_dir').value),
        )
        value = {
            'arm': arm,
            'slots': slots,
            'gaps': {
                task: console_prereq.task_gaps(steps, arm, slots)
                for task, steps in TASK_FLOWS.items()
            },
            # The same for a task sent to another place by location
            # (none by default): task -> {location: gaps}.
            'location_gaps': {
                task: {
                    location: console_prereq.task_gaps(
                        [(kind, waypoint if (kind, target)
                          == ('NAVIGATE', source) else target, name)
                         for kind, target, name in TASK_FLOWS[task]],
                        arm, slots)
                    for location, waypoint
                    in map_view.location_waypoints().items()
                }
                for task, source in LOCATION_STEPS.items()
            },
        }
        self.prereq = (now, value)
        return self._without_arm_gaps(value)

    def _without_arm_gaps(self, value):
        """
        Hide taught-motion requirements when the arm is skipped or simulated.

        ``sim_robot`` runs every operation without taught poses, so an
        untaught stow pose or motion does not stop a task then.
        """
        if ('sim_robot' not in self.nodes
                and self.remote.get(('task_manager', 'use_arm')) is not False):
            return value
        gaps = {task: [gap for gap in found
                       if gap[0] not in ('stow', 'motion')]
                for task, found in value['gaps'].items()}
        return {**value, 'gaps': gaps}

    def arm_state(self):
        """Return the arm server and the operation run from the page."""
        with self.lock:
            job = self.arm_job and {
                key: self.arm_job[key]
                for key in ('operation', 'stage', 'done', 'error')
            }
        return {
            'server': self.arm.server_is_ready(),
            'use_arm': self.remote.get(('task_manager', 'use_arm')),
            'job': job,
        }

    def set_arm_mode(self, body):
        """Choose whether the task flow sends manipulation goals."""
        enabled = body.get('enabled')
        if not isinstance(enabled, bool):
            return {'ok': False, 'error': 'INVALID_ARM_MODE'}
        with self.lock:
            if not self.status or self.status.state not in ('IDLE', 'FAILED'):
                return {'ok': False, 'error': 'BUSY'}
            if self.arm_job and not self.arm_job['done']:
                return {'ok': False, 'error': 'ARM_BUSY'}
        if enabled and not self.arm.server_is_ready():
            return {'ok': False, 'error': 'ARM_SERVER_UNAVAILABLE'}
        parameter = Parameter('use_arm', Parameter.Type.BOOL, enabled)
        response = self._call(self.set_task_params, SetParameters.Request(
            parameters=[parameter.to_parameter_msg()],
        ))
        if response is None or not response.results:
            return {'ok': False, 'error': 'TASK_MANAGER_UNAVAILABLE'}
        result = response.results[0]
        if not result.successful:
            return {'ok': False, 'error': result.reason}
        self.remote['task_manager', 'use_arm'] = enabled
        self._note('INFO', 'Arm steps enabled' if enabled else 'Arm steps skipped')
        return {'ok': True}

    def _instruction(self, operation):
        """Return the sentence the Task Manager would send for it."""
        if self.instructions is None:
            path = (Path(get_package_share_directory('mlkdrg_control'))
                    / 'config' / 'arm_instructions.yaml')
            try:
                self.instructions = arm_instructions.load(path)
            except (OSError, ValueError):
                self.instructions = {}
        return arm_instructions.instruction(self.instructions, operation)

    def arm_model(self, body):
        """Load, start, stop or unload the arm's policy (ArmCommand)."""
        command = str(body.get('command', '')).upper()
        # DURATIONS: every model's run duration ({name: s} in `message`);
        # SET_DURATION: set one model's (kept by the arm station).
        if command not in ('LOAD', 'START', 'STOP', 'UNLOAD',
                           'DURATIONS', 'SET_DURATION'):
            return {'ok': False, 'error': 'UNKNOWN_COMMAND'}
        # A model's name (table, light, ...: the arm station's models) or
        # an operation (its model); the arm station checks it.
        operation = str(body.get('operation', '')).strip()
        if command in ('LOAD', 'SET_DURATION') \
                and not ARM_MODEL_NAME.match(operation):
            return {'ok': False, 'error': 'UNKNOWN_MODEL'}
        if command in ('LOAD', 'START') and self._task_running():
            return {'ok': False, 'error': 'BUSY'}
        if not self.arm_command.service_is_ready():
            return {'ok': False, 'error': 'ARM_STATION_UNAVAILABLE'}
        request = ArmCommand.Request()
        request.command, request.operation = command, operation
        instruction = str(body.get('instruction', '')).strip()
        if command == 'START' and not instruction and operation:
            instruction = self._instruction(operation)
        request.instruction = instruction
        try:
            request.duration_s = max(float(body.get('duration_s') or 0), 0.0)
        except (TypeError, ValueError):
            return {'ok': False, 'error': 'BAD_DURATION'}
        if command == 'SET_DURATION':
            self._note('INFO', f'Arm run duration: {operation} '
                       f'{request.duration_s:g} s')
        elif command != 'DURATIONS':
            self._note('INFO', f'Arm policy: {command} {operation}'.strip())
        # LOAD reads both arms first (a few seconds); the rest answer at once.
        reply = self._call(self.arm_command, request, 60.0)
        if reply is None:
            return {'ok': False, 'error': 'ARM_STATION_TIMEOUT'}
        if not reply.success:
            self._note('WARN', f'Arm policy {command}: {reply.error}')
        elif command == 'START':
            self._quiet_start('a run from the Arm page')
        return {'ok': bool(reply.success), 'error': reply.error,
                'message': reply.message}

    def arm_run(self, body):
        """Run one arm operation, or stop it. Returns a reply."""
        if body.get('stop'):
            with self.lock:
                job = self.arm_job
            if job is not None and not job['done']:
                job['stopping'] = True
                if job['handle'] is not None:
                    job['handle'].cancel_goal_async()
            return {'ok': True}
        operation = str(body.get('operation', ''))
        if operation not in arm_instructions.OPERATIONS:
            return {'ok': False, 'error': 'UNKNOWN_OPERATION'}
        if self._task_running():
            return {'ok': False, 'error': 'BUSY'}
        if self.remote.get(('task_manager', 'use_arm')) is False:
            return {'ok': False, 'error': 'ARM_MODE_DISABLED'}
        if not self.arm.server_is_ready():
            return {'ok': False, 'error': 'ARM_SERVER_UNAVAILABLE'}
        with self.lock:
            if self.arm_job is not None and not self.arm_job['done']:
                return {'ok': False, 'error': 'ARM_BUSY'}
            self.arm_count += 1
            job = self.arm_job = {
                'operation': operation, 'stage': 'SENDING', 'done': False,
                'error': '', 'handle': None, 'stopping': False,
            }
        goal = ArmTask.Goal(
            task_id='debug_console',
            command_id=f'console_arm_{self.arm_count:03d}',
            operation=operation, target_id='console',
            instruction=self._instruction(operation),
        )

        def finish(error):
            with self.lock:
                job['done'], job['error'] = True, error
            self._note('WARN' if error else 'INFO',
                       f'Arm {operation}: ' + (error or 'done'))

        def on_feedback(message):
            job['stage'] = message.feedback.stage

        def on_result(done):
            result = done.result().result
            if result.success and not result.arms_stowed:
                finish('ARMS_NOT_STOWED')
            else:
                finish('' if result.success else (
                    'stopped' if job['stopping']
                    else result.error or 'FAILED'))

        def on_accepted(done):
            handle = done.result()
            if not handle.accepted:
                finish('the arm server refused the goal')
                return
            job['handle'] = handle
            if job['stopping']:
                handle.cancel_goal_async()
            handle.get_result_async().add_done_callback(on_result)

        self.arm.send_goal_async(
            goal, feedback_callback=on_feedback
        ).add_done_callback(on_accepted)
        self._quiet_start(f'{operation} from the console')
        self._note('INFO', f'Arm {operation}: started from the console')
        return {'ok': True}

    def _quiet_start(self, why):
        """Pause what the arm does not need for a run started here."""
        self.quiet_run = {'since': time.monotonic(), 'seen': False}
        self.quiet.pause(why)

    def _quiet_watch(self):
        """Resume once the station's policy no longer loads or acts."""
        run = self.quiet_run
        if run is None:
            return
        status = self.station[0] if self.station else None
        state = getattr(status, 'model_state', '') if status else ''
        if state in ('LOADING', 'RUNNING', 'RETURNING'):
            run['seen'] = True
            return
        # Before the status shows the run (or with no station at all),
        # give it a while.
        if run['seen'] or time.monotonic() - run['since'] > 20.0:
            self.quiet_run = None
            self.quiet.resume()

    def _align_slot(self, waypoint):
        """
        Return the slot to fine-position at after this waypoint, or None.

        Only a slot the detector can serve and with a saved distance:
        anything else would just fail there.
        """
        for slot in self.prerequisites()['slots']:
            if (slot['slot'] == waypoint and slot['ready']
                    and slot['depth_m'] is not None):
                return waypoint
        return None

    def align_state(self):
        """Return the detector's latest objects and the alignment switch."""
        seen = self.detections
        fresh = (seen is not None
                 and time.monotonic() - seen[0] < DETECTION_STALE_S)
        return {
            'available': 'object_approach' in self.nodes,
            'detector': 'object_depth' in self.nodes,
            'on': self.approach_on,
            'objects': seen[1] if fresh else None,
        }

    def align(self, body):
        """
        Drive the fine positioning by hand.

        ``slot``: make that slot's object the one detected. ``on``:
        switch the approach on or off. ``capture``: save the object's
        present depth as the slot's target.
        """
        if 'slot' in body:
            self.select_pub.publish(String(data=str(body['slot'])))
        if 'on' in body:
            on = bool(body['on'])
            if on and self._task_running():
                return {'ok': False, 'error': 'BUSY'}
            self.approach_pub.publish(Bool(data=on))
        if body.get('capture'):
            response = self._call(self.capture_client, Trigger.Request())
            if response is None:
                return {'ok': False, 'error': 'ALIGN_SERVER_UNAVAILABLE'}
            self.prereq = (0.0, None)
            self._note('INFO' if response.success else 'WARN',
                       f'Reference depth: {response.message}')
            return {'ok': bool(response.success),
                    'error': '' if response.success else response.message}
        return {'ok': True}

    def _tool_command(self, executable):
        if executable == '@record':
            return [str(self.get_parameter('record_script').value)]
        if executable == '@wake_turn':
            return [sys.executable, '-u', str(WAKE_TURN_SCRIPT), '--robot']
        return [str(Path(get_package_prefix('mlkdrg_control')) / 'lib'
                    / 'mlkdrg_control' / executable)]

    def tools_state(self):
        """Return the tools the page can run and the running one's output."""
        script = str(self.get_parameter('record_script').value)
        state = self.tools.state()
        state['tools'] = [
            {'id': key, 'name': tool['name'], 'what': tool['what'],
             'needs': tool['needs'],
             'params': {name: list(limits)
                        for name, limits in tool['params'].items()},
             'texts': list(tool.get('texts', {})),
             'available': (os.path.isfile(script) if key == 'record'
                           else WAKE_TURN_SCRIPT.is_file()
                           if key == 'wake_turn' else True)}
            for key, tool in console_tools.TOOLS.items()
        ]
        return state

    def tool(self, body):
        """Start a tool, or stop the running one. Returns a reply dict."""
        if body.get('stop'):
            threading.Thread(target=self.tools.stop, daemon=True).start()
            return {'ok': True}
        key = str(body.get('id', ''))
        if self._task_running():
            return {'ok': False, 'error': 'BUSY'}
        if (key == 'record' and not os.path.isfile(
                str(self.get_parameter('record_script').value))):
            return {'ok': False, 'error': 'NO_RECORD_SCRIPT'}
        try:
            error = self.tools.start(
                key, body.get('params'), body.get('texts'))
        except ValueError as problem:
            return {'ok': False, 'error': f'BAD_TOOL_VALUE: {problem}'}
        if not error:
            self._note('INFO', f'Tool started: {key}')
        return {'ok': not error, 'error': error}

    def config_state(self):
        """Return the robot service's settings and whether it runs."""
        path = str(self.get_parameter('robot_env_file').value)
        return {
            'file': path,
            'exists': os.path.isfile(path),
            'settings': robot_env.read(path),
            'choices': {key: list(values)
                        for key, values in robot_env.CHOICES.items()},
        }

    def config(self, body):
        """
        Save the robot service's settings; with ``restart``, restart it.

        The restart is ``systemctl restart`` through ``sudo -n``: it works
        only where that is allowed without a password, and ends this
        console too when the service is what started it.
        """
        path = str(self.get_parameter('robot_env_file').value)
        if 'settings' in body:
            if not isinstance(body['settings'], dict):
                return {'ok': False, 'error': 'BAD_REQUEST'}
            try:
                robot_env.write(body['settings'], path)
            except ValueError as problem:
                return {'ok': False, 'error': f'BAD_SETTING: {problem}'}
            except OSError as problem:
                return {'ok': False, 'error': f'ROBOT_ENV_FILE: {problem}'}
            self._note('INFO', f'Launch settings saved in {path}')
        if body.get('restart'):
            if self._task_running():
                return {'ok': False, 'error': 'BUSY'}
            service = str(self.get_parameter('service_name').value)
            try:
                done = subprocess.run(
                    ['sudo', '-n', 'systemctl', 'restart', '--no-block',
                     service],
                    capture_output=True, text=True, timeout=10,
                )
            except (OSError, subprocess.TimeoutExpired) as problem:
                return {'ok': False, 'error': f'RESTART_FAILED: {problem}'}
            if done.returncode != 0:
                return {'ok': False, 'error': 'RESTART_FAILED: ' + (
                    done.stderr.strip() or f'exit code {done.returncode}')}
            self._note('WARN', f'Restarting {service} from the console')
        return {'ok': True}

    # ---- recording data (the Data page, console_data) -------------------

    def data_state(self):
        """Return the Data page's state: the station's side, the leaders."""
        found = self.data_status
        station = (console_data.data_summary(found[1], time.monotonic() - found[0])
                   if found else None)
        ports = {side: str(self.get_parameter(f'leader_{side}_port').value)
                 for side in ('left', 'right')}
        return {
            'station': station,
            'leader': dict(self.leader.summary(), ports={
                side: {'path': path, 'there': os.path.exists(path)}
                for side, path in ports.items()},
                python=self._leader_python()),
            'sync': self.sync.summary(),
            'local_dir': str(self.get_parameter('data_local_dir').value),
        }

    def _leader_python(self):
        python = str(self.get_parameter('leader_python').value)
        if python:
            return python
        found = Path.home() / 'HCR2026_MilkDragon' / 'lerobot' / '.venv' / 'bin' / 'python'
        return str(found) if found.exists() else ''

    def data_command(self, body):
        """Send a command to the station's data worker; wait for its answer."""
        name = str(body.get('cmd', ''))
        if not name:
            return {'ok': False, 'error': 'UNKNOWN_COMMAND'}
        if self.data_pub.get_subscription_count() == 0:
            return {'ok': False, 'error': 'ARM_STATION_UNAVAILABLE'}
        if name == 'open' and not self.leader.running():
            return {'ok': False, 'error': 'LEADER_BRIDGE_OFF'}
        with self.lock:
            self.data_count += 1
            command_id = f'console_data_{self.data_count:04d}'
        command = {key: body[key] for key in ('mode', 'name', 'task', 'model')
                   if key in body}
        command.update(cmd=name, id=command_id)
        self.data_pub.publish(String(data=json.dumps(command)))
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            found = self.data_status
            reply = (found[1].get('reply') or {}) if found else {}
            if reply.get('id') == command_id:
                if not reply.get('ok'):
                    self._note('WARN', f'Data {name}: {reply.get("error")}')
                return {'ok': bool(reply.get('ok')),
                        'error': reply.get('error', ''),
                        'message': reply.get('message', '')}
            time.sleep(0.05)
        return {'ok': False, 'error': 'ARM_STATION_TIMEOUT'}

    def data_leader(self, body):
        """Switch leader_bridge (the leader arms here) on or off."""
        if not body.get('on'):
            threading.Thread(target=self.leader.stop, daemon=True).start()
            self._note('INFO', 'Leader arms: bridge stopped')
            return {'ok': True}
        python = self._leader_python()
        if not python:
            return {'ok': False, 'error': 'NO_LEROBOT_PYTHON'}
        try:
            cwd = get_package_share_directory('arm_station')
        except Exception:   # noqa: BLE001 - PackageNotFoundError
            return {'ok': False, 'error': 'ARM_STATION_NOT_INSTALLED'}
        ports = [str(self.get_parameter(f'leader_{side}_port').value)
                 for side in ('left', 'right')]
        if not all(os.path.exists(port) for port in ports):
            return {'ok': False, 'error': 'LEADER_NOT_CONNECTED'}
        calibration = default_repo_dir() / 'extra_dependnecies' / 'calibration'
        error = self.leader.start(
            console_data.bridge_command(
                python, *ports, str(self.get_parameter('leader_bind').value),
                str(self.get_parameter('leader_id').value)),
            cwd, env={'HF_LEROBOT_CALIBRATION': str(calibration)})
        if not error:
            self._note('INFO', 'Leader arms: bridge started')
        return {'ok': not error, 'error': error}

    def data_sync(self, body):
        """Copy a dataset from the arm Jetson to this laptop."""
        name = str(body.get('name', ''))
        found = self.data_status
        station = found[1] if found else {}
        known = {d['name'] for d in station.get('datasets', [])}
        if name not in known:
            return {'ok': False, 'error': 'UNKNOWN_DATASET'}
        error = self.sync.start(
            str(self.get_parameter('arm_ssh').value),
            str(self.get_parameter('arm_ssh_key').value),
            station.get('data_dir', ''), name,
            str(self.get_parameter('data_local_dir').value))
        if not error:
            self._note('INFO', f'Copying {name} from the arm Jetson')
        return {'ok': not error, 'error': error}

    def arm_station_state(self):
        """Return the arm Jetson's side for the page (console_arm)."""
        now = time.monotonic()
        return {
            'mode': self.arm_mode,
            'host': str(self.get_parameter('arm_host').value),
            'ping': self.pinger.ok,
            'head_sent_hz': round(
                self.arrivals['/arm/head/image/compressed'].rate(now), 1),
            'station': self.station_summary(now),
            # The sentence each operation's policy is given by default.
            'instructions': {op: self._instruction(op)
                             for op in arm_instructions.OPERATIONS},
            'command_ready': self.arm_command.service_is_ready(),
        }

    def modules_state(self, checks):
        """Return the Debug workspace's list of modules."""
        index = {c['id']: c for g in ('hardware', 'software')
                 for c in checks[g]}
        return [{
            'id': m['id'], 'name': m['name'], 'page': m['page'],
            'start': m['start'], 'checks': list(m['checks']),
            'cameras': list(m.get('cameras', ())),
            'actions': list(m.get('actions', ())),
            'status': console_probe.module_status(m, self.nodes, index),
        } for m in console_probe.MODULES]

    def module_state(self, query):
        """Return one module for the Debug workspace (GET /api/module)."""
        asked = parse_qs(query)
        module_id = (asked.get('id') or [''])[0]
        open_topics = [t for t in (asked.get('open') or [''])[0].split(',')
                       if t]
        parameters = (asked.get('params') or ['0'])[0] == '1'
        if not self.probe.want(module_id, open_topics, parameters):
            return None
        reply = self.probe.report(module_id, self.running)
        if module_id == 'arm_link':
            reply['arm'] = self.arm_link_state()
        return reply

    def arm_link_state(self):
        """Return what this Jetson gives the arm Jetson, for the page."""
        safety = self.safety_state()
        return {
            'robot_state': self.robot_observations(),
            'stop_active': safety['stop_active'],
            'estop': safety['estop'],
            'head_sent_hz': round(self.arrivals[
                '/arm/head/image/compressed'].rate(time.monotonic()), 1),
            'instructions': {op: self._instruction(op)
                             for op in arm_instructions.OPERATIONS},
            'buffers': console_arm.socket_buffers(),
        }

    def _on_voice_live(self, message):
        try:
            live = json.loads(message.data)
        except ValueError:
            return
        now = time.monotonic()
        with self.lock:
            self.voice_live = (now, live)
            self.voice_seq += 1
            self.voice_scores.append(
                (self.voice_seq, now, float(live.get('score') or 0.0),
                 dict(live.get('scores') or {})))

    def _on_wake_heard(self, message):
        try:
            heard = json.loads(message.data)
        except ValueError:
            return
        with self.lock:
            # A console started late gets the history again: keep one each.
            if not any(h.get('time') == heard.get('time')
                       for h in self.wake_heard):
                self.wake_heard.append(heard)

    def voice_test_state(self, query):
        """
        Return the live wake score and direction (GET /api/voice_test).

        ``after=<n>``: only the scores after number n, for the graph.
        """
        try:
            after = int((parse_qs(query).get('after') or ['0'])[0])
        except ValueError:
            after = 0
        now = time.monotonic()
        with self.lock:
            heard = list(self.wake_heard)
            live = None
            if self.voice_live is not None:
                arrival, message = self.voice_live
                live = dict(message, age_s=round(now - arrival, 2))
            scores = [[n, round(now - t, 2), round(score, 3),
                       {k: round(v, 3) for k, v in each.items()}]
                      for n, t, score, each in self.voice_scores
                      if n > after]
        return {'live': live, 'heard': heard[::-1], 'scores': scores,
                'seq': self.voice_seq,
                'saved_thresholds': wake_thresholds.load(),
                'running': 'voice_node' in self.nodes}

    def voice_test(self, body):
        """
        Set the voice node's test mode, thresholds or min confidence.

        ``apply``: {wake word: threshold} for the whole robot: set on the
        voice node and saved, so the next start uses them too.
        """
        if 'apply' in body:
            return self._apply_wake_thresholds(body['apply'])
        values = []
        if 'test' in body:
            values.append(Parameter('wake_test', Parameter.Type.BOOL,
                                    bool(body['test'])))
        for key, name, low, high in (
                ('threshold', 'threshold', 0.05, 0.95),
                ('threshold_milk_dragon', 'threshold_milk_dragon', 0.05, 0.95),
                ('threshold_nailong', 'threshold_nailong', 0.05, 0.95),
                ('min_confidence', 'min_doa_confidence', 0.0, 1.0)):
            if key in body:
                try:
                    value = float(body[key])
                except (TypeError, ValueError):
                    return {'ok': False, 'error': 'BAD_VALUE'}
                values.append(Parameter(name, Parameter.Type.DOUBLE,
                                        min(high, max(low, value))))
        if body.get('clear'):
            with self.lock:
                self.wake_heard.clear()
        if not values:
            return {'ok': True}
        response = self._call(self.set_voice_params, SetParameters.Request(
            parameters=[v.to_parameter_msg() for v in values]))
        if response is None:
            return {'ok': False, 'error': 'VOICE_NODE_UNAVAILABLE'}
        for result in response.results:
            if not result.successful:
                return {'ok': False,
                        'error': result.reason or 'PARAMETER_REJECTED'}
        return {'ok': True}

    def _apply_wake_thresholds(self, given):
        """Set the wake thresholds on the voice node, then save them."""
        if not isinstance(given, dict):
            return {'ok': False, 'error': 'BAD_VALUE'}
        values = wake_thresholds.load()
        for key in wake_thresholds.WAKE_KEYS:
            if key in given:
                try:
                    values[key] = float(given[key])
                except (TypeError, ValueError):
                    return {'ok': False, 'error': 'BAD_VALUE'}
        # Set first: a voice node that refuses them leaves the file alone.
        if 'voice_node' in self.nodes:
            result = self.voice_test({
                f'threshold_{key}': value for key, value in values.items()})
            if not result['ok']:
                return result
        try:
            saved = wake_thresholds.save(values)
        except OSError as problem:
            return {'ok': False, 'error': f'SAVE_FAILED: {problem}'}
        self._note('INFO', 'Voice: wake thresholds applied and saved: '
                   + ', '.join(f'{k} {v:.2f}' for k, v in saved.items()))
        return {'ok': True, 'saved': saved}

    def module_action(self, body):
        """Call one of the Debug workspace's test services."""
        action = str(body.get('action', ''))
        if action not in console_probe.ACTIONS:
            return {'ok': False, 'error': 'UNKNOWN_ACTION'}
        service, timeout = console_probe.ACTIONS[action]
        client = self.trigger_clients.get(service)
        if client is None:
            client = self.trigger_clients[service] = self.create_client(
                Trigger, service)
        if not client.service_is_ready():
            return {'ok': False, 'error': 'SERVICE_UNAVAILABLE',
                    'service': service}
        self._note('INFO', f'Debug: calling {service}')
        reply = self._call(client, Trigger.Request(), timeout)
        if reply is None:
            return {'ok': False, 'error': 'SERVICE_TIMEOUT',
                    'service': service}
        return {'ok': True, 'success': bool(reply.success),
                'message': reply.message, 'service': service}

    def safety_state(self):
        """Return what the page shows about the safety stop."""
        return {
            # False: nothing would act on /stop and /estop.
            'available': 'safety_stop' in self.nodes,
            'stop_active': self.stop_active,
            'estop': self.estop,
        }

    def robot_observations(self):
        """Return /robot/state for the page, or None if it is silent."""
        message = self.robot_state
        status, _ = self._topic('/robot/state', time.monotonic())
        if message is None or status != 'ok':
            return None

        def seen(name):
            return (bool(getattr(message, name))
                    if getattr(message, name + '_valid') else None)

        return {
            'tray': message.tray_state,
            'base_stopped': seen('base_stopped'),
            'arms_stowed': seen('arms_stowed'),
            'safety_ok': seen('safety_ok'),
        }

    def stop(self, _body):
        """Soft stop: everything stops and can be used again after."""
        self.stop_pub.publish(Empty())
        self._stop_own_motion()
        self._note('WARN', 'Stop pressed on the console')
        return {'ok': True, 'handled_by_safety_stop':
                'safety_stop' in self.nodes}

    def emergency_stop(self, body):
        """Latch the emergency stop (on) or release it (off)."""
        on = bool(body.get('on', True))
        self.estop_pub.publish(Bool(data=on))
        if on:
            self._stop_own_motion()
        self._note('WARN', 'EMERGENCY STOP pressed on the console' if on
                   else 'Emergency stop released on the console')
        return {'ok': True, 'handled_by_safety_stop':
                'safety_stop' in self.nodes}

    def _stop_own_motion(self):
        """
        Stop what this node itself is moving, and the task.

        ``safety_stop`` cancels the task and holds the base. Without it
        (a launch that does not start it) the task is cancelled from here
        so that the buttons still stop the robot.
        """
        self.stop_driving()
        self.go({'stop': True})
        self.arm_run({'stop': True})
        self.approach_pub.publish(Bool(data=False))
        threading.Thread(target=self.tools.stop, daemon=True).start()
        if ('safety_stop' not in self.nodes and self._task_running()
                and self.control_client.service_is_ready()):
            self.control_client.call_async(
                TaskControl.Request(operation='CANCEL')
            )

    def snapshot(self, after=0):
        """Return everything the page shows, as JSON-ready data."""
        checks = self.checks()
        with self.lock:
            status = self.status
            task = {
                'state': status.state if status else '',
                'step': status.step if status else '',
                'task_id': status.task_id if status else '',
                'task_type': status.task_type if status else '',
                'command_id': status.active_command_id if status else '',
                'error': status.error if status else '',
            }
            events = [e for e in self.events if e['id'] > after]
        if not self.submit_client.service_is_ready():
            # The last status is latched; do not show it as current.
            task['state'] = ''
        pause = self.remote.get(('task_manager', 'debug_pause_after'))
        return {
            'checks': checks,
            'switches': self.switches(),
            'task': task,
            # False: any wake word starts the interaction, Start or not.
            'wake_needs_start': bool(
                self.remote.get(('task_manager', 'wake_needs_start'))
            ),
            # How the voice node understands a command right now.
            'understand': {
                'mode': self.remote.get(('voice_node', 'understand')) or '',
                'task': self.remote.get(('voice_node', 'manual_task')) or '',
                'object':
                    self.remote.get(('voice_node', 'manual_object')) or '',
            },
            'voice': dict(self.voice),
            'gaze': self.gaze_state(time.monotonic()),
            'load': self.load_state(),
            'drive': dict(
                zip(('topic', 'listening'), self._drive_output()[1:]),
                max_linear=DRIVE_MAX_LINEAR, max_angular=DRIVE_MAX_ANGULAR,
            ),
            'hardware_enabled': bool(
                self.remote.get(('omni_drive', 'enable_hardware'))
            ),
            'debug': {
                'known': ('task_manager', 'debug_start_at') in self.remote
                and self.remote['task_manager', 'debug_start_at'] is not None,
                'pause_after': [step for step in pause or [] if step],
                'start_at': self.remote.get(
                    ('task_manager', 'debug_start_at')
                ) or '',
            },
            'map': self.map_state(),
            'nav_speed': self.nav_speed_state(),
            'odom': self.odom_state(),
            'turn_heading': self.turn_heading_state(),
            'localized': self.localized_at is not None,
            'photos': self.photo_state(),
            'safety': self.safety_state(),
            'robot': self.robot_observations(),
            'simulated_navigation': bool(
                self.remote.get(('move_to_server', 'simulate_navigation'))
            ),
            'prereq': self.prerequisites(),
            'arm': self.arm_state(),
            'align': self.align_state(),
            'cameras': self.camera_sources(),
            'tools': self.tools_state(),
            'config': self.config_state(),
            'arm_station': self.arm_station_state(),
            'jetson': self.jetson_state(),
            'data': self.data_state(),
            'modules': self.modules_state(checks),
            'events': events,
        }

    # ---- what the page asks for --------------------------------------

    def _call(self, client, request, timeout=CALL_TIMEOUT_S):
        """Call a service from an HTTP thread. Returns None on timeout."""
        if not client.service_is_ready():
            return None
        done = threading.Event()
        future = client.call_async(request)
        future.add_done_callback(lambda _: done.set())
        if not done.wait(timeout):
            future.cancel()
            return None
        return future.result()

    def _note(self, level, text):
        with self.lock:
            self._event(level, 'debug_console', text)

    def set_debug(self, pause_after=None, start_at=None):
        """Set the Task Manager's breakpoints. Returns an error or ''."""
        parameters = []
        if pause_after is not None:
            # ROS cannot carry an empty list; [''] means no breakpoints.
            steps = [str(step) for step in pause_after] or ['']
            parameters.append(Parameter(
                'debug_pause_after', Parameter.Type.STRING_ARRAY, steps
            ))
        if start_at is not None:
            parameters.append(Parameter(
                'debug_start_at', Parameter.Type.STRING, str(start_at)
            ))
        response = self._call(self.set_task_params, SetParameters.Request(
            parameters=[p.to_parameter_msg() for p in parameters]
        ))
        if response is None:
            return 'TASK_MANAGER_UNAVAILABLE'
        for result in response.results:
            if not result.successful:
                return result.reason or 'PARAMETER_REJECTED'
        if pause_after is not None:
            self.remote['task_manager', 'debug_pause_after'] = list(steps)
        if start_at is not None:
            self.remote['task_manager', 'debug_start_at'] = str(start_at)
        return ''

    def set_understanding(self, mode, task_type, object_name):
        """Tell the voice node how to understand. Returns an error or ''."""
        values = {'understand': mode, 'manual_task': task_type,
                  'manual_object': object_name}
        response = self._call(self.set_voice_params, SetParameters.Request(
            parameters=[
                Parameter(name, Parameter.Type.STRING, value)
                .to_parameter_msg()
                for name, value in values.items()
            ]
        ))
        if response is None:
            return 'VOICE_NODE_UNAVAILABLE'
        for result in response.results:
            if not result.successful:
                return result.reason or 'PARAMETER_REJECTED'
        for name, value in values.items():
            self.remote['voice_node', name] = value
        return ''

    def _on_rtabmap_info(self, message):
        if message.loop_closure_id or message.proximity_detection_id:
            self.localized_at = time.monotonic()

    def localization_check(self, now):
        """Return (status, detail) for the localization row."""
        if self.count_publishers(RTABMAP_INFO) == 0:
            return 'off', 'not running'
        if self.localized_at is None:
            return 'warn', ('not localized yet: point the camera at a part '
                            'of the room it has mapped and turn slowly')
        ago = time.monotonic() - self.localized_at
        return 'ok', f'localized (last map match {ago:.0f} s ago)'

    def start(self, body):
        """
        Set up a run and wait for the wake word. Returns a reply dict.

        ``understand`` is ``preset`` (the run does ``task_type``, whatever
        is said) or ``llm`` (the voice node understands the command).
        The page never wakes the robot: the run begins with the wake
        word heard by the microphone.
        """
        mode = str(body.get('understand', 'llm'))
        # Legacy pages could send manual as a default. Only the current
        # Tasks page sends the explicit preset request.
        if mode == 'manual':
            mode = 'llm'
        task_type = str(body.get('task_type', ''))
        if mode not in ('preset', 'llm'):
            return {'ok': False, 'error': 'INVALID_MODE'}
        if mode == 'preset' and task_type not in TASK_FLOWS:
            return {'ok': False, 'error': 'INVALID_TASK'}
        with self.lock:
            state = self.status.state if self.status else ''
        if not state:
            return {'ok': False, 'error': 'TASK_MANAGER_UNAVAILABLE'}
        if state == 'FAILED':
            return {'ok': False, 'error': 'FAILED_NEEDS_RESET'}
        if state != 'IDLE':
            return {'ok': False, 'error': 'BUSY'}
        if 'voice_node' not in self.nodes:
            # Nothing would hear the wake word or submit the task.
            return {'ok': False, 'error': 'VOICE_NODE_UNAVAILABLE'}
        # Localize first, then call: otherwise the robot answers the wake
        # word, turns and listens, and only then waits on the map at the
        # first drive (and fails with NOT_LOCALIZED after a minute).
        if (self.localized_at is None and not body.get('force')
                and not self.remote.get(
                    ('move_to_server', 'simulate_navigation'))):
            return {'ok': False, 'error': 'NOT_LOCALIZED_YET'}
        manual = mode == 'preset'
        error = self.set_debug(
            body.get('pause_after', []),
            # The LLM may choose a task that does not have this step.
            body.get('start_at', '') if manual else '',
        ) or self.set_understanding(
            mode, task_type if manual else '',
            str(body.get('object_name', '')) if manual else '',
        )
        if error:
            return {'ok': False, 'error': error}
        response = self._call(
            self.control_client, TaskControl.Request(operation='ARM')
        )
        if response is None:
            return {'ok': False, 'error': 'TASK_MANAGER_UNAVAILABLE'}
        if not response.success:
            return {'ok': False, 'error': response.error}
        self._note('INFO', 'Ready: say the wake word. The task will be ' + (
            task_type if manual else 'matched from spoken keywords'
        ))
        return {'ok': True}

    def control(self, body):
        """Send an operation to /task/control. Returns a reply dict."""
        operation = str(body.get('operation', ''))
        response = self._call(
            self.control_client, TaskControl.Request(operation=operation)
        )
        if response is None:
            return {'ok': False, 'error': 'TASK_MANAGER_UNAVAILABLE'}
        self._note(
            'INFO' if response.success else 'WARN',
            f'{operation}: ' + ('sent' if response.success
                                else f'rejected ({response.error})'),
        )
        return {'ok': response.success, 'error': response.error}

    def breakpoints(self, body):
        """Change the breakpoints while running. Returns a reply dict."""
        error = self.set_debug(
            body.get('pause_after'), body.get('start_at')
        )
        return {'ok': not error, 'error': error}


def make_handler(console):
    """Return the HTTP handler class serving ``console``."""
    routes = {
        '/api/start': console.start,
        '/api/control': console.control,
        '/api/breakpoints': console.breakpoints,
        '/api/switch': console.switch,
        '/api/drive': console.drive,
        '/api/waypoint': console.waypoint,
        '/api/go': console.go,
        '/api/nav_speed': console.set_nav_speed,
        '/api/clear_costmaps': console.clear_costmaps,
        '/api/odom': console.set_odom,
        '/api/turn_heading': console.set_turn_heading,
        '/api/photo': console.take_photo,
        '/api/mapset': console.map_set,
        '/api/stop': console.stop,
        '/api/estop': console.emergency_stop,
        '/api/arm/mode': console.set_arm_mode,
        '/api/arm/run': console.arm_run,
        '/api/arm/model': console.arm_model,
        '/api/align': console.align,
        '/api/tool': console.tool,
        '/api/config': console.config,
        '/api/module/action': console.module_action,
        '/api/voice_test': console.voice_test,
        '/api/data/command': console.data_command,
        '/api/data/leader': console.data_leader,
        '/api/data/sync': console.data_sync,
    }

    class Handler(BaseHTTPRequestHandler):

        def log_message(self, *_):
            pass

        def _send(self, code, body, content_type):
            self.send_response(code)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data, code=200):
            body = json.dumps(data, ensure_ascii=False).encode()
            self._send(code, body, 'application/json; charset=utf-8')

        def do_GET(self):  # noqa: N802
            path, _, query = self.path.partition('?')
            modern = bool(console.get_parameter('app').value)
            if path == '/' and modern:
                self._send(200, console_app.page().encode('utf-8'),
                           'text/html; charset=utf-8')
            elif path in ('/', '/classic'):
                page = PAGE.read_text(encoding='utf-8')
                if bool(console.get_parameter('skin').value):
                    page = console_skin.apply(page)
                self._send(200, page.encode('utf-8'),
                           'text/html; charset=utf-8')
            elif path.startswith(('/skin/', '/app/')):
                found = (console_skin.asset(path)
                         or console_app.asset(path))
                if found is None:
                    self._json({'error': 'not found'}, 404)
                else:
                    self._send(200, *found)
            elif path == '/api/flows':
                self._json(dict(flows(), waypoints=map_view.waypoint_table()))
            elif path in ('/api/map.png', '/api/costmap.png'):
                picture = console.grid_png(path[5:-4])
                if picture is None:
                    self._json({'error': 'NO_MAP'}, 404)
                else:
                    self._send(200, picture, 'image/png')
            elif path == '/api/camera.jpg':
                picture = console.camera_jpeg(query.partition('&')[0])
                if picture is None:
                    self._json({'error': 'NO_PICTURE'}, 404)
                else:
                    self._send(200, picture, 'image/jpeg')
            elif path == '/api/gaze.jpg':
                picture = console.gaze_jpeg(query.partition('&')[0])
                if picture is None:
                    self._json({'error': 'NO_PICTURE'}, 404)
                else:
                    self._send(200, picture, 'image/jpeg')
            elif path == '/api/module':
                reply = console.module_state(query)
                if reply is None:
                    self._json({'error': 'UNKNOWN_MODULE'}, 404)
                else:
                    self._json(reply)
            elif path == '/api/voice_test':
                self._json(console.voice_test_state(query))
            elif path == '/api/state':
                after = 0
                if query.startswith('after='):
                    try:
                        after = int(query[6:])
                    except ValueError:
                        pass
                self._json(console.snapshot(after))
            else:
                self._json({'error': 'NOT_FOUND'}, 404)

        def do_POST(self):  # noqa: N802
            action = routes.get(self.path)
            if action is None:
                self._json({'error': 'NOT_FOUND'}, 404)
                return
            # A page on another site cannot send this header without a
            # preflight, which is not answered: only our page can post.
            if self.headers.get('X-Debug-Console') != '1':
                self._json({'error': 'FORBIDDEN'}, 403)
                return
            try:
                length = int(self.headers.get('Content-Length', 0))
                body = json.loads(self.rfile.read(length) or b'{}')
                if not isinstance(body, dict):
                    raise ValueError
            except ValueError:
                self._json({'error': 'BAD_REQUEST'}, 400)
                return
            try:
                self._json(action(body))
            except Exception as error:  # noqa: B902  report it to the page
                console.get_logger().error(f'{self.path}: {error!r}')
                self._json({'ok': False, 'error': repr(error)}, 500)

    return Handler


def main(args=None):
    """Serve the console until interrupted."""
    rclpy.init(args=args)
    console = DebugConsole()
    host = str(console.get_parameter('host').value)
    port = int(console.get_parameter('port').value)
    server = ThreadingHTTPServer((host, port), make_handler(console))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    shown = '127.0.0.1' if host in ('', '0.0.0.0') else host
    console.get_logger().info(f'Debug console: http://{shown}:{port}')
    if host in ('', '0.0.0.0'):
        for interface, address in local_addresses():
            console.get_logger().info(
                f'From other computers: http://{address}:{port} ({interface})'
            )
    if host not in ('127.0.0.1', 'localhost'):
        console.get_logger().warn(
            f'Listening on {host}: anyone on this network can start '
            'tasks and move the robot from the console'
        )
    try:
        rclpy.spin(console)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        # The serving thread is a daemon; waiting for it to stop only
        # gives a second Ctrl+C the time to interrupt the clean-up.
        server.server_close()
        if rclpy.ok():
            console.stop_driving()
        console.stop_children()
        console.leader.stop()
        console.tools.stop()
        console.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
