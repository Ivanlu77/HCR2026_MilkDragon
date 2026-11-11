"""
Browser console for debugging the task flows one stage at a time.

    ros2 run mlkdrg_control debug_console
    # then open http://127.0.0.1:8090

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
switch, add an entry to ``SWITCHES``.

It only uses the Task Manager's public interface (``/task/submit``,
``/task/control``, ``/task/status`` and the two debug parameters), so it
can be started and stopped at any time. It works with
nothing else running, in which case it shows the devices only.

The page never wakes the robot and never asks it to turn. "Start" sets
the breakpoints and remembers the chosen task; the run begins when the
voice node hears the wake word on the microphone, and the task is
submitted once the state machine is LISTENING.

The server listens on 127.0.0.1 unless ``host`` says otherwise. Anyone
who can reach it can move the robot, so only open it up (``host:=0.0.0.0``)
on a network you trust.
"""

import collections
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time

from ament_index_python.packages import (
    get_package_prefix,
    get_package_share_directory,
)
from mlkdrg_control.task_fsm import INTERACTION_STEPS, TASK_FLOWS
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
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
from sensor_msgs.msg import CameraInfo, Imu, JointState
from std_msgs.msg import String
from xlerobot_interfaces.action import ArmTask, MoveTo
from xlerobot_interfaces.msg import RobotState, TaskStatus
from xlerobot_interfaces.srv import SubmitTask, TaskControl

PAGE = Path(__file__).with_suffix('.html')

OAK_USB = ('03e7', None)        # Luxonis, any product: it changes on boot
MIC_USB = ('2886', '001a')      # reSpeaker XVF3800

STALE_S = 1.5                   # a topic silent this long has stopped
CALL_TIMEOUT_S = 3.0
LOGGED_NODES = (
    'task_manager', 'move_to_server', 'voice_node', 'sim_robot',
    'phone_compass',
)
COMPASS_PORT = 5005             # until the compass node reports its own

# Modules the page can start and stop: id -> name on the page, the node
# name that shows it is running, its executable in this package, and the
# parameter file to give it (relative to the package share), if any.
SWITCHES = {
    'compass': {
        'name': 'Phone compass',
        'node': 'phone_compass',
        'executable': 'phone_compass',
        'params_file': 'config/odometry_sensors.yaml',
    },
}

# What each kind of step needs, as ids of the checks below.
STEP_NEEDS = {
    'TURN': ['task_manager', 'move_to', 'base'],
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
            latest.pop('understood', None)
            latest.pop('result', None)
        latest[kind] = line[len(prefix):] if prefix.endswith(': ') else line
        return


class DebugConsole(Node):
    """Collect what the page shows and carry out what it asks."""

    def __init__(self):
        super().__init__('debug_console')
        declare = self.declare_parameter
        declare('host', '127.0.0.1')
        declare('port', 8090)
        declare(
            'wheel_port',
            '/dev/serial/by-id/usb-1a86_USB_Single_Serial_58CD176774-if00',
        )
        declare(
            'arm_port',
            '/dev/serial/by-id/usb-1a86_USB_Single_Serial_58CD176748-if00',
        )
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
        self.events = collections.deque(maxlen=300)
        self.event_count = 0
        self.pending = None     # the task to submit once LISTENING
        self.voice = {}         # the voice node's latest lines, by kind
        self.children = {}      # switch id -> the process started for it
        self.compass = None     # (arrival time, status from the node)
        self.addresses = []

        self._watch('/wheel/odom', Odometry)
        self._watch('/mouse/odom', Odometry)
        self._watch('/phone/imu', Imu)
        self._watch('/oak/rgb/camera_info', CameraInfo)
        self._watch('/so101/joint_states', JointState)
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

        self.move_to = ActionClient(self, MoveTo, '/navigation/move_to')
        self.arm = ActionClient(self, ArmTask, '/manipulation/execute')
        self.nav2 = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.submit_client = self.create_client(SubmitTask, '/task/submit')
        self.control_client = self.create_client(
            TaskControl, '/task/control'
        )
        self.set_task_params = self.create_client(
            SetParameters, '/task_manager/set_parameters'
        )
        self.getters = {
            node: self.create_client(
                GetParameters, f'/{node}/get_parameters'
            )
            for node in ('task_manager', 'omni_drive', 'move_to_server')
        }
        self.wanted = {
            'task_manager': ['debug_pause_after', 'debug_start_at'],
            'omni_drive': ['enable_hardware'],
            'move_to_server': ['simulate_navigation'],
        }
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

    def _on_robot_state(self, message):
        self.robot_state = message

    def _on_status(self, message):
        with self.lock:
            self.status = message
            pending = self.pending
            if pending is None:
                return
            if message.state == 'LISTENING':
                self.pending = None
            elif message.state in ('IDLE', 'FAILED'):
                if not pending['woken']:
                    return  # still waiting for the wake word
                self.pending = None
                pending = None
                self._event('WARN', 'debug_console',
                            'The interaction ended before the task was submitted; '
                            'no task was sent')
            else:
                pending['woken'] = True  # turning to the user, or paused
                return
        if pending:
            self._submit_later(pending)

    def _on_log(self, message):
        if message.name in LOGGED_NODES and message.level >= Log.INFO:
            level = ('ERROR' if message.level >= Log.ERROR else
                     'WARN' if message.level >= Log.WARN else 'INFO')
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
        self.nodes = {name for name, _ in self.get_node_names_and_namespaces()}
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
        path_check('arm_serial', 'Arm serial port', 'arm_port',
                   'Check the SO-101 driver board USB cable')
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
        add(software, 'camera', 'OAK-D image /oak/rgb',
            *self._topic('/oak/rgb/camera_info', now))
        add(software, 'localization', 'RTAB-Map localization',
            *running(self.count_publishers('/rtabmap/info') > 0))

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
        add(software, 'arm_bridge', 'Arm driver /so101/joint_states',
            *self._topic('/so101/joint_states', now))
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
            command = [str(
                Path(get_package_prefix('mlkdrg_control')) / 'lib'
                / 'mlkdrg_control' / switch['executable']
            )]
            if switch.get('params_file'):
                share = Path(get_package_share_directory('mlkdrg_control'))
                command += ['--ros-args', '--params-file',
                            str(share / switch['params_file'])]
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
            return {'ok': True}
        if not owned:
            if switch['node'] in self.nodes:
                return {'ok': False, 'error': 'NOT_OWNED'}
            return {'ok': True}
        self._stop_child(key)
        self._note('INFO', f'Stopped {switch["name"]}')
        return {'ok': True}

    def _stop_child(self, key):
        with self.lock:
            child = self.children.pop(key, None)
        if child is None or child.poll() is not None:
            return
        child.send_signal(signal.SIGINT)
        try:
            child.wait(3.0)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()

    def stop_children(self):
        """Stop every module this node started."""
        for key in list(self.children):
            self._stop_child(key)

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
            pending = self.pending['task_type'] if self.pending else ''
        if not self.submit_client.service_is_ready():
            # The last status is latched; do not show it as current.
            task['state'] = ''
        pause = self.remote.get(('task_manager', 'debug_pause_after'))
        return {
            'checks': checks,
            'switches': self.switches(),
            'task': task,
            'pending': pending,
            'voice': dict(self.voice),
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
            'events': events,
        }

    # ---- what the page asks for --------------------------------------

    def _call(self, client, request):
        """Call a service from an HTTP thread. Returns None on timeout."""
        if not client.service_is_ready():
            return None
        done = threading.Event()
        future = client.call_async(request)
        future.add_done_callback(lambda _: done.set())
        if not done.wait(CALL_TIMEOUT_S):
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

    def _submit_request(self, task):
        return SubmitTask.Request(
            task_type=task['task_type'],
            object_name=task.get('object_name', ''),
            description='debug console',
        )

    def _submit_later(self, task):
        """Submit from the ROS thread, where waiting is not allowed."""
        if not self.submit_client.service_is_ready():
            self._note('ERROR', 'The Task Manager is gone; no task was sent')
            return
        future = self.submit_client.call_async(self._submit_request(task))

        def report(done):
            response = done.result()
            if response.accepted:
                self._note('INFO', f'Submitted {task["task_type"]}'
                                   f' ({response.task_id})')
            else:
                self._note('ERROR', f'Task rejected: {response.error}')

        future.add_done_callback(report)

    def start(self, body):
        """Set the breakpoints and start the run. Returns a reply dict."""
        task_type = str(body.get('task_type', ''))
        if task_type not in TASK_FLOWS:
            return {'ok': False, 'error': 'INVALID_TASK'}
        task = {
            'task_type': task_type,
            'object_name': str(body.get('object_name', '')),
        }
        error = self.set_debug(
            body.get('pause_after', []), body.get('start_at', '')
        )
        if error:
            return {'ok': False, 'error': error}

        # The page never wakes the robot: every run starts with the wake
        # word heard by the microphone. Remember the task until then.
        with self.lock:
            state = self.status.state if self.status else ''
            if state == 'IDLE':
                self.pending = dict(task, woken=False)
        if not state:
            return {'ok': False, 'error': 'TASK_MANAGER_UNAVAILABLE'}
        if state == 'LISTENING':
            # Already woken by voice: submit straight away.
            self._submit_later(task)
            return {'ok': True}
        if state != 'IDLE':
            return {'ok': False, 'error': 'BUSY'}
        if 'voice_node' not in self.nodes:
            self._note('WARN', 'The voice node is not running: start with '
                               'voice:=true to hear the wake word')
        self._note('INFO', f'Ready: say the wake word to start {task_type}')
        return {'ok': True}

    def control(self, body):
        """Send an operation to /task/control. Returns a reply dict."""
        operation = str(body.get('operation', ''))
        if operation == 'CANCEL':
            with self.lock:
                waiting = self.pending is not None and (
                    self.status is None or self.status.state == 'IDLE'
                )
                self.pending = None
            if waiting:
                # Nothing is running yet: only stop waiting for the wake.
                self._note('INFO', 'Canceled: no longer waiting for the wake word')
                return {'ok': True}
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
            if path == '/':
                self._send(200, PAGE.read_bytes(),
                           'text/html; charset=utf-8')
            elif path == '/api/flows':
                self._json(flows())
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
        console.stop_children()
        console.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
