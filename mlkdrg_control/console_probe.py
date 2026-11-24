"""
The console's Debug workspace: one module at a time, from the ROS graph.

For the module the page has open, this finds what its nodes publish,
subscribe to, serve and call (the ROS graph, nothing written down here),
listens to those topics for their rate, size and latest message, reads
the nodes' parameters, and keeps their log lines. Only that module's
topics are listened to, and only while the page asks; pictures and point
clouds only when their row is opened.
"""

import collections
import threading
import time

try:        # the console imports this module without ROS in the tests
    from rcl_interfaces.srv import GetParameters, ListParameters
    import rclpy.action
    from rclpy.parameter import parameter_value_to_python
    from rclpy.qos import (
        DurabilityPolicy, QoSProfile, ReliabilityPolicy,
    )
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
except ImportError:     # pragma: no cover
    pass

# name: what it is. nodes: the nodes that make it (only those running
# are shown). checks: the console's check rows about it. page: where it is
# tried out. cameras: the console pictures that show it. start: how to
# start it when none of its nodes runs.
MODULES = (
    {'id': 'base', 'name': 'Base drive',
     'nodes': ('omni_drive', 'twist_mux'),
     'checks': ('wheel_serial', 'base'), 'page': 'manual',
     'start': 'Started by every launch (base.launch.py)'},
    {'id': 'odometry', 'name': 'Odometry',
     'nodes': ('mouse_odom', 'ekf_filter_node', 'odom_paths'),
     'checks': ('mouse_dev', 'mouse_odom'), 'page': 'system',
     'start': 'Started by every launch (base.launch.py)'},
    {'id': 'heading', 'name': 'Heading (compass and IMU)',
     'nodes': ('phone_compass', 'bno_compass', 'oakd_imu_relay',
               'oak_imu_filter'),
     'checks': ('compass', 'bno'), 'page': 'system',
     'start': 'Choose a heading source on the System page'},
    {'id': 'camera', 'name': 'OAK-D camera',
     'nodes': ('oak',), 'checks': ('oak_usb', 'camera'), 'page': 'manual',
     'cameras': ('rgb',),
     'start': 'Started with the map (oakd_slam.launch.py)'},
    {'id': 'localization', 'name': 'Map and localization (RTAB-Map)',
     'nodes': ('rtabmap', 'rgbd_odometry', 'obstacles_detection',
               'mapping_obstacles_detection'),
     'checks': ('localization',), 'page': 'map',
     'start': 'Started with the map (oakd_slam.launch.py)'},
    {'id': 'navigation', 'name': 'Navigation',
     'nodes': ('move_to_server', 'controller_server', 'planner_server',
               'bt_navigator', 'behavior_server', 'smoother_server',
               'velocity_smoother', 'lifecycle_manager_navigation'),
     'checks': ('move_to', 'navigation'), 'page': 'map',
     'start': 'Task mode (task_manager.launch.py, navigation.launch.py)'},
    {'id': 'voice', 'name': 'Voice',
     'nodes': ('voice_node', 'speaker_turn'),
     'checks': ('mic_usb', 'voice'), 'page': 'run',
     'start': 'Start with voice:=true'},
    {'id': 'vision', 'name': 'Object detection and lining up',
     'nodes': ('object_depth', 'object_approach'), 'checks': (),
     'page': 'manual', 'cameras': ('detect',),
     'start': 'object_depth.launch.py next to the robot launch'},
    {'id': 'arm_link', 'name': 'Arm Jetson link',
     'nodes': ('arm_head_camera', 'robot_state', 'arm_station'),
     'checks': ('arm_net', 'arm_station', 'arm_back', 'arm_clock',
                'arm_head', 'arm_left', 'arm_right', 'wrist_left',
                'wrist_right', 'arm_policy', 'arm_stow', 'arm_server',
                'robot_state'),
     'page': 'policy', 'cameras': ('head',),
     'actions': ('arm_check',),
     'start': 'Start with arm:=local, or arm:=remote and arm_station '
              'on the arm Jetson'},
    {'id': 'safety', 'name': 'Safety stop',
     'nodes': ('safety_stop',), 'checks': (), 'page': 'system',
     'start': 'Started by task_manager.launch.py'},
    {'id': 'task', 'name': 'Task Manager',
     'nodes': ('task_manager', 'sim_robot'), 'checks': ('task_manager',),
     'page': 'tasks', 'start': 'task_manager.launch.py'},
)
BY_ID = {module['id']: module for module in MODULES}
MODULE_NODES = frozenset(n for m in MODULES for n in m['nodes'])

# Trigger services the page may call, per action id: (service, timeout).
ACTIONS = {
    # The arm Jetson reads both arms (no torque change): a few seconds.
    'arm_check': ('/arm_station/check', 60.0),
    # Stow pose teaching (no model loaded): torque off, then save the joints.
    'arm_release': ('/arm_station/release', 30.0),
    'arm_teach_stow': ('/arm_station/teach_stow', 60.0),
    # Move both arms to the stow pose: answers at once, the move goes on.
    'arm_go_stow': ('/arm_station/go_stow', 30.0),
}

# Not shown: ROS's own topics and services.
IGNORED_TOPICS = ('/rosout', '/parameter_events')
IGNORED_SERVICE_ENDS = (
    '/describe_parameters', '/get_parameter_types', '/get_parameters',
    '/list_parameters', '/set_parameters', '/set_parameters_atomically',
    '/get_type_description',
)
# Listened to only while their row is open: large and fast.
HEAVY_TYPES = frozenset((
    'sensor_msgs/msg/Image', 'sensor_msgs/msg/PointCloud2',
    'sensor_msgs/msg/PointCloud', 'rtabmap_msgs/msg/MapData',
    'rtabmap_msgs/msg/RGBDImage', 'rtabmap_msgs/msg/OdomInfo',
    'rtabmap_msgs/msg/Info',
))
WANTED_FOR_S = 5.0          # the page asks every second or so
GRAPH_EVERY_S = 1.0
PARAMETERS_EVERY_S = 15.0
LOG_LINES = 80
MAX_PARAMETERS = 400


# ---- what a message says, short enough for the page ---------------------

def summarize(value, depth=0, items=12, text=160):
    """
    Return a message (or a field of one) as JSON-ready data.

    Long arrays and byte fields become ``'<N items>'``, long strings are
    cut, floats rounded, and nesting stops at six levels.
    """
    if hasattr(value, 'get_fields_and_field_types'):
        if depth >= 6:
            return '…'
        return {name: summarize(getattr(value, name), depth + 1, items, text)
                for name in value.get_fields_and_field_types()}
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f'<{len(value)} bytes>'
    if isinstance(value, str):
        return value if len(value) <= text else value[:text] + '…'
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, int):
        return value
    if hasattr(value, 'tolist') and not hasattr(value, '__len__'):
        return summarize(value.tolist(), depth, items, text)  # numpy scalar
    try:
        length = len(value)
    except TypeError:
        return str(value)[:text]
    if length > items:
        return f'<{length} items>'
    listed = value.tolist() if hasattr(value, 'tolist') else list(value)
    return [summarize(item, depth + 1, items, text) for item in listed]


def listen_qos(durabilities):
    """
    Return the QoS to listen to a topic with, from its publishers'.

    Best effort, volatile matches every publisher. When all of them are
    latched (transient local), a latched reliable reader also gets the
    last message sent before it joined.
    """
    latched = bool(durabilities) and all(
        d == DurabilityPolicy.TRANSIENT_LOCAL for d in durabilities)
    if latched:
        return QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                          durability=DurabilityPolicy.TRANSIENT_LOCAL)
    return QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT,
                      durability=DurabilityPolicy.VOLATILE)


def module_status(module, running, checks):
    """
    Return ok / warn / error / off for a module in the page's list.

    The worst of its check rows; with none, ok when one of its nodes
    runs. Off when nothing of it is running or checked.
    """
    statuses = [checks[c]['status'] for c in module['checks'] if c in checks]
    for worst in ('error', 'warn'):
        if worst in statuses:
            return worst
    if 'ok' in statuses or any(n in running for n in module['nodes']):
        return 'ok'
    return 'off'


class TopicStats:
    """Arrivals of one topic: rate, bytes per second, the last message."""

    def __init__(self, window_s=2.0):
        self.window = window_s
        self.arrivals = collections.deque(maxlen=200)    # (time, bytes)
        self.count = 0
        self.latest = None
        self.latest_at = None

    def add(self, data, now):
        """Take one raw message that arrived at ``now``."""
        self.arrivals.append((now, len(data)))
        self.count += 1
        self.latest, self.latest_at = data, now

    def age(self, now):
        """Return seconds since the last message, or None."""
        return None if self.latest_at is None else now - self.latest_at

    def rate(self, now):
        """Return messages per second over the window."""
        return sum(1 for t, _ in self.arrivals
                   if now - t <= self.window) / self.window

    def bytes_per_s(self, now):
        """Return bytes per second over the window."""
        return sum(size for t, size in self.arrivals
                   if now - t <= self.window) / self.window


# ---- the probe ------------------------------------------------------------

class Probe:
    """Look at the module the page has open. Lives in the console node."""

    def __init__(self, node, clock=time.monotonic):
        self.node = node
        self.clock = clock
        # The HTTP threads read what the ROS thread writes.
        self.lock = threading.Lock()
        self.wanted = None          # (module id, open topics, params, until)
        self.graph = {}             # module id -> what the graph says
        self.graph_at = 0.0
        self.listening = {}         # topic -> (subscription, type, stats)
        self.failed = {}            # topic -> why it cannot be listened to
        self.parameters = {}        # node -> (when, [[name, value]])
        self.param_clients = {}
        self.logs = collections.defaultdict(
            lambda: collections.deque(maxlen=LOG_LINES))
        self.decoded = {}           # topic -> (count, summary)

    # ---- from the HTTP threads -------------------------------------------

    def want(self, module_id, open_topics=(), parameters=False):
        """Ask for a module (the page does this every second)."""
        if module_id not in BY_ID:
            return False
        self.wanted = (module_id, frozenset(open_topics), bool(parameters),
                       self.clock() + WANTED_FOR_S)
        return True

    def log(self, name, level, text, stamp):
        """Keep a log line of a module's node (from /rosout)."""
        base = name.split('.')[0]
        if base in MODULE_NODES:
            with self.lock:
                self.logs[base].append(
                    {'time': stamp, 'level': level, 'node': base,
                     'text': text})

    def report(self, module_id, running):
        """Return what the page shows for one module."""
        with self.lock:
            return self._report(module_id, running)

    def _report(self, module_id, running):
        module = BY_ID[module_id]
        now = self.clock()
        graph = self.graph.get(module_id) or {'topics': {}, 'services': [],
                                              'actions': []}
        open_topics = self.wanted[1] if self.wanted else frozenset()
        topics = []
        for topic, info in sorted(graph['topics'].items()):
            row = {key: value for key, value in info.items()
                   if not key.startswith('_')}
            row.update(topic=topic, hz=None, age_s=None, kbps=None,
                       count=0, listened=False,
                       why=self.failed.get(topic, ''))
            entry = self.listening.get(topic)
            if entry is not None:
                stats = entry[2]
                age = stats.age(now)
                row.update(
                    listened=True, count=stats.count,
                    hz=round(stats.rate(now), 1),
                    age_s=None if age is None else round(age, 2),
                    kbps=round(stats.bytes_per_s(now) / 1000.0, 1))
                if topic in open_topics:
                    row['latest'] = self._decode(topic, entry)
            elif info['type'] in HEAVY_TYPES and not row['why']:
                row['why'] = 'large: open the row to listen'
            topics.append(row)
        nodes = [{'name': n, 'running': n in running} for n in module['nodes']]
        lines = sorted((line for n in module['nodes'] for line in self.logs[n]),
                       key=lambda line: line['time'])[-LOG_LINES:]
        return {
            'id': module_id,
            'nodes': nodes,
            'topics': topics,
            'services': graph['services'],
            'actions': graph['actions'],
            'parameters': {n: values for n, (_, values)
                           in self.parameters.items()
                           if n in module['nodes']},
            'logs': lines,
        }

    def _decode(self, topic, entry):
        _, message_type, stats = entry
        cached = self.decoded.get(topic)
        if cached and cached[0] == stats.count:
            return cached[1]
        if stats.latest is None:
            return None
        try:
            summary = summarize(deserialize_message(stats.latest,
                                                    message_type))
        except Exception as error:  # noqa: B902  any broken message
            summary = f'cannot decode: {error!r}'
        self.decoded[topic] = (stats.count, summary)
        return summary

    # ---- on the ROS thread (a timer of the console) -----------------------

    def tick(self, running):
        """Follow the graph, listen to the wanted topics, drop the rest."""
        with self.lock:
            self._tick(running)

    def _tick(self, running):
        now = self.clock()
        wanted = self.wanted
        if wanted is None or now > wanted[3]:
            self._listen_to(set())
            return
        module_id, open_topics, parameters, _ = wanted
        if now - self.graph_at >= GRAPH_EVERY_S:
            self.graph_at = now
            self.graph[module_id] = self._graph(BY_ID[module_id], running)
        topics = self.graph.get(module_id, {}).get('topics', {})
        self._listen_to({
            topic for topic, info in topics.items()
            if info['type'] not in HEAVY_TYPES or topic in open_topics
        })
        if parameters:
            for name in BY_ID[module_id]['nodes']:
                if name in running:
                    self._ask_parameters(name, running[name], now)

    def _graph(self, module, running):
        node = self.node
        topics, services, actions = {}, set(), set()
        for name in module['nodes']:
            if name not in running:
                continue
            namespace = running[name]
            for getter, role in (
                    (node.get_publisher_names_and_types_by_node, 'out'),
                    (node.get_subscriber_names_and_types_by_node, 'in')):
                try:
                    found = getter(name, namespace)
                except Exception:  # noqa: B902  it went away meanwhile
                    found = []
                for topic, types in found:
                    if topic in IGNORED_TOPICS or '/_action/' in topic:
                        continue
                    entry = topics.setdefault(
                        topic, {'type': types[0] if types else '',
                                'roles': []})
                    if role not in entry['roles']:
                        entry['roles'].append(role)
            for getter, role in (
                    (node.get_service_names_and_types_by_node, 'server'),
                    (node.get_client_names_and_types_by_node, 'client')):
                try:
                    found = getter(name, namespace)
                except Exception:  # noqa: B902
                    found = []
                for service, _ in found:
                    if ('/_action/' in service
                            or service.endswith(IGNORED_SERVICE_ENDS)):
                        continue
                    services.add((service, role))
            for getter, role in (
                    (rclpy.action.get_action_server_names_and_types_by_node,
                     'server'),
                    (rclpy.action.get_action_client_names_and_types_by_node,
                     'client')):
                try:
                    found = getter(node, name, namespace)
                except Exception:  # noqa: B902
                    found = []
                for action, _ in found:
                    actions.add((action, role))
        for topic, entry in topics.items():
            for side, getter in (('publishers', node.get_publishers_info_by_topic),
                                 ('subscribers',
                                  node.get_subscriptions_info_by_topic)):
                try:
                    infos = getter(topic)
                except Exception:  # noqa: B902
                    infos = []
                names = sorted({i.node_name for i in infos
                                if i.node_name != node.get_name()})
                entry[side] = names
                if side == 'publishers':
                    entry['_durability'] = [
                        i.qos_profile.durability for i in infos
                        if i.node_name != node.get_name()]
        return {
            'topics': topics,
            'services': [{'name': s, 'role': r} for s, r in sorted(services)],
            'actions': [{'name': a, 'role': r} for a, r in sorted(actions)],
        }

    def _listen_to(self, topics):
        for topic in list(self.listening):
            if topic not in topics:
                subscription = self.listening.pop(topic)[0]
                self.node.destroy_subscription(subscription)
                self.decoded.pop(topic, None)
        if not topics:
            return
        infos = {}
        for graph in self.graph.values():
            infos.update(graph['topics'])
        for topic in topics:
            if topic in self.listening or topic in self.failed:
                continue
            info = infos.get(topic)
            if info is None:
                continue
            try:
                message_type = get_message(info['type'])
            except Exception:  # noqa: B902  not installed on this Jetson
                self.failed[topic] = f'type {info["type"]} not installed here'
                continue
            stats = TopicStats()
            subscription = self.node.create_subscription(
                message_type, topic,
                lambda data, stats=stats: self._arrived(stats, data),
                listen_qos(info.get('_durability', [])), raw=True)
            self.listening[topic] = (subscription, message_type, stats)

    def _arrived(self, stats, data):
        with self.lock:
            stats.add(data, self.clock())

    def _ask_parameters(self, name, namespace, now):
        asked = self.parameters.get(name)
        if asked is not None and now - asked[0] < PARAMETERS_EVERY_S:
            return
        self.parameters[name] = (now, asked[1] if asked else [])
        full = (namespace.rstrip('/') + '/' + name).replace('//', '/')
        if name not in self.param_clients:
            self.param_clients[name] = (
                self.node.create_client(ListParameters,
                                        full + '/list_parameters'),
                self.node.create_client(GetParameters,
                                        full + '/get_parameters'))
        lister, getter = self.param_clients[name]
        if not lister.service_is_ready() or not getter.service_is_ready():
            return

        def got_values(future, names):
            try:
                values = future.result().values
            except Exception:  # noqa: B902  the node went away
                return
            listed = []
            for parameter, value in zip(names, values):
                shown = repr(parameter_value_to_python(value))
                listed.append([parameter, shown[:200]])
            with self.lock:
                self.parameters[name] = (self.clock(), listed)

        def got_names(future):
            try:
                names = sorted(future.result().result.names)[:MAX_PARAMETERS]
            except Exception:  # noqa: B902
                return
            getter.call_async(GetParameters.Request(names=names)) \
                .add_done_callback(lambda done: got_values(done, names))

        lister.call_async(ListParameters.Request()).add_done_callback(
            got_names)
