"""
Tell a phone what the robot is doing, so the 奶娃 app can act it out.

A small read-only HTTP server for the 奶娃 app (``app.naiwa.talking``):
the phone, on the same network, asks every fraction of a second

* ``GET /state?since=<seq>``: JSON with the base's motion (from
  ``/odometry/filtered``), the task (``/task/status``), whether a safety
  stop is on (``/safety/stop_active``) and the events after ``seq``:
  ``wake`` (a wake word, ``/voice/wake_heard``), ``task`` (the task state
  changed), ``stop`` / ``go`` (a safety stop began / ended), ``gaze`` (a
  gaze session started running, from ``/gaze/state``: the 奶娃 fires his
  laser eyes).
* ``GET /tts?text=<words>``: the words spoken by a Piper voice, as WAV, so
  the 奶娃 says them aloud (404 when no voice is installed: the app then
  only shows them). The voice is ``tts_model`` (a Piper ``.onnx`` with its
  ``.onnx.json``), by default ``~/HCR_ws/models/piper/zh_CN-huayan-medium.onnx``.

Nothing the phone sends can move the robot: there is no command here.
Every answer allows any origin (CORS), as the app's page is served from
``https://appassets.androidplatform.net``.

Parameters: ``host`` (``0.0.0.0``), ``port`` (8766), ``tts_model``.
"""

from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
from pathlib import Path
import threading
import time
from urllib.parse import parse_qs, urlparse
import wave

# Motion thresholds the app acts on (base frame).
MOVING_MPS = 0.04
TURNING_RADPS = 0.2
EVENT_HISTORY = 50
TTS_MAX_CHARS = 60


def motion_summary(vx, vy, wz):
    """Return the app's view of a base velocity: speeds and what it does."""
    speed = math.hypot(vx, vy)
    if speed >= MOVING_MPS:
        heading = math.degrees(math.atan2(vy, vx))
        if abs(heading) <= 45:
            action = 'forward'
        elif abs(heading) >= 135:
            action = 'backward'
        else:
            action = 'left' if heading > 0 else 'right'
    elif abs(wz) >= TURNING_RADPS:
        action = 'turn_left' if wz > 0 else 'turn_right'
    else:
        action = 'still'
    return {'vx': round(vx, 3), 'vy': round(vy, 3), 'wz': round(wz, 3),
            'speed': round(speed, 3), 'action': action}


class Events:
    """Numbered events, the last ``size`` of them, safe across threads."""

    def __init__(self, size=EVENT_HISTORY):
        self.lock = threading.Lock()
        self.items = deque(maxlen=size)
        self.seq = 0

    def add(self, kind, **data):
        """Record one event and return its number."""
        with self.lock:
            self.seq += 1
            self.items.append({'seq': self.seq, 'type': kind,
                               'time': round(time.time(), 3), **data})
            return self.seq

    def since(self, seq):
        """Return ``(events after seq, last seq)``."""
        with self.lock:
            return [e for e in self.items if e['seq'] > seq], self.seq


def is_new(stamp, since):
    """Return True if a wall-clock stamp (s) is from ``since`` on.

    Messages kept for late subscribers arrive when the bridge starts;
    only those stamped after it started are events. A missing stamp
    counts as new.
    """
    try:
        stamp = float(stamp)
    except (TypeError, ValueError):
        return True
    return stamp <= 0 or stamp >= since - 0.5


def gaze_opened(was, now):
    """Return True if a gaze session just started running.

    ``was`` is the session seen before (None: nothing seen yet). A session
    already running when the bridge first hears of it is not an event.
    """
    return now == 'running' and was is not None and was != 'running'


def wav_bytes(samples, rate):
    """Return 16-bit mono WAV bytes for float samples in -1..1."""
    import numpy as np
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype('<i2').tobytes()
    out = io.BytesIO()
    with wave.open(out, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(rate))
        w.writeframes(pcm)
    return out.getvalue()


class Speech:
    """A Piper voice loaded on first use; None-safe when not installed."""

    def __init__(self, model):
        self.model = Path(model).expanduser()
        self.lock = threading.Lock()
        self.voice = None
        self.failed = ''

    def available(self):
        """Return True if the voice model file is there."""
        return self.model.is_file()

    def synthesize(self, text):
        """Return WAV bytes for text, or None if there is no voice."""
        import numpy as np
        with self.lock:
            if self.voice is None and not self.failed:
                try:
                    from piper import PiperVoice
                    self.voice = PiperVoice.load(str(self.model))
                except Exception as exc:  # noqa: BLE001 - report, carry on
                    self.failed = f'{type(exc).__name__}: {exc}'
            if self.voice is None:
                return None
            chunks = list(self.voice.synthesize(text))
        if not chunks:
            return None
        samples = np.concatenate([c.audio_float_array for c in chunks])
        return wav_bytes(samples, chunks[0].sample_rate)


def make_handler(bridge):
    """Return the request handler class serving ``bridge``."""

    class Handler(BaseHTTPRequestHandler):
        server_version = 'mlkdrg-phone-bridge'

        def log_message(self, *args):
            pass

        def _send(self, code, body, kind):
            self.send_response(code)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('Access-Control-Allow-Private-Network', 'true')
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code, data):
            self._send(code, json.dumps(data, ensure_ascii=False).encode(),
                       'application/json; charset=utf-8')

        def do_OPTIONS(self):  # noqa: N802 - http.server's naming
            self.send_response(204)
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('Access-Control-Allow-Methods', 'GET')
            self.send_header('Access-Control-Allow-Headers', '*')
            self.send_header('Access-Control-Allow-Private-Network', 'true')
            self.end_headers()

        def do_GET(self):  # noqa: N802 - http.server's naming
            url = urlparse(self.path)
            query = parse_qs(url.query)
            if url.path in ('/', '/state'):
                try:
                    since = int(query.get('since', ['0'])[0])
                except ValueError:
                    since = 0
                self._json(200, bridge.snapshot(since))
            elif url.path == '/tts':
                text = query.get('text', [''])[0].strip()[:TTS_MAX_CHARS]
                if not text:
                    self._json(400, {'error': 'text is empty'})
                    return
                audio = bridge.speech.synthesize(text)
                if audio is None:
                    self._json(404, {'error': 'no voice installed',
                                     'model': str(bridge.speech.model),
                                     'detail': bridge.speech.failed})
                    return
                self._send(200, audio, 'audio/wav')
            else:
                self._json(404, {'error': 'unknown path'})

    return Handler


def main(args=None):
    """Run the bridge node and its HTTP server."""
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from nav_msgs.msg import Odometry
    from std_msgs.msg import Bool, String
    from xlerobot_interfaces.msg import TaskStatus

    class PhoneBridge(Node):
        def __init__(self):
            super().__init__('phone_bridge')
            self.declare_parameter('host', '0.0.0.0')
            self.declare_parameter('port', 8766)
            self.declare_parameter(
                'tts_model', '~/HCR_ws/models/piper/zh_CN-huayan-medium.onnx')
            self.events = Events()
            self.speech = Speech(self.get_parameter('tts_model').value)
            self.lock = threading.Lock()
            self.motion = motion_summary(0.0, 0.0, 0.0)
            self.motion_at = 0.0
            self.task = {'state': '', 'type': '', 'step': '', 'error': ''}
            self.stop_active = False
            self.gaze_session = None
            self.started_wall = time.time()
            self.create_subscription(Odometry, '/odometry/filtered',
                                     self.on_odom, 10)
            # Published on change only, kept for late subscribers.
            self.create_subscription(
                TaskStatus, '/task/status', self.on_task,
                QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                           durability=DurabilityPolicy.TRANSIENT_LOCAL))
            self.create_subscription(Bool, '/safety/stop_active',
                                     self.on_stop, 10)
            self.create_subscription(
                String, '/voice/wake_heard', self.on_wake,
                QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE,
                           durability=DurabilityPolicy.TRANSIENT_LOCAL))
            self.create_subscription(String, '/gaze/state', self.on_gaze, 10)
            host = self.get_parameter('host').value
            port = int(self.get_parameter('port').value)
            self.server = ThreadingHTTPServer((host, port),
                                              make_handler(self))
            self.server.daemon_threads = True
            threading.Thread(target=self.server.serve_forever,
                             daemon=True).start()
            voice = ('voice ' + str(self.speech.model)
                     if self.speech.available() else
                     f'no voice at {self.speech.model}: text only')
            self.get_logger().info(
                f'Phone bridge on http://{host}:{port}/state; {voice}')

        def on_odom(self, msg):
            t = msg.twist.twist
            with self.lock:
                self.motion = motion_summary(t.linear.x, t.linear.y,
                                             t.angular.z)
                self.motion_at = time.monotonic()

        def on_task(self, msg):
            task = {'state': msg.state, 'type': msg.task_type,
                    'step': msg.step, 'error': msg.error}
            with self.lock:
                changed = (task['state'], task['step']) != (
                    self.task['state'], self.task['step'])
                self.task = task
            # The kept history arrives as we start: state, not events.
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            if changed and is_new(stamp, self.started_wall):
                self.events.add('task', state=msg.state, task=msg.task_type,
                                step=msg.step, error=msg.error)

        def on_stop(self, msg):
            active = bool(msg.data)
            with self.lock:
                changed = active != self.stop_active
                self.stop_active = active
            if changed:
                self.events.add('stop' if active else 'go')

        def on_gaze(self, msg):
            try:
                session = json.loads(msg.data).get('session')
            except (ValueError, AttributeError):
                return
            with self.lock:
                was, self.gaze_session = self.gaze_session, session
            if gaze_opened(was, session):
                self.events.add('gaze', session=session)

        def on_wake(self, msg):
            # The topic keeps old wake words for late subscribers: skip
            # those from before we started.
            try:
                heard = json.loads(msg.data)
            except ValueError:
                heard = {}
            if not is_new(heard.get('time'), self.started_wall):
                return
            word = heard.get('word') or heard.get('model') or ''
            self.events.add('wake', word=str(word))

        def snapshot(self, since):
            events, seq = self.events.since(since)
            with self.lock:
                fresh = time.monotonic() - self.motion_at < 1.0
                motion = (self.motion if fresh
                          else motion_summary(0.0, 0.0, 0.0))
                return {'ok': True, 'time': round(time.time(), 3),
                        'motion': motion, 'odom': fresh,
                        'task': dict(self.task), 'stop': self.stop_active,
                        'gaze': self.gaze_session or '',
                        'seq': seq, 'events': events,
                        'tts': self.speech.available()}

    from rclpy.executors import ExternalShutdownException

    rclpy.init(args=args)
    node = PhoneBridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.server.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
