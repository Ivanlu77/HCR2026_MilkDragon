"""
The leader arms on the laptop, the followers on the arm Jetson: the link.

The two SO101 leader arms are plugged into the laptop. ``leader_bridge``
(there) reads them and publishes their joints; the arm Jetson's
``remote_so_leader`` teleoperator (``remote_leader.py``) reads that and
can drive the leaders back (DAgger's handover: the leaders go to where
the followers are before a person takes over). Over the Ethernet cable,
with ZeroMQ, like the head camera:

* state, laptop -> Jetson, PUB/SUB on ``STATE_PORT``, ``hz`` times a
  second: ``{"seq", "action": {left_shoulder_pan.pos: ..., ...},
  "torque": bool, "error": str}``.
* commands, Jetson -> laptop, PUSH/PULL on ``COMMAND_PORT``:
  ``{"cmd": "goal", "goal": {key: value}}`` (move the leaders there; only
  with their torque on) and ``{"cmd": "torque", "on": bool}``.

The age of the state is measured where it arrives (the two clocks are
not the same one). No LeRobot imports: the tests and the console use it.
"""

import json
import threading
import time

STATE_PORT = 5571
COMMAND_PORT = 5572
SIDES = ('left', 'right')
MOTORS = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex',
          'wrist_roll', 'gripper')
KEYS = tuple(f'{side}_{motor}.pos' for side in SIDES for motor in MOTORS)


def state_message(seq, action, torque, error=''):
    """Return one state message (bytes) for the leaders' joints."""
    return json.dumps({
        'seq': int(seq),
        'action': {key: float(action[key]) for key in KEYS if key in action},
        'torque': bool(torque),
        'error': str(error or ''),
    }).encode()


def parse_state(data):
    """
    Return a state message as a dict, or None if it is not one.

    Its ``action`` must have every joint of both arms as a finite number.
    """
    try:
        message = json.loads(data)
        action = {key: float(message['action'][key]) for key in KEYS}
    except (ValueError, TypeError, KeyError):
        return None
    if any(value != value or value in (float('inf'), float('-inf'))
           for value in action.values()):
        return None
    return {'seq': int(message.get('seq') or 0), 'action': action,
            'torque': bool(message.get('torque')),
            'error': str(message.get('error') or '')}


def goal_message(goal):
    """Return the command moving the leaders to ``goal`` (joint -> value)."""
    return json.dumps({'cmd': 'goal', 'goal': {
        key: float(value) for key, value in goal.items() if key in KEYS}
    }).encode()


def torque_message(on):
    """Return the command turning the leaders' torque on or off."""
    return json.dumps({'cmd': 'torque', 'on': bool(on)}).encode()


def parse_command(data):
    """Return ``('goal', {key: value})``, ``('torque', bool)`` or None."""
    try:
        message = json.loads(data)
        name = message['cmd']
        if name == 'goal':
            goal = {key: float(value)
                    for key, value in message['goal'].items() if key in KEYS}
            return ('goal', goal) if goal else None
        if name == 'torque':
            return ('torque', bool(message['on']))
    except (ValueError, TypeError, KeyError, AttributeError):
        pass
    return None


class LinkClient:
    """
    The arm Jetson's end: the leaders' latest state, and commands to them.

    A thread receives the state; :meth:`latest` gives the newest and how
    old it is. ``zmq`` is the pyzmq module (given by the tests).
    """

    def __init__(self, host, state_port=STATE_PORT, command_port=COMMAND_PORT,
                 zmq=None, clock=time.monotonic):
        if zmq is None:
            import zmq
        self.zmq = zmq
        self.clock = clock
        self.address = (f'tcp://{host}:{state_port}',
                        f'tcp://{host}:{command_port}')
        self.context = zmq.Context()
        self.lock = threading.Lock()
        self.state = None           # the newest parse_state()
        self.received_at = None     # clock() when it came
        self.count = 0
        self.closed = threading.Event()
        self.sub = self.push = None
        self.thread = None

    def start(self):
        """Connect both sockets and start receiving."""
        zmq = self.zmq
        self.sub = self.context.socket(zmq.SUB)
        self.sub.setsockopt(zmq.SUBSCRIBE, b'')
        self.sub.setsockopt(zmq.RCVHWM, 10)
        self.sub.setsockopt(zmq.LINGER, 0)
        self.sub.connect(self.address[0])
        self.push = self.context.socket(zmq.PUSH)
        self.push.setsockopt(zmq.SNDHWM, 100)
        self.push.setsockopt(zmq.LINGER, 0)
        self.push.connect(self.address[1])
        self.thread = threading.Thread(target=self._receive, daemon=True)
        self.thread.start()

    def _receive(self):
        poller = self.zmq.Poller()
        poller.register(self.sub, self.zmq.POLLIN)
        while not self.closed.is_set():
            try:
                if not dict(poller.poll(100)):
                    continue
                data = self.sub.recv(self.zmq.NOBLOCK)
            except Exception:   # noqa: BLE001 - closed under us
                if self.closed.is_set():
                    return
                time.sleep(0.05)
                continue
            self.receive(data)

    def receive(self, data):
        """Take one state message (the thread calls it; so do the tests)."""
        state = parse_state(data)
        if state is None:
            return
        with self.lock:
            self.state = state
            self.received_at = self.clock()
            self.count += 1

    def latest(self):
        """Return ``(state, age_s)``; ``(None, None)`` before the first."""
        with self.lock:
            if self.state is None:
                return None, None
            return self.state, self.clock() - self.received_at

    def wait_first(self, timeout_s):
        """Wait for a state; return whether one came."""
        deadline = self.clock() + timeout_s
        while self.clock() < deadline:
            if self.latest()[0] is not None:
                return True
            time.sleep(0.02)
        return self.latest()[0] is not None

    def _send(self, data):
        try:
            self.push.send(data, self.zmq.NOBLOCK)
            return True
        except Exception:   # noqa: BLE001 - the bridge is not there
            return False

    def send_goal(self, goal):
        """Ask the leaders to move to ``goal``; return whether it was sent."""
        return self._send(goal_message(goal))

    def set_torque(self, on):
        """Turn the leaders' torque on or off; return whether it was sent."""
        return self._send(torque_message(on))

    def close(self):
        """Stop receiving and close the sockets."""
        self.closed.set()
        if self.thread is not None:
            self.thread.join(1.0)
        for socket in (self.sub, self.push):
            if socket is not None:
                socket.close(0)
        self.context.term()
