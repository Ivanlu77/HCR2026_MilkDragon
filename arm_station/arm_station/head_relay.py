"""
The head camera from the main Jetson, as a LeRobot ZMQ camera. No ROS.

The main Jetson publishes the head picture as a normal JPEG
(``/arm/head/image/compressed``). LeRobot's ZMQ camera
(``--robot.cameras={head: {type: zmq, ...}}``) wants JSON messages
``{"timestamps": {name: t}, "images": {name: base64 JPEG}}`` on a ZMQ PUB
socket, and decodes the JPEG with ``cv2.imdecode`` without converting the
colours. So the picture is re-encoded with its channels in RGB order, as
the OAK-D stream used during data collection did:
the policy then gets RGB, as in training.

LeRobot's ZMQ camera gives up after about a minute without a picture (its
read thread ends after 11 timeouts of 5 s), and a loaded policy would then
have no head camera. While no policy runs, :meth:`HeadRelay.repeat` sends
the last picture again so that a policy kept loaded between runs keeps
its camera; ``received`` counts only real arrivals, so the checks before
and during a run never see a repeated picture as a new one.
"""

import base64
import collections
import threading
import time


def to_lerobot_jpeg(jpeg, quality=95):
    """Return the JPEG re-encoded with RGB channel order, or None."""
    import cv2
    import numpy as np
    picture = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8),
                           cv2.IMREAD_COLOR)
    if picture is None:
        return None
    picture = cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)
    done, encoded = cv2.imencode('.jpg', picture,
                                 [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return encoded.tobytes() if done else None


def message(jpeg, name='head', now=None):
    """Return the JSON-ready message LeRobot's ZMQ camera reads."""
    return {
        'timestamps': {name: time.time() if now is None else now},
        'images': {name: base64.b64encode(jpeg).decode('ascii')},
    }


class Rate:
    """Arrivals of something, for its rate and its age (thread-safe)."""

    def __init__(self, clock=time.monotonic, window=2.0):
        self.clock = clock
        self.window = window
        self.times = collections.deque(maxlen=200)
        # Arrivals come on one executor thread, the status is read on
        # another: iterating while one is added raised and killed the node.
        self.lock = threading.Lock()

    def add(self):
        """Record one arrival now."""
        with self.lock:
            self.times.append(self.clock())

    def age(self):
        """Return seconds since the last arrival, or None."""
        with self.lock:
            return self.clock() - self.times[-1] if self.times else None

    def hz(self):
        """Return arrivals per second over the window."""
        now = self.clock()
        with self.lock:
            recent = sum(1 for t in self.times if now - t <= self.window)
        return recent / self.window


class HeadRelay:
    """Serve the head pictures on a local ZMQ PUB socket."""

    def __init__(self, port, name='head'):
        import zmq
        self.name = name
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.PUB)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.SNDHWM, 2)
        self.socket.bind(f'tcp://127.0.0.1:{int(port)}')
        self.received = Rate()
        self.send_lock = threading.Lock()   # a ZMQ socket is not thread-safe
        self.last = None                    # the last converted picture
        self.sent_at = None

    def _send(self, converted):
        with self.send_lock:
            self.socket.send_json(message(converted, self.name))
            self.sent_at = time.monotonic()

    def publish(self, jpeg):
        """Send one picture (a normal JPEG). Returns whether it was sent."""
        self.received.add()
        converted = to_lerobot_jpeg(bytes(jpeg))
        if converted is None:
            return False
        self.last = converted
        self._send(converted)
        return True

    def repeat(self, gap_s=1.0):
        """Send the last picture again if nothing was sent for ``gap_s``."""
        last, sent_at = self.last, self.sent_at
        if last is None or (sent_at is not None
                            and time.monotonic() - sent_at < gap_s):
            return False
        self._send(last)
        return True

    def close(self):
        """Close the socket."""
        with self.send_lock:
            self.socket.close(0)
        self.context.term()
