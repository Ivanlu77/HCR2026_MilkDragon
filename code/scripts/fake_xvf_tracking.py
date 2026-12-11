#!/usr/bin/env python3
"""
Stand-in for the XVF3800 sound-localization service's ``/api/tracking``.

Lets ``speaker_turn`` be tested without the microphone array. Serves the
same JSON fields the real service returns. Set the simulated speaker
from another terminal::

    python3 scripts/fake_xvf_tracking.py              # silent at start
    curl -X POST localhost:8765/speak -d '{"deg": 90}'  # speaker on the left
    curl -X POST localhost:8765/silence

``deg`` is the service's convention: robot front 0, [0, 360).
"""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import threading
import time

STATE = {'deg': None, 'since': None}
LOCK = threading.Lock()


def tracking():
    with LOCK:
        deg = STATE['deg']
        since = STATE['since']
    valid = deg is not None
    return {
        'valid': valid,
        'azimuth_rad': math.radians(deg % 360.0) if valid else None,
        'frame_id': 'microphone_robot_forward',
        'speech_detected': valid,
        'measurement_stamp': time.time() if valid else None,
        'age_ms': 50.0 if valid else None,
        'direction_status': 'available' if valid else 'unavailable',
        'target_azimuth': deg % 360.0 if valid else None,
        'speaking_for_s': time.time() - since if valid else None,
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _reply(self, body, status=200):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == '/api/tracking':
            self._reply(tracking())
        else:
            self._reply({'error': 'not found'}, 404)

    def do_POST(self):
        length = int(self.headers.get('Content-Length') or 0)
        try:
            body = json.loads(self.rfile.read(length) or b'{}')
        except ValueError:
            self._reply({'error': 'bad json'}, 400)
            return
        with LOCK:
            if self.path == '/speak':
                STATE['deg'] = float(body.get('deg', 0.0))
                STATE['since'] = time.time()
            elif self.path == '/silence':
                STATE['deg'] = STATE['since'] = None
            else:
                self._reply({'error': 'not found'}, 404)
                return
        self._reply(tracking())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f'fake XVF tracking on http://{args.host}:{args.port}/api/tracking')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
