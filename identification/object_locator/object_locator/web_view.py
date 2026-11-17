"""A tiny built-in web page for watching object_locator live (no ROS, no Qt).

    http://localhost:8080/              video with boxes + live coordinates
    http://localhost:8080/stream.mjpg   the video alone (MJPEG)
    http://localhost:8080/objects.json  the latest objects as JSON

Only the Python standard library is used. The server runs in background
threads; the node hands it each new JPEG frame and object list.
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>object_locator live</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 body { margin: 0; padding: 16px; background: #111; color: #eee;
        font: 15px system-ui, sans-serif; }
 h1 { font-size: 18px; margin: 0 0 12px; }
 .wrap { display: flex; flex-wrap: wrap; gap: 16px; align-items: flex-start; }
 img { max-width: 100%; width: 640px; background: #222; border-radius: 6px; }
 table { border-collapse: collapse; min-width: 320px; }
 th, td { padding: 6px 10px; text-align: right; border-bottom: 1px solid #333; }
 th:first-child, td:first-child { text-align: left; }
 #status { margin: 8px 0; color: #9c9; }
 .none { color: #c99; }
 .note { color: #999; font-size: 13px; margin-top: 10px; max-width: 420px; }
</style></head><body>
<h1>object_locator: live detections</h1>
<div class="wrap">
 <img src="stream.mjpg" alt="live camera">
 <div>
  <div id="status">connecting...</div>
  <table><thead><tr><th>object</th><th>conf</th><th>x fwd</th>
   <th>y left</th><th>z up</th><th>dist</th></tr></thead>
   <tbody id="rows"></tbody></table>
  <div class="note">Metres from the camera: x forward, y left (+) / right (-),
   z up (+) / down (-).</div>
 </div>
</div>
<script>
const fmt = (v, sign) => (sign && v >= 0 ? '+' : '') + v.toFixed(2);
async function poll() {
  try {
    const r = await fetch('objects.json', {cache: 'no-store'});
    const d = await r.json();
    const rows = d.objects.map(o => `<tr><td>${o.label}</td>
      <td>${o.confidence.toFixed(2)}</td><td>${fmt(o.x)}</td>
      <td>${fmt(o.y, true)}</td><td>${fmt(o.z, true)}</td>
      <td>${fmt(o.distance)}</td></tr>`).join('');
    document.getElementById('rows').innerHTML = rows ||
      `<tr><td colspan="6" class="none">no ${d.target || 'objects'} in view</td></tr>`;
    const age = d.age_s == null ? 'waiting for camera' :
      (d.age_s > 2 ? `no new frame for ${d.age_s.toFixed(0)} s` : `${d.fps.toFixed(1)} fps`);
    document.getElementById('status').textContent = age;
  } catch (e) {
    document.getElementById('status').textContent = 'node not reachable';
  }
  setTimeout(poll, 200);
}
poll();
</script></body></html>
"""


class LiveWebServer:
    """Serve the newest JPEG as MJPEG and the newest objects as JSON."""

    def __init__(self, host='127.0.0.1', port=8080, target=''):
        self.host = host
        self.port = port
        self.target = target
        self._cond = threading.Condition()
        self._jpeg = None
        self._frame_id = 0
        self._objects = []
        self._fps = 0.0
        self._updated = None
        self._clients = 0
        self._server = None
        self._thread = None
        self._running = False

    @property
    def streaming_clients(self):
        """Number of browsers currently receiving the video."""
        return self._clients

    @property
    def url(self):
        host = 'localhost' if self.host in ('127.0.0.1', '0.0.0.0') else (
            self.host)
        return f'http://{host}:{self.port}/'

    def update(self, objects, fps, jpeg=None):
        """Store the latest objects (list of dicts) and optionally a frame."""
        with self._cond:
            self._objects = objects
            self._fps = fps
            self._updated = time.monotonic()
            if jpeg is not None:
                self._jpeg = jpeg
                self._frame_id += 1
                self._cond.notify_all()

    def _snapshot(self):
        with self._cond:
            age = (None if self._updated is None
                   else time.monotonic() - self._updated)
            return {'objects': self._objects, 'fps': round(self._fps, 1),
                    'age_s': None if age is None else round(age, 2),
                    'target': self.target}

    def _next_frame(self, last_id, timeout=1.0):
        with self._cond:
            self._cond.wait_for(
                lambda: not self._running or self._frame_id != last_id,
                timeout=timeout)
            return self._frame_id, self._jpeg

    def start(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass  # keep the node's terminal quiet

            def _send(self, body, content_type):
                self.send_response(200)
                self.send_header('Content-Type', content_type)
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path = self.path.split('?')[0]
                if path in ('/', '/index.html'):
                    self._send(PAGE.encode(), 'text/html; charset=utf-8')
                elif path == '/objects.json':
                    self._send(json.dumps(server._snapshot()).encode(),
                               'application/json')
                elif path == '/snapshot.jpg':
                    _, jpeg = server._next_frame(-1, timeout=0)
                    if jpeg is None:
                        self.send_error(503, 'No frame yet')
                    else:
                        self._send(jpeg, 'image/jpeg')
                elif path == '/stream.mjpg':
                    self._stream()
                else:
                    self.send_error(404)

            def _stream(self):
                self.send_response(200)
                self.send_header('Content-Type',
                                 'multipart/x-mixed-replace; boundary=frame')
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                with server._cond:
                    server._clients += 1
                last = -1
                try:
                    while server._running:
                        last, jpeg = server._next_frame(last)
                        if jpeg is None:
                            continue
                        self.wfile.write(
                            b'--frame\r\nContent-Type: image/jpeg\r\n'
                            b'Content-Length: ' + str(len(jpeg)).encode()
                            + b'\r\n\r\n' + jpeg + b'\r\n')
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass  # browser closed the page
                finally:
                    with server._cond:
                        server._clients -= 1

        self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        self._server.daemon_threads = True
        self.port = self._server.server_address[1]
        self._running = True
        self._thread = threading.Thread(target=self._server.serve_forever,
                                        daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        with self._cond:
            self._cond.notify_all()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
