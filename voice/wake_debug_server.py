"""Local read-only openWakeWord diagnostics using the robot's reSpeaker capture."""
import argparse
import base64
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import queue
import signal
import sys
import threading
import time

import numpy as np
from openwakeword.model import Model

from wake_test import BLOCK_SIZE, MODEL_PATHS, THRESHOLD, VOICE_DIR
from xvf_client import Rechunker

PAGE = """<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>openWakeWord 调试</title>
<style>
body{font:17px system-ui;background:#f5f7fa;color:#172338;margin:3rem auto;padding:0 1.2rem;max-width:46rem}
table{width:100%;text-align:left;border-collapse:collapse;background:white}
th,td{padding:.8rem;border-bottom:1px solid #dce3ed} button{font:inherit;padding:.5rem .9rem}
small{color:#48576a}
</style>
<h1>openWakeWord 调试</h1>
<p id="state">正在连接 reSpeaker…</p>
<p>说 <strong>Milk Dragon</strong> 或 <strong>Hey Nailong</strong>，查看实时分数和最近 3 秒内的峰值。</p>
<table><thead><tr><th>模型</th><th>当前</th><th>3 秒峰值</th></tr></thead><tbody id="scores"></tbody></table>
<p id="stats"></p><h2>最近命中</h2><ol id="hits"></ol>
<script>
const labels = {MilkDragon:'Milk Dragon', hey_nailong:'Hey Nailong'};
const el = id => document.getElementById(id);
async function update() {
  try {
    const res = await fetch('/api/scores', {cache:'no-store'});
    if (!res.ok) throw new Error(res.status);
    const data = await res.json();
    el('state').textContent = data.ready ? 'reSpeaker 音频正在输入' : '等待麦克风音频';
    el('stats').textContent = '阈值 ' + data.threshold.toFixed(2) + ' · 麦克风电平 ' +
      (data.dbfs === null ? '—' : data.dbfs.toFixed(1) + ' dBFS') + ' · 已处理 ' + data.blocks + ' 块';
    el('scores').replaceChildren(...Object.entries(data.scores).map(([name, score]) => {
      const row = document.createElement('tr');
      for (const value of [labels[name] || name, score.toFixed(3), data.peaks[name].toFixed(3)]) {
        row.insertCell().textContent = value;
      }
      return row;
    }));
    el('hits').replaceChildren(...data.hits.map(hit => {
      const item = document.createElement('li');
      item.textContent = new Date(hit.time * 1000).toLocaleTimeString() + ' · ' +
        (labels[hit.model] || hit.model) + ' · ' + hit.score.toFixed(3);
      return item;
    }));
  } catch {
    el('state').textContent = '调试服务未连接';
  } finally {
    setTimeout(update, 250);
  }
}
update();
</script></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8090)
    args = parser.parse_args()
    sound_dir = VOICE_DIR.parent / 'sound_localization'
    sys.path.insert(0, str(sound_dir))
    from server import audio

    model = Model(wakeword_models=[str(path) for path in MODEL_PATHS],
                  inference_framework='onnx')
    scores = dict.fromkeys(model.models, 0.0)
    history = deque(maxlen=40)
    hits = deque(maxlen=10)
    last_hit = {}
    stats = {'blocks': 0, 'dbfs': None}
    lock = threading.Lock()
    stopping = threading.Event()
    subscriber = audio.service.subscribe()

    def score_audio():
        rechunker = Rechunker(BLOCK_SIZE)
        previous = None
        while not stopping.is_set():
            try:
                block = subscriber.get(timeout=0.5)
            except queue.Empty:
                continue
            if previous is not None and block['sequence'] != previous + 1:
                rechunker.reset()
                model.reset()
            previous = block['sequence']
            for pcm in rechunker.push(base64.b64decode(block['pcm_base64'])):
                values = {name: float(value) for name, value in model.predict(pcm).items()}
                power = float(np.mean((pcm.astype(np.float32) / 32768) ** 2))
                now = time.monotonic()
                with lock:
                    scores.update(values)
                    history.append((now, values))
                    stats['blocks'] += 1
                    stats['dbfs'] = float(10 * np.log10(max(power, 1e-10)))
                    for name, value in values.items():
                        if value >= THRESHOLD and now - last_hit.get(name, -10) >= 1:
                            last_hit[name] = now
                            hits.appendleft({'model': name, 'score': value, 'time': time.time()})
                            print(f'{name}: {value:.3f}', flush=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            if self.path == '/':
                payload, kind = PAGE.encode(), 'text/html; charset=utf-8'
            elif self.path == '/api/scores':
                cutoff = time.monotonic() - 3
                with lock:
                    peaks = dict.fromkeys(scores, 0.0)
                    for stamp, values in history:
                        if stamp >= cutoff:
                            for name, value in values.items():
                                peaks[name] = max(peaks[name], value)
                    data = dict(stats, scores=dict(scores), peaks=peaks, hits=list(hits))
                data.update(ready=audio.service.ready(), threshold=THRESHOLD)
                payload, kind = json.dumps(data).encode(), 'application/json'
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    with ThreadingHTTPServer(('127.0.0.1', args.port), Handler) as http:
        audio.start()
        worker = threading.Thread(target=score_audio, daemon=True)
        worker.start()
        print(f'openWakeWord debug ready on localhost:{args.port}', flush=True)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            stopping.set()
            audio.service.unsubscribe(subscriber)
            audio.stop()
            worker.join(timeout=1)


if __name__ == '__main__':
    main()
