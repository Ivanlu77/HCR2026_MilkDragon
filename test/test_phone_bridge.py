"""Tests for phone_bridge: motion summary, events and the HTTP answers."""

from http.server import ThreadingHTTPServer
import json
import threading
import urllib.error
import urllib.request

from mlkdrg_control.phone_bridge import (
    Events,
    gaze_opened,
    is_new,
    make_handler,
    motion_summary,
    Speech,
    wav_bytes,
)
import numpy as np
import pytest


@pytest.mark.parametrize('vx, vy, wz, action', [
    (0.0, 0.0, 0.0, 'still'),
    (0.02, 0.0, 0.1, 'still'),
    (0.2, 0.0, 0.0, 'forward'),
    (-0.2, 0.0, 0.0, 'backward'),
    (0.0, 0.2, 0.0, 'left'),
    (0.0, -0.2, 0.0, 'right'),
    (0.0, 0.0, 0.5, 'turn_left'),
    (0.0, 0.0, -0.5, 'turn_right'),
    (0.2, 0.0, 0.5, 'forward'),        # driving wins over turning
])
def test_motion_summary_action(vx, vy, wz, action):
    assert motion_summary(vx, vy, wz)['action'] == action


def test_events_numbered_and_bounded():
    events = Events(size=3)
    for i in range(5):
        events.add('task', state=str(i))
    items, seq = events.since(0)
    assert seq == 5
    assert [e['seq'] for e in items] == [3, 4, 5]
    assert events.since(4)[0][0]['state'] == '4'
    assert events.since(5)[0] == []


def test_wav_bytes_is_a_wav():
    data = wav_bytes(np.zeros(160, dtype=np.float32), 16000)
    assert data[:4] == b'RIFF' and data[8:12] == b'WAVE'
    assert len(data) == 44 + 320


class FakeBridge:
    def __init__(self, tmp_path):
        self.speech = Speech(tmp_path / 'missing.onnx')

    def snapshot(self, since):
        return {'ok': True, 'since': since}


@pytest.fixture
def server(tmp_path):
    httpd = ThreadingHTTPServer(('127.0.0.1', 0),
                                make_handler(FakeBridge(tmp_path)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f'http://127.0.0.1:{httpd.server_address[1]}'
    httpd.shutdown()


def test_state_answers_json_with_cors(server):
    with urllib.request.urlopen(server + '/state?since=7') as answer:
        assert answer.headers['Access-Control-Allow-Origin'] == '*'
        assert json.load(answer) == {'ok': True, 'since': 7}


def test_tts_without_voice_is_404(server):
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(server + '/tts?text=%E4%BD%A0%E5%A5%BD')
    assert error.value.code == 404
    assert error.value.headers['Access-Control-Allow-Origin'] == '*'


def test_unknown_path_is_404(server):
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(server + '/move?vx=1')
    assert error.value.code == 404


def test_is_new_skips_messages_from_before_the_start():
    assert is_new(100.0, 100.0)
    assert is_new(99.8, 100.0)            # clocks a little apart
    assert not is_new(90.0, 100.0)
    assert is_new(None, 100.0) and is_new(0, 100.0)


def test_gaze_opened_only_on_the_start_of_a_session():
    assert gaze_opened('acquiring', 'running')
    assert gaze_opened('idle', 'running')
    assert not gaze_opened('running', 'running')      # still the same one
    assert not gaze_opened(None, 'running')           # running before we came
    assert not gaze_opened('idle', 'acquiring')
    assert not gaze_opened('running', 'releasing')
