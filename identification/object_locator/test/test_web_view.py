import json
import threading
import time
import urllib.request

import pytest

from object_locator.web_view import LiveWebServer

JPEG = b'\xff\xd8fake-jpeg\xff\xd9'


@pytest.fixture
def server():
    web = LiveWebServer('127.0.0.1', 0, target='pill_bottle')
    web.start()
    yield web
    web.stop()


def get(web, path, timeout=3):
    return urllib.request.urlopen(f'http://127.0.0.1:{web.port}{path}',
                                  timeout=timeout)


def test_page_and_objects(server):
    page = get(server, '/').read().decode()
    assert 'stream.mjpg' in page and 'objects.json' in page

    empty = json.load(get(server, '/objects.json'))
    assert empty == {'objects': [], 'fps': 0.0, 'age_s': None,
                     'target': 'pill_bottle'}

    obj = {'label': 'pill_bottle', 'confidence': 0.8, 'x': 1.1, 'y': 0.1,
           'z': -0.05, 'distance': 1.11}
    server.update([obj], 14.86, JPEG)
    data = json.load(get(server, '/objects.json'))
    assert data['objects'] == [obj]
    assert data['fps'] == 14.9
    assert 0 <= data['age_s'] < 1


def test_snapshot(server):
    with pytest.raises(urllib.error.HTTPError):
        get(server, '/snapshot.jpg')
    server.update([], 10.0, JPEG)
    assert get(server, '/snapshot.jpg').read() == JPEG


def test_stream_sends_new_frames(server):
    def feed():
        for _ in range(20):
            time.sleep(0.05)
            server.update([], 10.0, JPEG)

    threading.Thread(target=feed, daemon=True).start()
    stream = get(server, '/stream.mjpg')
    assert stream.headers['Content-Type'].startswith(
        'multipart/x-mixed-replace')
    chunk = stream.read(200)
    assert b'--frame' in chunk and JPEG in chunk
    assert server.streaming_clients == 1
    stream.close()


def test_unknown_path(server):
    with pytest.raises(urllib.error.HTTPError) as err:
        get(server, '/nope')
    assert err.value.code == 404
