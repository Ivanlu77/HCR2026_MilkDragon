"""Tests for the console's Debug workspace (console_probe), without ROS."""

import array
from pathlib import Path
import re

from geometry_msgs.msg import Twist
from mlkdrg_control import console_arm, console_probe
import pytest
from rclpy.qos import DurabilityPolicy, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, Image

SOURCE = Path(__file__).resolve().parents[1] / 'mlkdrg_control'


def test_a_message_is_summarized_without_its_big_fields():
    picture = Image(width=640, height=480, encoding='bgr8')
    picture.data = array.array('B', bytes(640 * 480 * 3))
    summary = console_probe.summarize(picture)
    assert summary['width'] == 640 and summary['encoding'] == 'bgr8'
    assert summary['data'] == f'<{640 * 480 * 3} items>'
    assert summary['header']['stamp'] == {'sec': 0, 'nanosec': 0}
    jpeg = CompressedImage(format='jpeg', data=b'\xff\xd8' * 10)
    assert console_probe.summarize(jpeg)['data'] == '<20 items>'
    twist = Twist()
    twist.linear.x = 0.123456789
    assert console_probe.summarize(twist)['linear']['x'] == 0.1235
    assert console_probe.summarize('x' * 300).endswith('…')
    assert console_probe.summarize([1, 2, 3]) == [1, 2, 3]
    assert console_probe.summarize(b'abc') == '<3 bytes>'


def test_latched_topics_are_read_latched_the_rest_best_effort():
    latched = console_probe.listen_qos([DurabilityPolicy.TRANSIENT_LOCAL])
    assert latched.durability == DurabilityPolicy.TRANSIENT_LOCAL
    assert latched.reliability == ReliabilityPolicy.RELIABLE
    for mixed in ([], [DurabilityPolicy.VOLATILE],
                  [DurabilityPolicy.TRANSIENT_LOCAL, DurabilityPolicy.VOLATILE]):
        qos = console_probe.listen_qos(mixed)
        assert qos.reliability == ReliabilityPolicy.BEST_EFFORT
        assert qos.durability == DurabilityPolicy.VOLATILE


def test_a_module_is_as_bad_as_its_worst_check():
    module = console_probe.BY_ID['base']
    checks = {'wheel_serial': {'status': 'ok'}, 'base': {'status': 'off'}}
    assert console_probe.module_status(module, set(), checks) == 'ok'
    checks['base']['status'] = 'error'
    assert console_probe.module_status(module, set(), checks) == 'error'
    safety = console_probe.BY_ID['safety']
    assert console_probe.module_status(safety, set(), {}) == 'off'
    assert console_probe.module_status(safety, {'safety_stop'}, {}) == 'ok'


def test_rate_size_and_age_of_a_topic():
    stats = console_probe.TopicStats(window_s=2.0)
    assert stats.age(0.0) is None and stats.rate(0.0) == 0
    for i in range(20):
        stats.add(b'x' * 1000, 10.0 + i * 0.1)
    now = 12.0
    assert stats.rate(now) == pytest.approx(10.0)
    assert stats.bytes_per_s(now) == pytest.approx(10000.0)
    assert stats.age(now) == pytest.approx(0.1)
    assert stats.count == 20 and stats.latest == b'x' * 1000


def test_the_modules_name_real_checks_pages_and_actions():
    console = (SOURCE / 'debug_console.py').read_text(encoding='utf-8')
    arm = (SOURCE / 'console_arm.py').read_text(encoding='utf-8')
    known = set(re.findall(r"add\((?:hardware|software),\s*'(\w+)'", console))
    known |= set(re.findall(r"path_check\('(\w+)'", console))
    known |= set(re.findall(r"'(arm_\w+|wrist_\w+)'", arm))
    for side in ('left', 'right'):      # f'arm_{side}', f'wrist_{side}'
        assert "f'arm_{side}'" in arm and "f'wrist_{side}'" in arm
        known |= {f'arm_{side}', f'wrist_{side}'}
    pages = {'run', 'tasks', 'map', 'manual', 'policy', 'system'}
    assert len({m['id'] for m in console_probe.MODULES}) == len(
        console_probe.MODULES)
    for module in console_probe.MODULES:
        assert module['nodes'] and module['page'] in pages, module['id']
        for check in module['checks']:
            assert check in known, (module['id'], check)
        for action in module.get('actions', ()):
            assert action in console_probe.ACTIONS
    words = (SOURCE / 'console_skin' / 'words.js').read_text(encoding='utf-8')
    for module in console_probe.MODULES:
        assert f"'{module['name']}':" in words
        assert f"'{module['start']}':" in words


def test_only_the_logs_of_module_nodes_are_kept():
    probe = console_probe.Probe(node=None, clock=lambda: 0.0)
    probe.log('safety_stop', 'WARN', 'stop', 1.0)
    probe.log('rtabmap.rtabmap', 'INFO', 'loaded', 2.0)
    probe.log('someone_else', 'INFO', 'x', 3.0)
    assert [line['node'] for line in probe.logs['safety_stop']] == [
        'safety_stop']
    assert probe.logs['rtabmap'][0]['text'] == 'loaded'
    assert 'someone_else' not in probe.logs
    assert not probe.want('no_such_module')
    assert probe.want('safety')


def test_socket_buffers(tmp_path):
    core = tmp_path / 'net' / 'core'
    core.mkdir(parents=True)
    for name in ('rmem_max', 'wmem_max', 'rmem_default', 'wmem_default'):
        (core / name).write_text('212992\n')
    found = console_arm.socket_buffers(str(tmp_path))
    assert found['values']['net.core.rmem_max'] == 212992
    assert found['ok'] is False
    (core / 'rmem_max').write_text('2147483647\n')
    (core / 'wmem_max').write_text('2147483647\n')
    assert console_arm.socket_buffers(str(tmp_path))['ok'] is False
    (core / 'rmem_default').write_text('8388608\n')
    (core / 'wmem_default').write_text('8388608\n')
    assert console_arm.socket_buffers(str(tmp_path))['ok'] is True
    assert console_arm.socket_buffers(str(tmp_path / 'none'))['ok'] is None
