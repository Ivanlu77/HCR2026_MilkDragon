"""Tests for jetson_monitor's readers of /proc, /sys and tegrastats."""

import json

from arm_station import jetson_monitor as jm

ORIN = ('11-28-2026 22:00:00 RAM 3000/7620MB (lfb 2x4MB) SWAP 0/3810MB '
        '(cached 0MB) CPU [2%@1510,1%@1510,0%@729,0%@1510,off,off] '
        'EMC_FREQ 3%@2133 GR3D_FREQ 31%@[612] NVDEC off APE 174 '
        'cpu@46.5C soc2@45.968C gpu@46.093C tj@46.5C '
        'VDD_IN 4510mW/4501mW VDD_CPU_GPU_CV 476mW/470mW VDD_SOC 1428mW/1420mW')


def test_tegrastats_line():
    """An Orin tegrastats line gives GPU, EMC, power, temperatures, cores."""
    found = jm.tegrastats(ORIN)
    assert found['gpu_percent'] == 31.0 and found['gpu_mhz'] == 612.0
    assert found['emc_percent'] == 3.0
    assert found['power']['VDD_IN'] == {'mw': 4510, 'avg_mw': 4501}
    assert found['temps']['tj'] == 46.5
    assert found['cpu_cores'][0] == {'percent': 2.0, 'mhz': 1510.0}
    assert found['cpu_cores'][4] is None
    assert jm.tegrastats('nothing here') == {}


def test_cpu_shares_and_memory():
    """CPU shares come from /proc/stat deltas; memory from meminfo."""
    before = jm.cpu_lines('cpu 100 0 100 800 0 0 0 0\ncpu0 50 0 50 400 0 0 0 0')
    after = jm.cpu_lines('cpu 200 0 200 1400 0 0 0 0\ncpu0 100 0 50 450 0 0 0 0')
    busy = jm.shares(before, after)
    assert busy == {'cpu': 25.0, 'cpu0': 50.0}
    mem = jm.meminfo('MemTotal: 8000000 kB\nMemAvailable: 6000000 kB\n'
                     'Cached: 1024 kB\nSwapTotal: 2048 kB\nSwapFree: 1024 kB\n')
    assert mem['total_mb'] == 7812 and mem['used_mb'] == 1953
    assert mem['swap_used_mb'] == 1
    assert jm.meminfo('') is None


def test_chrony_offset():
    """The chronyc tracking output gives the source and a signed offset."""
    text = ('Reference ID    : C0A83201 (192.168.50.1)\n'
            'System time     : 0.000123456 seconds slow of NTP time\n'
            'Leap status     : Normal\n')
    assert jm.chrony(text) == {'source': '192.168.50.1',
                               'offset_ms': -0.123, 'status': 'Normal'}


def test_our_processes_are_always_listed():
    """The robot's processes stay in the list beside the busiest."""
    before = {1: ('busy', 0, 10, 'busy'), 2: ('python3', 0, 900,
              'python3 -m commands.policy_worker'),
              **{10 + i: (f'p{i}', 0, 1, f'p{i}') for i in range(10)}}
    after = {1: ('busy', 100, 10, 'busy'), 2: ('python3', 1, 900,
             'python3 -m commands.policy_worker'),
             **{10 + i: (f'p{i}', 50, 1, f'p{i}') for i in range(10)}}
    rows = jm.top_processes(before, after, 1.0, count=3)
    assert rows[0]['name'] == 'busy'
    assert any(r['role'] == 'policy worker' for r in rows)
    assert len(rows) == 4


def test_a_reading_is_json():
    """A reading of this machine is plain JSON."""
    class NoStats:
        process = None

        def fresh(self):
            return {}

        def close(self):
            pass

    monitor = jm.Monitor(stats=NoStats())
    reading = monitor.read()
    assert reading['memory']['total_mb'] > 0
    assert reading['cpu']['cores']
    assert json.loads(json.dumps(reading)) == reading
