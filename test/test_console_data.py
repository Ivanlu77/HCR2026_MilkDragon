"""Tests for the console's Data page parts (console_data)."""

import sys

from mlkdrg_control import console_data


def test_the_bridge_command_runs_leader_bridge_with_both_ports():
    command = console_data.bridge_command('/py', '/dev/l', '/dev/r', '192.168.50.1')
    assert command[:4] == ['/py', '-u', '-m', 'commands.leader_bridge']
    assert command[command.index('--left-port') + 1] == '/dev/l'
    assert command[command.index('--bind') + 1] == '192.168.50.1'


def test_the_bridge_summary_follows_its_events():
    now = [10.0]
    bridge = console_data.LeaderBridge(clock=lambda: now[0])
    bridge.state = 'starting'
    bridge.take('some log line\n')
    bridge.take('@@ {"event": "ready"}\n')
    assert bridge.summary()['state'] == 'starting'     # no stats yet
    bridge.take('@@ {"event": "stats", "hz": 59.5, "torque": false, '
                '"error": "", "command_age_s": 0.4}\n')
    summary = bridge.summary()
    assert summary['state'] == 'ready' and summary['hz'] == 59.5
    assert summary['command_age_s'] == 0.4 and summary['log'] == ['some log line']
    now[0] += 10
    assert bridge.summary()['state'] == 'stuck'
    bridge.take('@@ {"event": "failed", "error": "no port"}\n')
    assert bridge.summary()['state'] == 'failed'
    assert bridge.summary()['error'] == 'no port'


def test_a_bridge_that_exits_has_failed(tmp_path):
    bridge = console_data.LeaderBridge()
    error = bridge.start([sys.executable, '-c', 'import sys; print("boom"); sys.exit(2)'],
                         str(tmp_path))
    assert error == ''
    for _ in range(100):
        if bridge.summary()['state'] == 'failed':
            break
        import time
        time.sleep(0.02)
    assert bridge.summary()['state'] == 'failed'
    assert 'boom' in bridge.summary()['error']
    assert not bridge.running()


def test_sync_copies_one_dataset_with_rsync_over_ssh(tmp_path):
    command, target = console_data.Sync().command(
        'me@arm', '~/.ssh/key', '/home/me/data/', 'jay/rollout_box', str(tmp_path))
    assert command[0] == 'rsync' and command[-2] == 'me@arm:/home/me/data/jay/rollout_box/'
    assert target == f'{tmp_path}/jay/rollout_box/' and command[-1] == target
    assert 'BatchMode=yes' in command[command.index('-e') + 1]


def test_the_data_summary_says_whether_it_is_fresh():
    assert console_data.data_summary(None, None) is None
    summary = console_data.data_summary({'state': 'OPEN'}, 0.5)
    assert summary['fresh'] and summary['state'] == 'OPEN'
    assert not console_data.data_summary({'state': 'OPEN'}, 5.0)['fresh']
