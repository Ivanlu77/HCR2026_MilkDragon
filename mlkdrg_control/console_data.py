"""
Recording training data, as the console's Data page drives it. No ROS imports.

The data is recorded on the arm Jetson (arm_station's data worker, see
``arm_station/commands/data_worker.py``), with the leader arms plugged
into this laptop. This module has the laptop's parts:

* :class:`LeaderBridge`: the ``leader_bridge`` process that reads the
  leader arms and sends them over the cable (``commands/leader_bridge.py``
  of arm_station, run with the LeRobot Python);
* :class:`Sync`: copying a dataset from the arm Jetson to this laptop
  with rsync over ssh;
* :func:`data_summary`: what the page needs from the station's
  ``/arm_station/data/status``.
"""

import json
import os
import signal
import subprocess
import threading
import time

DATA_STALE_S = 2.0          # /arm_station/data/status comes at 2 Hz
BRIDGE_STALE_S = 3.0        # leader_bridge reports once a second


def bridge_command(python, left_port, right_port, bind, leader_id='leader_arm'):
    """Return the command that runs ``leader_bridge``."""
    return [python, '-u', '-m', 'commands.leader_bridge',
            '--left-port', left_port, '--right-port', right_port,
            '--bind', bind, '--id', leader_id]


class LeaderBridge:
    """The leader_bridge child process and what it last said."""

    def __init__(self, popen=subprocess.Popen, clock=time.monotonic):
        self.popen, self.clock = popen, clock
        self.lock = threading.Lock()
        self.child = None
        self.state = 'off'          # off, starting, ready, failed
        self.error = ''
        self.stats = {}
        self.stats_at = None
        self.lines = []

    def start(self, command, cwd, env=None):
        """Start it; return an error or ''."""
        with self.lock:
            if self.child is not None and self.child.poll() is None:
                return ''
            try:
                child = self.popen(
                    command, cwd=cwd, env={**os.environ, **(env or {})},
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL, text=True, bufsize=1,
                    start_new_session=True)
            except OSError as error:
                self.state, self.error = 'failed', str(error)
                return str(error)
            self.child = child
            self.state, self.error, self.stats = 'starting', '', {}
            self.stats_at = None
            self.lines = []
        threading.Thread(target=self._read, args=(child,), daemon=True).start()
        return ''

    def _read(self, child):
        for line in child.stdout:
            self.take(line)
        code = child.wait()
        with self.lock:
            if self.child is child:
                if self.state != 'off':
                    self.state = 'failed' if code else 'off'
                    if code and not self.error:
                        self.error = (f'leader_bridge exited ({code}): '
                                      + ' | '.join(self.lines[-2:]))
                self.child = None

    def take(self, line):
        """Take one line of its output (the reader calls it)."""
        line = line.rstrip('\n')
        if not line.startswith('@@ '):
            with self.lock:
                self.lines.append(line)
                del self.lines[:-20]
            return
        try:
            event = json.loads(line[3:])
        except ValueError:
            return
        with self.lock:
            name = event.get('event')
            if name == 'ready':
                self.state = 'ready'
            elif name == 'failed':
                self.state, self.error = 'failed', str(event.get('error', ''))
            elif name == 'stats':
                self.stats = event
                self.stats_at = self.clock()

    def stop(self):
        """Stop it (the leaders' torque goes off); wait a little."""
        with self.lock:
            child = self.child
            self.state = 'off'
        if child is None or child.poll() is not None:
            return
        try:
            os.killpg(child.pid, signal.SIGTERM)
            child.wait(5.0)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
        except ProcessLookupError:
            pass

    def running(self):
        with self.lock:
            return self.child is not None and self.child.poll() is None

    def summary(self):
        """Return what the page shows about the leaders."""
        with self.lock:
            stats, at = dict(self.stats), self.stats_at
            age = None if at is None else self.clock() - at
            state = self.state
            if state == 'ready' and (age is None or age > BRIDGE_STALE_S):
                state = 'starting' if age is None else 'stuck'
            return {
                'state': state, 'error': self.error or stats.get('error', ''),
                'hz': stats.get('hz'), 'torque': stats.get('torque'),
                # The arm Jetson last sent a command this long ago.
                'command_age_s': stats.get('command_age_s'),
                'log': list(self.lines[-3:]),
            }


class Sync:
    """Copy datasets from the arm Jetson with rsync, one at a time."""

    def __init__(self, popen=subprocess.Popen):
        self.popen = popen
        self.lock = threading.Lock()
        self.child = None
        self.name = ''
        self.state = 'idle'         # idle, copying, done, failed
        self.detail = ''
        self.target = ''

    def command(self, ssh, key, remote_dir, name, local_dir):
        """Return the rsync command that copies dataset ``name``."""
        source = f'{ssh}:{remote_dir.rstrip("/")}/{name}/'
        target = os.path.join(os.path.expanduser(local_dir), name) + '/'
        shell = (f'ssh -i {os.path.expanduser(key)} -o BatchMode=yes '
                 '-o ConnectTimeout=5')
        return ['rsync', '-a', '--partial', '--info=progress2', '-e', shell,
                source, target], target

    def start(self, ssh, key, remote_dir, name, local_dir):
        """Start copying ``name``; return an error or ''."""
        with self.lock:
            if self.child is not None and self.child.poll() is None:
                return 'SYNC_RUNNING'
            command, target = self.command(ssh, key, remote_dir, name,
                                           local_dir)
            os.makedirs(target, exist_ok=True)
            try:
                child = self.popen(command, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True,
                                   stdin=subprocess.DEVNULL)
            except OSError as error:
                self.state, self.detail = 'failed', str(error)
                return str(error)
            self.child, self.name, self.target = child, name, target
            self.state, self.detail = 'copying', ''
        threading.Thread(target=self._follow, args=(child,), daemon=True).start()
        return ''

    def _follow(self, child):
        last = ''
        for chunk in iter(lambda: child.stdout.read(256), ''):
            parts = chunk.replace('\r', '\n').split('\n')
            last = next((p.strip() for p in reversed(parts) if p.strip()), last)
            with self.lock:
                self.detail = last
        code = child.wait()
        with self.lock:
            self.state = 'done' if code == 0 else 'failed'
            if code:
                self.detail = f'rsync exited ({code}): {last}'

    def summary(self):
        with self.lock:
            return {'state': self.state, 'name': self.name,
                    'detail': self.detail, 'target': self.target}


def data_summary(status, age_s):
    """
    Return what the page needs from the station's data status, or None.

    ``status`` is the decoded JSON of ``/arm_station/data/status`` (None
    if none came), ``age_s`` how long ago it came.
    """
    if status is None:
        return None
    return dict(status, fresh=age_s is not None and age_s <= DATA_STALE_S,
                age_s=None if age_s is None else round(age_s, 1))
