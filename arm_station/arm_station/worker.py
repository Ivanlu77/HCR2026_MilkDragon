"""
The station's handle on the policy worker (commands/policy_worker.py).

No ROS imports. The worker is a LeRobot process that keeps one policy
loaded (or several: ``preload_models``) and owns both arms while it runs. This class starts it, sends it
commands (one JSON line each on its stdin), and follows its events (the
``@@ {...}`` lines of its stdout) into a state:

    LOADING -> READY <-> RUNNING -> RETURNING -> READY ... -> UNLOADING
            -> UNLOADED            (FAILED: it reported a failure or died)

Its whole output also goes to a log file.
"""

import json
import os
import signal
import subprocess
import threading
import time

LIVE_STATES = ('LOADING', 'READY', 'RUNNING', 'RETURNING', 'UNLOADING')


class PolicyWorker:
    """One policy worker process and what it last reported."""

    def __init__(self, command, cwd, log_path, model, env=None,
                 popen=subprocess.Popen, clock=time.monotonic):
        self.model = model          # its name in the settings' models: the
                                    # one that runs (or ran last)
        self.models = [model]       # all it holds (one unless preloaded)
        self.skipped = {}           # name -> why it was left out
        self.warm_up_s = {}
        self.clock = clock
        self.cond = threading.Condition()
        self.state = 'LOADING'
        self.error = ''
        self.policy_type = ''
        self.load_s = None
        self.at_start_pose = None
        self.running_since = None
        self.duration_s = 0.0
        self.instruction = ''
        self.done_check = {}     # ACT Multi: the latest done check of a run
        self.last_end = ''       # how the last run ended: task_done, duration
        self.stats = {}
        self.events = 0          # count of events, to wait for new ones
        self.killed = False
        self.exit_code = None
        self.lines = []
        self.log = open(log_path, 'a', encoding='utf-8', buffering=1)
        self.log.write('$ ' + ' '.join(command) + '\n')
        self.process = popen(
            command, cwd=cwd, env={**os.environ, **(env or {})},
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1,
            start_new_session=True,
        )
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    # ---- what it says ------------------------------------------------

    def _read(self):
        for line in self.process.stdout:
            self.log.write(line)
            if line.startswith('@@ '):
                try:
                    self._on_event(json.loads(line[3:]))
                except ValueError:
                    pass
            else:
                self.lines.append(line.rstrip('\n'))
                del self.lines[:-50]
        code = self.process.wait()
        with self.cond:
            self.exit_code = code
            if self.state != 'UNLOADED':
                if self.killed:
                    self.state = 'UNLOADED'
                else:
                    self.state = 'FAILED'
                    self.error = self.error or f'worker exited ({code})'
            self.running_since = None
            self.events += 1
            self.cond.notify_all()
        self.log.close()

    def _on_event(self, event):
        name = event.get('event')
        with self.cond:
            if name == 'loaded':
                self.load_s = event.get('load_s')
                self.policy_type = event.get('policy_type', '')
                self.models = list(event.get('models') or [self.model])
                self.skipped = dict(event.get('skipped') or {})
                self.warm_up_s = dict(event.get('warm_up_s') or {})
            elif name == 'ready':
                self.state = 'READY'
                self.at_start_pose = bool(event.get('at_start_pose'))
                self.running_since = None
            elif name == 'running':
                self.state = 'RUNNING'
                self.at_start_pose = False
                self.running_since = self.clock()
                self.model = event.get('model') or self.model
                self.duration_s = float(event.get('duration_s') or 0.0)
                self.instruction = event.get('task', '')
                self.done_check, self.last_end = {}, ''
            elif name == 'done_check':
                self.done_check = dict(event)
            elif name in ('run_done', 'returning'):
                if name == 'run_done':
                    self.last_end = str(event.get('end') or '')
                self.state = 'RETURNING'
                self.running_since = None
            elif name == 'unloading':
                self.state = 'UNLOADING'
            elif name == 'unloaded':
                self.state = 'FAILED' if event.get('failed') else 'UNLOADED'
            elif name == 'failed':
                self.state = 'FAILED'
                self.error = str(event.get('error') or 'failed')
                trace = str(event.get('traceback') or '').strip()
                if trace:
                    self.error += ': ' + trace.splitlines()[-1]
            elif name == 'stats':
                self.stats = event
            self.events += 1
            self.cond.notify_all()

    # ---- telling it what to do ------------------------------------------

    def _send(self, **command):
        try:
            self.process.stdin.write(json.dumps(command) + '\n')
            self.process.stdin.flush()
            return True
        except (OSError, ValueError):
            return False

    def start(self, instruction, duration_s, model=None):
        """Run a policy; the reply is the state changing to RUNNING.

        ``model``: one of :attr:`models` (default: the last one run).
        """
        command = {'cmd': 'start', 'task': instruction,
                   'duration_s': float(duration_s)}
        if model:
            command['model'] = model
        return self._send(**command)

    def done_note(self):
        """
        One line on the done check (ACT Multi), '' without one: while a run
        goes, how far it is; after a run the check ended, that it did.
        """
        with self.cond:
            check, state, end = dict(self.done_check), self.state, self.last_end
        if state in ('RETURNING', 'READY') and end == 'task_done':
            return 'task done: the run ended early'
        if state != 'RUNNING' or not check:
            return ''
        if not check.get('enabled', True):
            return 'no done check: ' + str(check.get('problem', ''))[:120]
        p = check.get('probability')
        text = 'done check ' + ('—' if p is None else f'{float(p):.2f}')
        if not check.get('confirmed'):
            return text + f" ({check.get('hits', 0)}/{check.get('need', 0)} in a row)"
        outside = check.get('outside') or []
        if outside:
            return text + ' · done, waiting for the end pose: ' + ', '.join(outside[:4]) + (
                f' +{len(outside) - 4}' if len(outside) > 4 else '') + ' out'
        return text + f" · done, in the end pose {check.get('held_s', 0):.1f}/{check.get('need_s', 0):.1f} s"

    def has(self, model):
        """Return whether it holds ``model`` (by its name)."""
        return model in self.models

    def stop(self):
        """End the run: the arms go back to the pose of the load."""
        return self._send(cmd='stop')

    def unload(self):
        """Go back, let go of the arms, free the GPU, exit."""
        return self._send(cmd='unload')

    def interrupt(self):
        """SIGINT: the same as unload, for a worker that does not listen."""
        self._signal(signal.SIGINT)

    def kill(self):
        """SIGKILL at once: the servos keep holding where they are."""
        if self.alive():
            self.killed = True
            self._signal(signal.SIGKILL)

    def _signal(self, number):
        try:
            os.killpg(self.process.pid, number)
        except (ProcessLookupError, PermissionError):
            pass

    # ---- waiting and reading -------------------------------------------

    def alive(self):
        """Return whether the process has not ended."""
        return self.process.poll() is None

    def loaded(self):
        """Return whether it holds a policy (and the arms)."""
        return self.state in LIVE_STATES and self.alive()

    def wait_for(self, predicate, timeout_s):
        """Wait until ``predicate(self)`` is true; return whether it became so."""
        with self.cond:
            return self.cond.wait_for(lambda: predicate(self), timeout_s)

    def elapsed_s(self):
        """Seconds into the current run, or None."""
        since = self.running_since
        return None if since is None else self.clock() - since

    def tail(self, count=5):
        """Its last log lines, for an error message."""
        return self.lines[-count:]


DATA_LIVE = ('LOADING', 'OPEN', 'CLOSING')


class DataWorker:
    """
    One data worker process (commands/data_worker.py) and what it reported.

        LOADING -> OPEN -> CLOSING -> CLOSED      (FAILED: it failed or died)

    ``status`` is its last ``status`` event (phase, episodes, ...);
    ``events`` its last few saved / discarded / warning / ack events, for
    the page.
    """

    def __init__(self, command, cwd, log_path, mode, name, task, model='',
                 env=None, popen=subprocess.Popen, clock=time.monotonic):
        self.mode, self.name, self.task, self.model = mode, name, task, model
        self.clock = clock
        self.cond = threading.Condition()
        self.state = 'LOADING'
        self.error = ''
        self.status = {}
        self.info = {}           # the ready event: repo_id, root, episodes
        self.events = []
        self.count = 0
        self.killed = False
        self.started = clock()
        self.lines = []
        self.log_path = str(log_path)
        self.log = open(log_path, 'a', encoding='utf-8', buffering=1)
        self.log.write('$ ' + ' '.join(command) + '\n')
        self.process = popen(
            command, cwd=cwd, env={**os.environ, **(env or {})},
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1,
            start_new_session=True,
        )
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        for line in self.process.stdout:
            self.log.write(line)
            if line.startswith('@@ '):
                try:
                    self._on_event(json.loads(line[3:]))
                except ValueError:
                    pass
            else:
                self.lines.append(line.rstrip('\n'))
                del self.lines[:-50]
        code = self.process.wait()
        with self.cond:
            if self.state not in ('CLOSED', 'FAILED'):
                if self.killed or (code == 0 and self.state == 'CLOSING'):
                    self.state = 'CLOSED'
                else:
                    self.state = 'FAILED'
                    self.error = self.error or f'data worker exited ({code})'
            self.count += 1
            self.cond.notify_all()
        self.log.close()

    def _on_event(self, event):
        name = event.get('event')
        with self.cond:
            if name == 'ready':
                self.state = 'OPEN'
                self.info = {key: event.get(key) for key in
                             ('repo_id', 'root', 'episodes', 'task')}
            elif name == 'status':
                self.status = {k: v for k, v in event.items()
                               if k not in ('event', 'time')}
            elif name == 'failed':
                self.state = 'FAILED'
                self.error = str(event.get('error') or 'failed')
            elif name == 'closed':
                self.state = 'FAILED' if event.get('failed') else 'CLOSED'
            if name in ('saved', 'discarded', 'warning', 'ack', 'saving',
                        'returning', 'run_done', 'failed'):
                self.events.append(event)
                del self.events[:-20]
            self.count += 1
            self.cond.notify_all()

    def send(self, **command):
        """Send one command; return whether it could be written."""
        try:
            self.process.stdin.write(json.dumps(command) + '\n')
            self.process.stdin.flush()
            return True
        except (OSError, ValueError):
            return False

    def close(self):
        """Finish the dataset, arms back, torque off, exit."""
        with self.cond:
            if self.state in ('LOADING', 'OPEN'):
                self.state = 'CLOSING'
        return self.send(cmd='close')

    def kill(self):
        """SIGKILL at once: the servos keep holding where they are."""
        if self.alive():
            self.killed = True
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass

    def interrupt(self):
        """SIGINT, for a worker that does not close."""
        try:
            os.killpg(self.process.pid, signal.SIGINT)
        except (ProcessLookupError, PermissionError):
            pass

    def alive(self):
        return self.process.poll() is None

    def live(self):
        """Return whether it holds the arms (loading, open or closing)."""
        return self.state in DATA_LIVE and self.alive()

    def wait_for(self, predicate, timeout_s):
        with self.cond:
            return self.cond.wait_for(lambda: predicate(self), timeout_s)

    def tail(self, count=5):
        return self.lines[-count:]

    def summary(self):
        """What the page shows, JSON-ready."""
        with self.cond:
            return {
                'state': self.state, 'mode': self.mode, 'name': self.name,
                'task': self.task, 'model': self.model, 'error': self.error,
                'info': dict(self.info), 'status': dict(self.status),
                'events': list(self.events), 'log': self.log_path,
                'open_s': round(self.clock() - self.started, 1),
                'tail': self.tail(3) if self.state == 'FAILED' else [],
            }
