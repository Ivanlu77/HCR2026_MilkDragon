"""
When an arm operation may start and stop, and the process that runs it.

No ROS imports.

The policy runs as a LeRobot rollout in its own process
(``commands/mixed_rollout.py``). It is stopped in one of two ways:

* **stop** (SIGINT, once): LeRobot ends the policy, brings the arms back
  to where they started (the stow pose) over a few seconds and lets go of
  them. For a cancel, a soft stop, a lost link or a timeout.
* **kill** (SIGKILL): the process ends at once without a word to the
  servos, which keep their torque and their last target: the arms hold
  where they are. For the hard stop only.
"""

from dataclasses import dataclass
import os
import signal
import subprocess
import threading
import time


@dataclass
class Inputs:
    """What the station knows when it decides. Ages in seconds, or None."""

    busy: bool = False
    estop_latched: bool = False
    stop_active: bool = False
    main_age_s: float = None        # since the last /robot/state
    base_stopped: bool = False      # in that /robot/state (and valid)
    head_age_s: float = None        # since the last head picture
    devices: dict = None            # config.devices()
    ready: dict = None              # config.ready_operations()
    stow_set: bool = False


def load_problem(inputs, operation=None, head_timeout_s=1.0):
    """
    Return why a policy cannot be loaded now, or '' if it can.

    Loading connects both arms and takes where they are as the pose every
    run comes back to, so it needs the arms, their cameras and the stow
    pose (the arms are read before, and must be in it). LeRobot also
    reads a head picture as it connects: no head pictures, no load.
    ``operation`` None leaves out its own checkpoint, for the status.
    """
    if inputs.estop_latched:
        return 'ESTOP_LATCHED'
    if inputs.busy:
        return 'ARM_BUSY'
    if operation is not None and operation not in (inputs.ready or {}):
        return 'NO_POLICY'
    devices = inputs.devices or {}
    if not (devices.get('left_arm') and devices.get('right_arm')):
        return 'ARM_NOT_CONNECTED'
    if not (devices.get('left_wrist') and devices.get('right_wrist')):
        return 'WRIST_CAMERA_MISSING'
    if not inputs.stow_set:
        return 'NO_STOW_POSE'
    if inputs.head_age_s is None or inputs.head_age_s > head_timeout_s:
        return 'NO_HEAD_IMAGES'
    return ''


def run_problem(inputs, config):
    """Return why a loaded policy cannot start a run now, or ''."""
    if inputs.estop_latched:
        return 'ESTOP_LATCHED'
    if inputs.busy:
        return 'ARM_BUSY'
    if inputs.stop_active:
        return 'SAFETY_STOP'
    if inputs.main_age_s is None or inputs.main_age_s > config.main_timeout_s:
        return 'MAIN_JETSON_SILENT'
    if not inputs.base_stopped:
        return 'BASE_NOT_STOPPED'
    if inputs.head_age_s is None or inputs.head_age_s > config.head_timeout_s:
        return 'NO_HEAD_IMAGES'
    return ''


def start_problem(inputs, operation, config):
    """Return why ``operation`` cannot start now (load and run), or ''."""
    return (load_problem(inputs, operation, config.head_timeout_s)
            or run_problem(inputs, config))


def check_problem(reading, is_stowed):
    """Return why the arms' reading before a start refuses it, or ''."""
    if reading is None or not all(
            (reading.get(side) or {}).get('responding')
            for side in ('left', 'right')):
        return 'ARM_NOT_RESPONDING'
    if not is_stowed:
        # The arms come back to where they start: they must start stowed.
        return 'NOT_STOWED_AT_START'
    return ''


def stop_reason(inputs, config, cancel_requested, past_deadline):
    """
    Return why a running policy must end now, or ''.

    ``ESTOP_HOLD`` means kill (hold where they are); anything else means
    stop (the arms go back).
    """
    if inputs.estop_latched:
        return 'ESTOP_HOLD'
    if cancel_requested:
        return 'CANCELED'
    if inputs.stop_active:
        return 'SAFETY_STOP'
    if inputs.main_age_s is None or inputs.main_age_s > config.main_timeout_s:
        return 'MAIN_JETSON_LOST'
    if inputs.head_age_s is None or inputs.head_age_s > config.head_timeout_s:
        return 'HEAD_IMAGES_LOST'
    if past_deadline:
        return 'TIMEOUT'
    return ''


class PolicyProcess:
    """One LeRobot process, its output kept in a log file."""

    def __init__(self, command, cwd, log_path, env=None,
                 popen=subprocess.Popen):
        self.log_path = log_path
        self.log = open(log_path, 'a', encoding='utf-8', buffering=1)
        self.log.write('$ ' + ' '.join(command) + '\n')
        self.lines = []
        self.stopped = False
        self.killed = False
        self.started = time.monotonic()
        # Its own process group, so a signal reaches it and nothing else.
        self.process = popen(
            command, cwd=cwd, env={**os.environ, **(env or {})},
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, start_new_session=True,
        )
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        for line in self.process.stdout:
            self.log.write(line)
            self.lines.append(line.rstrip('\n'))
            del self.lines[:-50]

    def running(self):
        """Return whether the process has not ended."""
        return self.process.poll() is None

    def stop(self):
        """Ask it to end and bring the arms back (SIGINT, only once)."""
        if not self.stopped and self.running():
            self.stopped = True
            self._signal(signal.SIGINT)

    def kill(self):
        """End it at once; the servos hold where they are."""
        if self.running():
            self.killed = True
            self._signal(signal.SIGKILL)

    def _signal(self, number):
        try:
            os.killpg(self.process.pid, number)
        except ProcessLookupError:
            pass

    def wait(self, timeout=None):
        """Wait for the end; return the exit code (None on timeout)."""
        try:
            code = self.process.wait(timeout)
        except subprocess.TimeoutExpired:
            return None
        self.reader.join(timeout=2.0)
        self.log.close()
        return code

    def tail(self, count=5):
        """Return its last lines, for an error message."""
        return self.lines[-count:]


def run_json(command, cwd, timeout_s=60.0, run=subprocess.run):
    """
    Run a short command whose last output line is JSON; return it or None.

    Used for ``commands/arm_tool.py``. Never raises.
    """
    import json
    try:
        done = run(command, cwd=cwd, capture_output=True, text=True,
                   timeout=timeout_s)
    except (OSError, subprocess.SubprocessError):
        return None
    for line in reversed(done.stdout.strip().splitlines()):
        try:
            return json.loads(line)
        except ValueError:
            continue
    return None
