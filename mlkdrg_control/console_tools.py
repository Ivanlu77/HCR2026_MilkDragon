"""
Command-line tools the console can run and show the output of. No ROS.

The calibration tools are programs that print what to do and what they
measured. :class:`ToolRunner` starts one as a child process, keeps its
latest lines for the page and stops it with Ctrl+C (SIGINT), which is how
these tools expect to be stopped: they stop the base on the way out.
One tool runs at a time.
"""

import collections
import re
import signal
import subprocess
import threading

# id -> what the page shows and how the tool is started.
# ``needs`` is shown before the tool is started; nothing checks it.
# ``params``: name -> (default, lowest, highest) of the ROS parameters the
# page may set.
TOOLS = {
    'direction': {
        'name': 'Microphone directions',
        'executable': 'direction_calibrate',
        'what': 'Lines the microphone directions up with the base turns. '
                'Stand 1 m in front of the robot and clap when told to.',
        'needs': 'Task Manager running, voice off, motors enabled, floor '
                 'around the robot clear: the base turns by itself.',
        'params': {},
    },
    'mouse_distance': {
        'name': 'Floor mouse: straight line',
        'executable': 'mouse_distance_test',
        'what': 'Drives straight until the mouse has counted a fixed '
                'distance. Measure the real distance with a tape.',
        'needs': 'Base running with use_mouse:=false (no mouse_odom node), '
                 'motors enabled, about 1 m of free floor ahead.',
        'params': {'counts': (10000, 1000, 40000), 'direction': (1, -1, 1)},
    },
    'mouse_rotation': {
        'name': 'Floor mice: turning',
        'executable': 'mouse_rotation_calibrate',
        'what': 'Turns the base in steps and fits the second mouse against '
                'the phone compass.',
        'needs': 'Base running with use_mouse:=false, phone compass on and '
                 'connected, motors enabled, floor around the robot clear.',
        'params': {},
    },
    # Not an installed program: voice/turn_demo.py --robot, run with the
    # console's Python (ROS sourced).
    'wake_turn': {
        'name': 'Wake word: turn to the voice',
        'executable': '@wake_turn',
        'what': 'Over and over: say "MilkDragon" or "Hey Nailong" and the '
                'base turns to where the voice came from. Each line shows '
                'the word, the direction and how sure the microphones were. '
                'Starts no task.',
        'needs': 'Robot stack running with voice on (start.sh), motors '
                 'enabled, floor around the robot clear. Do not press Start '
                 'while it runs.',
        'params': {},
    },
    # Not a ROS program: the DataCollection branch's commands/record.sh,
    # offered only where the console's ``record_script`` parameter names it.
    'record': {
        'name': 'Record demonstrations',
        'executable': '@record',
        'what': 'Runs the LeRobot recording script: leader and follower '
                'arm, head and wrist camera, into data/<dataset>.',
        'needs': 'Nothing else may hold the arm or the cameras: stop the '
                 'robot launch (arm bridge, OAK-D driver) first. The '
                 'follower arm moves with the leader.',
        'params': {},
        # name -> pattern the text must match in full
        'texts': {
            'dataset': (r'[A-Za-z0-9][A-Za-z0-9_-]{0,39}'
                        r'/[A-Za-z0-9][A-Za-z0-9_.-]{0,59}'),
            'task': r'[^\x00-\x1f]{1,200}',
        },
    },
}
KEPT_LINES = 200


def arguments(tool, values):
    """
    Return the ``--ros-args`` of a tool for the parameters the page set.

    :raises ValueError: for a parameter the tool does not have, or a value
        that is not a whole number within its limits.
    """
    allowed = TOOLS[tool]['params']
    words = []
    for name, value in (values or {}).items():
        if name not in allowed:
            raise ValueError(f'{tool} has no parameter {name}')
        _default, low, high = allowed[name]
        try:
            number = int(value)
        except (TypeError, ValueError):
            raise ValueError(f'{name} must be a whole number') from None
        if not low <= number <= high:
            raise ValueError(f'{name} must be between {low} and {high}')
        words += ['-p', f'{name}:={number}']
    return ['--ros-args'] + words if words else []


def positional(tool, texts):
    """
    Return a tool's text arguments, in the order the tool takes them.

    :raises ValueError: if one is missing or not of the expected form.
    """
    words = []
    for name, pattern in TOOLS[tool].get('texts', {}).items():
        text = str((texts or {}).get(name, '')).strip()
        if not re.fullmatch(pattern, text) or '..' in text:
            raise ValueError(f'{name} is missing or not valid')
        words.append(text)
    return words


class ToolRunner:
    """Run one tool at a time and keep what it prints."""

    def __init__(self, command_for):
        # command_for(executable) -> the program to start, as a list.
        self.command_for = command_for
        self.lock = threading.Lock()
        self.child = None
        self.tool = ''
        self.lines = collections.deque(maxlen=KEPT_LINES)
        self.count = 0          # lines ever printed, for the page

    def running(self):
        """Return whether a tool is running now."""
        with self.lock:
            return self.child is not None and self.child.poll() is None

    def start(self, tool, values=None, texts=None):
        """
        Start a tool. Returns '' or why it was not started.

        :raises ValueError: as :func:`arguments` and :func:`positional`.
        """
        if tool not in TOOLS:
            return 'UNKNOWN_TOOL'
        extra = positional(tool, texts) + arguments(tool, values)
        if self.running():
            return 'TOOL_RUNNING'
        command = self.command_for(TOOLS[tool]['executable']) + extra
        try:
            child = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, text=True, bufsize=1,
                errors='replace',
            )
        except OSError as error:
            return f'could not start: {error}'
        with self.lock:
            self.child, self.tool = child, tool
            self.lines.clear()
            self._add('$ ' + ' '.join(command))
        threading.Thread(
            target=self._read, args=(child,), daemon=True).start()
        return ''

    def _add(self, text):
        self.count += 1
        self.lines.append(text)

    def _read(self, child):
        for line in child.stdout:
            with self.lock:
                self._add(line.rstrip('\n').replace('\a', ''))
        code = child.wait()
        with self.lock:
            self._add(f'[finished, exit code {code}]')

    def stop(self, wait_s=5.0):
        """Stop the running tool the way Ctrl+C would."""
        with self.lock:
            child = self.child
        if child is None or child.poll() is not None:
            return
        child.send_signal(signal.SIGINT)
        try:
            child.wait(wait_s)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()

    def state(self):
        """Return what the page shows about the tools."""
        with self.lock:
            running = self.child is not None and self.child.poll() is None
            return {
                'running': self.tool if running else '',
                'last': self.tool,
                'count': self.count,
                'lines': list(self.lines),
            }
