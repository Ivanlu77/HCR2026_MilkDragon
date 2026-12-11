"""
Voice node: wake word, sound direction and spoken commands as tasks.

This is the multimodal module's side of the interface spec. It runs the
voice loop from ``voice/voice_command.py`` unchanged and connects its two
hooks to the Task Manager:

* A wake word is reported on ``/interaction/wake`` with the direction of
  the voice. The Task Manager decides whether the base turns; if it
  does, the loop waits for ``/task/status`` to reach ``LISTENING`` before
  it beeps and records, exactly as it waited for the turn on Windows.
* A transcribed command becomes one of the four spec tasks on
  ``/task/submit`` (see ``task_parser``), and "stop" becomes ``CANCEL`` on
  ``/task/control``.
* While the robot waits for the user to load or empty its tray
  (``WAIT_LOAD`` / ``WAIT_TAKE``), "done" and the like become ``CONFIRM``.
* No command, or one that was not understood, becomes ``LISTEN_END``.
* KWS routes "stop" to the latched software emergency stop on
  ``/estop`` in any voice mode. "Finish" and "Thank you" confirm
  receipt in ``WAIT_TAKE`` so the task proceeds to its return step.
* An accepted wake word that needs no turn is answered with a small
  left-right wiggle of the base (``wake_wiggle``), so the user can see
  the robot heard them even without a speaker.
* What the robot understood is said out loud (``speak``), if the speech
  model is installed: the confirmation, the question back, or a refusal.
* A wake word the Task Manager refuses with ``NOT_STARTED`` (nobody has
  pressed Start) is ignored: no answer, no beep, nothing recorded.
* Besides the openWakeWord models, every short stretch of speech heard
  while waiting can be checked by the clip classifier
  (``voice/wake_clip.py``, parameter ``wake_clip``, off by default),
  which also knows the Chinese 奶龙.
* For testing the wake word and the sound direction on their own, the
  node publishes the live wake score and direction on ``/voice/live``
  (10 Hz) and every wake word on ``/voice/wake_heard``, both JSON in a
  ``std_msgs/String``. With ``wake_test`` true a wake word is only
  reported there: the Task Manager is not told, nothing turns, nothing
  is recorded. ``threshold``, ``threshold_milk_dragon``,
  ``threshold_nailong`` and ``min_doa_confidence`` can be changed while
  running.
* The wake word says what the robot waits for (``gaze_wake_words``):

  - "Milk Dragon": a spoken command, joined with the region the user
    looked at (``/gaze/decide``, ``gaze_fusion.fuse``): a fetch that
    does not say where becomes ``FETCH_TABLE`` or ``FETCH_BOX`` by the
    look; words always win.
  - "Hey Nailong" (with ``use_gaze``, ``gaze_node`` running): a look.
    The gaze camera opens (``/gaze/open``); nothing is transcribed.
    Looking at a region for 2 s submits its task (``gaze_tasks``;
    gaze_node's ``/gaze/dwell``): ``left`` (light switch)
    ``TURN_OFF_LIGHT``, ``right`` (rubbish bin) ``THROW_TRASH``,
    ``table`` ``FETCH_TABLE`` and ``box`` ``FETCH_BOX``. No look within
    ``gaze_hold_s`` of the camera opening (``gaze_max_s`` of the beep)
    ends the listening.

  Before a task is submitted the gaze camera is closed (``/gaze/release``).
  With ``look_only`` false, a gaze wake word also listens for words.

Spoken commands use keyword rules by default. An explicit preset from
the Tasks page selects a fixed task after speech.

The wake word, audio and speech-to-text stay inside this module, as
the spec requires. Every step is written to a JSON-lines log, including
where the user was heard after the turn (near 0 deg when the microphone
and the base are lined up).

Needs the workspace venv (speech models) and, for sound direction, the
reSpeaker USB rule in ``config/99-mlkdrg-respeaker.rules``.
"""

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
from urllib.parse import urlparse

from action_msgs.msg import GoalStatus, GoalStatusArray
from geometry_msgs.msg import Twist
from mlkdrg_control import direction_calibration, gaze_fusion, task_parser
from mlkdrg_control import wake_thresholds
from mlkdrg_control.wake_thresholds import wake_key, WAKE_KEYS
from mlkdrg_control.xvf_service import default_repo_dir, MicService
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
from xlerobot_interfaces.msg import TaskStatus
from xlerobot_interfaces.srv import GazeDecision, SubmitTask, TaskControl, Wake

WAIT_STATES = ('WAIT_LOAD', 'WAIT_TAKE')
# Suppress new wake interactions while navigation owns the base.
NAVIGATING_STATES = ('NAVIGATING', 'ALIGNING', 'RETURNING')
# Actions that drive the base whoever sent them (a task, the console's
# map page, a script): while one has a goal running, the new wakes are ignored too.
DRIVING_ACTIONS = ('/navigation/move_to', '/navigate_to_pose',
                   '/object_approach/align')


# Seconds over which /voice/live keeps the highest wake score, so a
# short peak between two messages is not lost.
LIVE_PERIOD = 0.1
# Wake words /voice/wake_heard is kept for, for a console that starts late.
WAKE_HISTORY = 20

# Priority of the voice process (0 normal, 19 lowest): below navigation.
VOICE_NICE = 10


def table_line(task_type, by_gaze=False, source='rules'):
    """
    Return where a fetch picks from and why, for the console.

    ``<region> | <how>``: region is ``table`` (FETCH_TABLE) or ``box``
    (FETCH_BOX); how is ``gaze`` (the look chose the task), ``default``
    (chosen in the console) or ``words``.
    """
    if by_gaze:
        how = 'gaze'
    elif source == 'manual':
        how = 'default'
    else:
        how = 'words'
    return f'{gaze_fusion.region_of(task_type)} | {how}'


class VoiceNode(Node):
    """Connect the voice loop to the Task Manager."""

    def __init__(self):
        super().__init__('voice_node')
        repo = default_repo_dir()
        declare = self.declare_parameter
        declare('voice_dir', str(repo / 'voice'))
        declare('sound_dir', str(repo / 'sound_localization'))
        # inprocess: start the microphone server here (sound direction).
        # external: use the server already running at xvf_url.
        # none: plain microphone, no direction and so no turn.
        declare('mic_service', 'inprocess')
        declare('xvf_url', 'http://127.0.0.1:8765')
        declare('mic', '')
        declare('speaker', '')
        declare('threshold', 0.20)
        # Per wake word (WAKE_KEYS); 0 or less uses threshold. They start
        # as saved by the console's Apply button (wake_thresholds.py).
        for key, value in wake_thresholds.load().items():
            declare(f'threshold_{key}', value)
        # Also check each short stretch of speech for 奶龙 / Milk Dragon
        # with the clip classifier (voice/wake_clip.py). Off by default:
        # it still takes much ordinary speech for a wake word. Its
        # threshold: 0 or less uses the one saved with its weights.
        declare('wake_clip', False)
        declare('wake_clip_threshold', 0.0)
        declare('llm', 'gemini')
        declare('use_llm', True)
        # Legacy parameters accepted for existing console clients.
        declare('understand', 'llm')
        declare('manual_task', '')
        declare('manual_object', '')
        # 0: use the sign saved by direction_calibrate.
        declare('doa_sign', 0)
        declare('min_doa_confidence', 0.5)
        # Nonzero: every wake word turns the robot by this many degrees,
        # whatever direction the microphone heard (0: turn to the voice).
        # Only from a robot that is not already listening, so a second
        # wake word does not turn it again.
        declare('fixed_turn_deg', 0.0)
        # A direction reading counts only while the microphone measures
        # at least this much sound energy.
        declare('min_doa_energy', direction_calibration.MIN_SPEECH_ENERGY)
        declare('turn_wait_s', 25.0)
        declare('save_recordings', True)
        # Say what was understood (needs the speech model).
        declare('speak', True)
        # Answer a wake word with a small left-right turn of the base.
        declare('wake_wiggle', True)
        # While the base drives, wake words are ignored anyway. False: also
        # stop listening for "stop" (the keyword spotter) and turn the
        # microphone off (capture, denoiser, direction reads), to save the
        # CPU; the robot then cannot be stopped by voice while it drives.
        declare('stop_word_while_driving', False)
        # Test the wake word and direction alone: report, start nothing.
        declare('wake_test', False)
        declare('wiggle_speed', 0.6)      # rad/s
        declare('wiggle_seconds', 0.35)   # each way from the middle
        declare('cmd_vel_topic', '/cmd_vel')
        declare('log_dir', str(Path.home() / '.ros' / 'mlkdrg_voice_logs'))
        # Where the user looked while speaking (gaze_node).
        declare('use_gaze', False)
        # Gaze is judged from this long before the words to this long
        # after them (people look before and while they speak), and with
        # no clear answer, waits this long for one.
        declare('gaze_before_s', 0.5)
        declare('gaze_after_s', 1.0)
        declare('gaze_wait_s', 1.5)
        # A look alone as a command ('<region id>:<task type>', /gaze/dwell).
        declare('gaze_tasks', ['left:TURN_OFF_LIGHT', 'right:THROW_TRASH',
                               'table:FETCH_TABLE', 'box:FETCH_BOX'])
        # Wait for a look this long once the gaze camera is watching (it
        # needs 3-9 s to open), and at most gaze_max_s after the beep (the
        # Task Manager listens 30 s).
        declare('gaze_hold_s', 15.0)
        declare('gaze_max_s', 28.0)
        # Wake words (openWakeWord model names) that ask for a look
        # instead of words. Any other wake word asks for a spoken command.
        declare('gaze_wake_words', ['hey_nailong'])
        # true: after a gaze wake word only the look counts (no
        # speech-to-text). false: words are listened to as well and
        # joined with the look (gaze_fusion).
        declare('look_only', True)

        log_dir = Path(str(self.get_parameter('log_dir').value))
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = log_dir / f'{datetime.now():%Y%m%d_%H%M%S}.jsonl'
        # One readable line per spoken command, kept across runs.
        self.commands_path = log_dir / 'commands.log'
        self.turn_wait = float(self.get_parameter('turn_wait_s').value)
        self.interaction = 0
        self.ask = None             # the LLM (task_parser.make_asker), or None
        self.state = ''
        self.turning = False
        self.turn_over = threading.Event()
        self.say_out_loud = None
        self.estop_pub = self.create_publisher(Bool, '/estop', 5)
        self.velocity_pub = self.create_publisher(
            Twist, str(self.get_parameter('cmd_vel_topic').value), 5
        )
        self.wiggling = threading.Lock()
        # One decision per listening: the words or the look, not both.
        self.decision_lock = threading.Lock()
        self.listening_since = None   # monotonic; None when not listening
        self.decided_by_gaze = False  # the voice loop must stop listening
        self.gaze_session = ''        # gaze_node's session (/gaze/state)
        self.watching_since = None    # monotonic; gaze camera running
        # What this interaction waits for: 'command' (words) or 'look'.
        self.expect = 'command'
        # The voice loop's parsed arguments: threshold and confidence are
        # read from them on every block, so changing them takes effect.
        self.args = None
        self.calibration = None
        self.live = {'score': 0.0, 'word': '', 'scores': {},
                     'direction': None, 'scored_at': None}
        self.wake_models = set()      # openWakeWord model names seen
        self.live_lock = threading.Lock()
        self.live_pub = self.create_publisher(String, '/voice/live', 10)
        self.wake_pub = self.create_publisher(
            String, '/voice/wake_heard',
            QoSProfile(depth=WAKE_HISTORY,
                       reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_timer(LIVE_PERIOD, self._publish_live)
        self.driving = {}    # action name -> whether a goal is running
        # The microphone is off while the base drives (_quiet_check): the
        # in-process mic service and the voice loop's audio reader.
        self.mic_quiet = False
        self.mic_service = None
        self.audio_source = None
        self.create_timer(0.25, self._quiet_check)

        self.wake_client = self.create_client(Wake, '/interaction/wake')
        self.submit_client = self.create_client(SubmitTask, '/task/submit')
        self.control_client = self.create_client(
            TaskControl, '/task/control'
        )
        self.gaze_client = self.create_client(GazeDecision, '/gaze/decide')
        self.release_client = self.create_client(Trigger, '/gaze/release')
        self.open_client = self.create_client(Trigger, '/gaze/open')
        self.create_subscription(
            TaskStatus, '/task/status', self._on_status,
            QoSProfile(
                depth=10,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            ),
        )
        self.create_subscription(String, '/gaze/dwell', self._on_dwell, 10)
        self.create_subscription(String, '/gaze/state', self._on_gaze_state,
                                 10)
        status_qos = QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)
        for action in DRIVING_ACTIONS:
            self.create_subscription(
                GoalStatusArray, f'{action}/_action/status',
                lambda message, action=action: self._on_goals(
                    action, message),
                status_qos,
            )

    def _on_goals(self, action, message):
        running = (GoalStatus.STATUS_ACCEPTED, GoalStatus.STATUS_EXECUTING,
                   GoalStatus.STATUS_CANCELING)
        self.driving[action] = any(
            goal.status in running for goal in message.status_list)

    def navigating(self):
        """Return whether the base is driving somewhere and wakes should be ignored."""
        return (self.state in NAVIGATING_STATES
                or any(self.driving.values()))

    # ---- Task Manager link -------------------------------------------

    def _on_status(self, message):
        self.state = message.state
        if message.state != 'TURNING_TO_USER':
            self.turn_over.set()

    def _call(self, client, request, timeout=3.0):
        """Call a service from the voice thread and wait for the answer."""
        if not client.wait_for_service(timeout_sec=timeout):
            raise RuntimeError(f'{client.srv_name} is not available')
        answered = threading.Event()
        future = client.call_async(request)
        future.add_done_callback(lambda _future: answered.set())
        if not answered.wait(timeout):
            raise RuntimeError(f'{client.srv_name} did not answer')
        return future.result()

    def control(self, operation):
        """Send one ``/task/control`` operation for the current task."""
        return self._call(
            self.control_client, TaskControl.Request(operation=operation)
        )

    def log(self, event, **data):
        """Append one event to the run's JSON-lines log."""
        record = {
            'time': datetime.now().isoformat(timespec='milliseconds'),
            'interaction': self.interaction, 'event': event, **data,
        }
        with self.log_path.open('a', encoding='utf-8') as log_file:
            log_file.write(json.dumps(record, default=str) + '\n')

    def log_command(self, text, meaning, source, trace):
        """Append what was heard and what it became to commands.log."""
        parts = [f'{datetime.now():%Y-%m-%d %H:%M:%S}', f'state {self.state}',
                 f'heard: "{text}"', f'understood: {meaning}']
        by = f'by {source}'
        if 'llm_seconds' in trace:
            by += f' (LLM call {trace["llm_seconds"]} s)'
        parts.append(by)
        if 'llm_error' in trace:
            parts.append(f'LLM failed: {trace["llm_error"]}')
        with self.commands_path.open('a', encoding='utf-8') as log_file:
            log_file.write(' | '.join(parts) + '\n')

    def report(self, text, warn=False):
        """
        Say what was heard and what it became, where people look for it.

        Goes to the terminal and to /rosout, which the debug console
        shows in its log.
        """
        (self.get_logger().warning if warn else self.get_logger().info)(text)

    # ---- hooks called by the voice loop ------------------------------

    def turn(self, yaw_rad):
        """
        Wait while the base turns towards the speaker.

        Called by the voice loop in its own thread while the answer
        plays, after ``on_event('wake')`` has reported the wake word. The
        Task Manager decided there whether to turn; this only waits for
        the turn to end, so the beep comes once the robot faces the user.
        """
        if not self.turning:
            return 0.0
        started = time.monotonic()
        if not self.turn_over.wait(self.turn_wait):
            self.log('turn_wait_timeout')
            raise RuntimeError('the turn did not finish in time')
        seconds = round(time.monotonic() - started, 2)
        self.log('turn_done', requested_deg=math.degrees(yaw_rad),
                 seconds=seconds)
        self.report(
            f'Turn of {math.degrees(yaw_rad):+.0f} deg towards the voice '
            f'finished in {seconds:.1f} s'
        )
        return yaw_rad

    def say(self, text):
        """Say something, if the robot can talk. Returns when it is said."""
        if (self.say_out_loud is not None and text
                and bool(self.get_parameter('speak').value)):
            self.say_out_loud(text)

    def _wiggle(self):
        """Turn a little left, right and back to the middle."""
        if not self.wiggling.acquire(blocking=False):
            return
        try:
            speed = float(self.get_parameter('wiggle_speed').value)
            each = float(self.get_parameter('wiggle_seconds').value)
            for direction, seconds in ((1, each), (-1, 2 * each), (1, each)):
                end = time.monotonic() + seconds
                while time.monotonic() < end:
                    if self.state not in ('LISTENING', 'WAIT_WAKE', 'IDLE'):
                        return  # a task or a stop took over the base
                    twist = Twist()
                    twist.angular.z = direction * speed
                    self.velocity_pub.publish(twist)
                    time.sleep(0.05)
        finally:
            for _ in range(3):
                self.velocity_pub.publish(Twist())
                time.sleep(0.05)
            self.wiggling.release()

    def _quiet_check(self):
        """Turn the microphone off while the base drives, back on after."""
        quiet = self.navigating() and not bool(self.get_parameter(
            'stop_word_while_driving').value)
        if quiet == self.mic_quiet:
            return
        self.mic_quiet = quiet
        self._pause_mic()
        self.report('Microphone off while the robot drives' if quiet
                    else 'Microphone on')

    def _pause_mic(self):
        for part in (self.mic_service, self.audio_source):
            if part is not None and hasattr(part, 'set_paused'):
                part.set_paused(self.mic_quiet)

    def on_event(self, name, **data):
        """Take one event from the voice loop."""
        if name == 'audio':
            self.audio_source = data['source']
            self._pause_mic()
            return None
        if name == 'paused':
            return self.navigating()
        if name == 'deaf':
            return (self.navigating() and not bool(self.get_parameter(
                'stop_word_while_driving').value))
        if name == 'ready':
            self.say_out_loud = data['say']
            return None
        if name == 'stop':
            self.estop_pub.publish(Bool(data=True))
            self.log('stop', text=data['text'], source='always_listening',
                     state=self.state)
            self.report(f'STOP heard while {self.state}: '
                        f'"{data["text"]}"', warn=True)
            return None
        if name == 'handover':
            text = data['text']
            # Okay can confirm loading; Finish and Thank you confirm receipt.
            if self.state != 'WAIT_TAKE' and not (
                    self.state == 'WAIT_LOAD' and text == 'okay'):
                return False
            self._on_command(text, None)
            return True
        if name == 'listen_check':
            return self._listen_check()
        if name == 'score':
            with self.live_lock:
                live = self.live
                if data['score'] >= live['score'] or live['word'] == '':
                    live['score'], live['word'] = data['score'], data['word']
                scores = data.get('scores') or {data['word']: data['score']}
                for model, value in scores.items():
                    key = wake_key(model) or model
                    live['scores'][key] = max(live['scores'].get(key, 0.0),
                                              value)
                self.wake_models.update(scores)
                live['direction'] = data['direction']
                live['scored_at'] = time.monotonic()
            return None
        if name == 'wake':
            self.interaction += 1
            with self.decision_lock:
                self.listening_since = None
                self.watching_since = None
                self.decided_by_gaze = False
            return self._on_wake(data['event'], data['turn_to'],
                                 data.get('score'), data.get('samples', 0),
                                 data.get('by'))
        elif name == 'listening':
            with self.decision_lock:
                self.listening_since = time.monotonic()
                self.watching_since = None   # set by the next /gaze/state
                self.decided_by_gaze = False
            self.log(name)
        elif name == 'no_command':
            with self.decision_lock:
                self.listening_since = None
            self.log(name)
            self.report('Heard nothing: waiting for the wake word again')
            self._end_listening()
        elif name == 'command':
            with self.decision_lock:
                taken = self.decided_by_gaze
                self.listening_since = None
            if taken:
                self.report(f'Ignored "{data["text"]}": the look already '
                            'decided the task')
                return None
            if self.expect == 'look' and bool(
                    self.get_parameter('look_only').value):
                self.report(f'Ignored "{data["text"]}": the wake word '
                            'asked for a look, not words')
                return None
            return self._on_command(data['text'], data['user_direction'],
                                    data.get('spoken_at'))
        return None

    # ---- a look as a command (gaze_node's /gaze/dwell) ---------------

    def _gaze_tasks(self):
        tasks = {}
        for entry in self.get_parameter('gaze_tasks').value:
            table, _, task_type = str(entry).partition(':')
            table, task_type = table.strip(), task_type.strip()
            if table and task_type in task_parser.TASK_TYPES:
                tasks[table] = task_type
        return tasks

    def _on_gaze_state(self, message):
        try:
            self.gaze_session = json.loads(message.data).get('session') or ''
        except ValueError:
            return
        with self.decision_lock:
            if (self.gaze_session == 'running'
                    and self.listening_since is not None
                    and self.watching_since is None):
                self.watching_since = time.monotonic()

    def _listen_check(self):
        """
        Tell the voice loop to stop listening, wait for a look, or go on.

        'stop': a look decided, or none came in time. 'look': waiting for
        a look, no speech-to-text. 'hold': words and a look both count;
        keep listening past the no-speech timeout. None: listen for words.
        """
        with self.decision_lock:
            if self.decided_by_gaze:
                self.decided_by_gaze = False
                return 'stop'
            since = self.listening_since
            if since is None or self.expect != 'look':
                return None
            watching = self.watching_since
            late = gaze_fusion.look_expired(
                time.monotonic(), since, watching,
                float(self.get_parameter('gaze_hold_s').value),
                float(self.get_parameter('gaze_max_s').value))
            if late:
                self.listening_since = None
        if late:
            self.report(
                'No look at a region in time: waiting for the wake word again'
                if watching is not None else
                'The gaze camera did not open in time: waiting for the wake '
                'word again')
            self.log('no_look')
            threading.Thread(target=self._end_look, daemon=True).start()
            return 'stop'
        return 'look' if bool(self.get_parameter('look_only').value) \
            else 'hold'

    def _end_look(self):
        self._release_camera()
        self._end_listening()

    def _open_camera(self):
        """Ask gaze_node to open its camera for this look."""
        try:
            answer = self._call(self.open_client, Trigger.Request())
        except RuntimeError as problem:
            self.report(f'Gaze camera: {problem}', warn=True)
            return
        self.log('camera_open', success=answer.success,
                 message=answer.message)
        if not answer.success:
            self.report(f'Gaze camera: {answer.message}', warn=True)

    def _on_dwell(self, message):
        if not bool(self.get_parameter('use_gaze').value):
            return
        try:
            dwell = json.loads(message.data)
        except ValueError:
            return
        task_type = self._gaze_tasks().get(dwell.get('table'))
        if task_type is None:
            return
        with self.decision_lock:
            if (self.listening_since is None or self.state != 'LISTENING'
                    or self.expect != 'look'):
                return      # not waiting for a look, or already decided
            self.listening_since = None
            self.decided_by_gaze = True
        # Not in this callback: the service calls need the spin thread.
        threading.Thread(target=self._gaze_command,
                         args=(dwell, task_type), daemon=True).start()

    def _gaze_command(self, dwell, task_type):
        """Submit the task a look chose, like a spoken one."""
        table, held = dwell.get('table'), float(dwell.get('held_s') or 0.0)
        self.report(f'Heard: no words; looked at {table}')
        self.report(f'Gaze: {table} (held {held:.1f} s)')
        region = gaze_fusion.region_of(task_type)
        # A fetch needs an object or a description: the look is the latter.
        description = 'chosen by gaze' if region else ''
        parsed = task_parser.Parsed(
            'task', task_type, reply={
                'TURN_OFF_LIGHT': 'Turning off the light.',
                'THROW_TRASH': 'Taking out the rubbish.',
            }.get(task_type, gaze_fusion.FETCH_REPLIES.get(region, '')),
            source='gaze')
        if region:
            self.report('Table: ' + table_line(task_type, by_gaze=True))
        self.report(f'Understood as: task {task_type} [by gaze: {table} '
                    f'for {held:.1f} s]')
        self.log_command(f'(looked at {table} {held:.1f} s)',
                         f'task {task_type}', 'gaze', {})
        try:
            # The decision is made: close the gaze camera before driving.
            self._release_camera()
            response = self._call(self.submit_client, SubmitTask.Request(
                task_type=task_type, object_name='', description=description,
                location=''))
            outcome = (f'accepted as {response.task_id}' if response.accepted
                       else f'rejected: {response.error}')
            self.log('task_submitted', task_type=task_type, by='gaze',
                     table=table, held_s=held, accepted=response.accepted,
                     task_id=response.task_id, error=response.error)
        except RuntimeError as problem:
            outcome = f'failed: {problem}'
            self.log('task_manager_error', error=str(problem))
        bad = 'reject' in outcome or 'failed' in outcome
        self.report(f'Result: {outcome}', warn=bad)
        self.say('Sorry, I cannot do that right now.' if bad
                 else parsed.reply)

    def _on_wake(self, event, turn_to, score=None, samples=0, by=None):
        """Report a wake word. Returns 'ignore' if it starts nothing."""
        fixed = float(self.get_parameter('fixed_turn_deg').value)
        if fixed:
            turn_to = (None if self.state in ('LISTENING', 'TURNING_TO_USER')
                       else math.radians(fixed))
        heard = {
            'time': time.time(), 'word': event.get('wake_word', '?'),
            'score': score,
            'by': by or ('model' if score is not None else 'speech'),
            'yaw_deg': (None if event.get('doa_yaw_rad') is None
                        else math.degrees(event['doa_yaw_rad'])),
            'confidence': event.get('doa_confidence') or 0.0,
            'samples': samples, 'turn_to_deg': (
                None if turn_to is None else math.degrees(turn_to)),
            'min_confidence': float(
                self.get_parameter('min_doa_confidence').value),
            'robot_state': self.state,
        }
        if bool(self.get_parameter('wake_test').value):
            heard['test'] = True
            self.wake_pub.publish(String(data=json.dumps(heard)))
            where = ('no reliable direction' if turn_to is None
                     else f'{heard["turn_to_deg"]:+.0f} deg')
            self.report(f'[wake test] "{heard["word"]}" score '
                        f'{score if score is not None else "-"}, voice '
                        f'from {where} (confidence {heard["confidence"]:.2f})'
                        '; nothing started')
            self.log('wake_test', wake_event=event, **heard)
            return 'ignore'
        ignored = None
        request = Wake.Request(has_direction=turn_to is not None)
        if turn_to is not None:
            request.yaw_degrees = math.degrees(turn_to)
        self.turning = False
        self.turn_over.clear()
        try:
            response = self._call(self.wake_client, request)
            self.turning = response.turning
            outcome = {'accepted': response.accepted,
                       'turning': response.turning,
                       'state': response.state, 'error': response.error}
            word = event.get('wake_word', '?')
            look = word in [str(w) for w in
                            self.get_parameter('gaze_wake_words').value]
            if look and not bool(self.get_parameter('use_gaze').value):
                self.report(f'Wake word "{word}" asks for a look, but gaze '
                            'is off: listening for words instead', warn=True)
                look = False
            self.expect = 'look' if look else 'command'
            if turn_to is None:
                where = 'no reliable direction'
            else:
                where = (
                    f'voice from {math.degrees(turn_to):+.0f} deg '
                    f'(confidence {event.get("doa_confidence") or 0:.2f})'
                )
            if response.error == 'NOT_STARTED':
                ignored = 'ignore'
                self.report(
                    f'Wake word "{word}" ignored: no run was started. '
                    'Press Start in the console first'
                )
            elif not response.accepted:
                self.report(
                    f'Wake word "{word}": {where}. Refused, robot is '
                    f'{response.state} ({response.error}); "stop" still '
                    'works', warn=True,
                )
            else:
                action = ('turning to the voice' if response.turning
                          else 'not turning')
                if (not response.turning
                        and bool(self.get_parameter('wake_wiggle').value)):
                    action += ', wiggling'
                    threading.Thread(target=self._wiggle, daemon=True).start()
                self.report(
                    f'Wake word "{word}": {where}. {action}, '
                    f'robot is {response.state}; waiting for '
                    + ('a look at a region' if self.expect == 'look'
                       else 'a spoken command')
                )
                if self.expect == 'look':
                    # Not in this thread: the voice loop must go on.
                    threading.Thread(target=self._open_camera,
                                     daemon=True).start()
        except RuntimeError as problem:
            outcome = {'error': str(problem)}
            self.report(f'Wake word: task manager unreachable: {problem}',
                        warn=True)
        self.log('wake', wake_event=event, **outcome,
                 turn_to_deg=None if turn_to is None
                 else math.degrees(turn_to))
        heard.update(test=False, **outcome)
        self.wake_pub.publish(String(data=json.dumps(heard)))
        return ignored

    def wake_thresholds(self):
        """Return the threshold of each WAKE_KEYS wake word."""
        base = float(self.get_parameter('threshold').value)
        values = {}
        for key in WAKE_KEYS:
            value = float(self.get_parameter(f'threshold_{key}').value)
            values[key] = value if value > 0 else base
        return values

    def _publish_live(self):
        """Publish the live wake score and direction (/voice/live)."""
        param = self.get_parameter
        thresholds = self.wake_thresholds()
        if self.args is not None:
            self.args.threshold = float(param('threshold').value)
            self.args.thresholds = {
                model: thresholds[wake_key(model)]
                for model in list(self.wake_models) if wake_key(model)}
            self.args.min_doa_confidence = float(
                param('min_doa_confidence').value)
        now = time.monotonic()
        with self.live_lock:
            live = dict(self.live)
            self.live['score'], self.live['word'] = 0.0, ''
            self.live['scores'] = {}
        direction = live['direction']
        calibrated = self.calibration
        message = {
            'running': self.args is not None,
            'paused': self.navigating(),
            'test': bool(param('wake_test').value),
            'threshold': float(param('threshold').value),
            'thresholds': thresholds,
            'scores': live['scores'],
            'min_confidence': float(param('min_doa_confidence').value),
            'score': live['score'], 'word': live['word'],
            'score_age_s': (None if live['scored_at'] is None
                            else now - live['scored_at']),
            'yaw_deg': None if direction is None
            else math.degrees(direction.yaw_rad),
            'confidence': 0.0 if direction is None else direction.confidence,
            'samples': 0 if direction is None else direction.samples,
            'state': self.state,
            'calibration': None if not calibrated else {
                'front_device_deg': calibrated.get('front_device_deg'),
                'sign': calibrated.get('sign'),
                'source': calibrated.get('source')},
        }
        self.live_pub.publish(String(data=json.dumps(message)))

    def _ask_or_end(self, kind):
        """
        Ask the user to repeat, or stop listening.

        Returns 'ask' to make the voice loop ask and listen again. That
        needs no call: the Task Manager stays LISTENING until a task is
        submitted or its own listening timeout ends the interaction.
        """
        if task_parser.should_ask_again(kind, self.state):
            self.log('ask')
            self.report('Result: asking the user to say it again')
            return 'ask'
        self.report(f'Result: nothing to do, robot is {self.state or "?"}')
        self._end_listening()
        return None

    def _end_listening(self):
        try:
            self.control('LISTEN_END')
        except RuntimeError as problem:
            self.log('task_manager_error', error=str(problem))

    def _gaze(self, spoken_at):
        """Ask gaze_node where the user looked; None without gaze."""
        if not bool(self.get_parameter('use_gaze').value):
            return None
        request = GazeDecision.Request()
        if spoken_at is not None:
            request.start_time = spoken_at[0] - float(
                self.get_parameter('gaze_before_s').value)
            request.end_time = spoken_at[1] + float(
                self.get_parameter('gaze_after_s').value)
        request.wait_s = float(self.get_parameter('gaze_wait_s').value)
        try:
            answer = self._call(self.gaze_client, request,
                                timeout=request.wait_s + 3.0)
        except RuntimeError as problem:
            self.report(f'Gaze unavailable: {problem}', warn=True)
            return None
        gaze = {'found': answer.found, 'table': answer.table,
                'share': round(answer.share, 2), 'frames': answer.frames,
                'via_robot': answer.via_robot, 'error': answer.error}
        self.report(
            f'Gaze: {answer.table or "no table"}'
            + (f' ({answer.share:.0%} of {answer.frames} frames'
               f'{", through the robot" if answer.via_robot else ""})'
               if answer.frames else '')
            + (f' [{answer.error}]' if answer.error else ''))
        return gaze

    def _release_camera(self):
        """Close the gaze camera (or give it back) before a task drives."""
        if not bool(self.get_parameter('use_gaze').value):
            return
        try:
            answer = self._call(self.release_client, Trigger.Request(),
                                timeout=45.0)
        except RuntimeError as problem:
            self.report(f'Camera release: {problem}', warn=True)
            return
        self.log('camera_released', success=answer.success,
                 message=answer.message)
        if not answer.success:
            self.report(f'Camera release: {answer.message}', warn=True)

    def _on_command(self, text, direction, spoken_at=None):
        after_deg = None
        if direction is not None:
            # Where the user was while speaking: about 0 if the turn
            # faced them.
            after_deg = round(math.degrees(direction.yaw_rad), 1)
            print(f'  [align] user at {after_deg:+.0f} deg after the turn '
                  '(0 = facing them)')
        where = '' if after_deg is None else f' (voice from {after_deg:+.0f} deg)'
        waiting = self.state in WAIT_STATES
        if not text:
            # Sound, but no words: noise, or speech that was not recognised.
            self.log('command', text='', user_after_turn_deg=after_deg)
            self.report(f'Heard sound but no words{where}')
            return self._ask_or_end('unknown')
        trace = {}
        preset = None
        if not waiting and self.get_parameter('understand').value == 'preset':
            preset = task_parser.preset_task(
                self.get_parameter('manual_task').value,
                self.get_parameter('manual_object').value,
            )
        # Before the gaze line: the console starts a new command at "Heard".
        self.report(f'Heard: "{text}"{where}' if text
                    else 'Heard: no words')
        # The region looked at while speaking may choose the task; the
        # LLM is told it too.
        gaze = None if waiting else self._gaze(spoken_at)
        ask = gaze_fusion.hinted_ask(self.ask, gaze, text)
        hinted = ask is not self.ask
        parsed = task_parser.parse(text, ask=ask, waiting=waiting,
                                   trace=trace, preset=preset)
        if hinted and 'llm_raw' in trace:
            trace['llm_hint'] = gaze['table']
        parsed, by_gaze, gaze_note = gaze_fusion.fuse(
            parsed, text, gaze, hinted=hinted)
        self.log('command', text=text, parsed=vars(parsed), llm=trace,
                 state=self.state, user_after_turn_deg=after_deg,
                 gaze=gaze, by_gaze=by_gaze, gaze_note=gaze_note)
        if (parsed.kind == 'task'
                and gaze_fusion.region_of(parsed.task_type)):
            self.report('Table: ' + table_line(
                parsed.task_type, by_gaze, parsed.source))
        if parsed.kind == 'task':
            meaning = f'task {parsed.task_type}'
            if parsed.object_name:
                meaning += f', object "{parsed.object_name}"'
            if parsed.description:
                meaning += f', description "{parsed.description}"'
            if gaze_note:
                meaning += f' ({gaze_note})'
        elif parsed.kind == 'stop':
            meaning = 'STOP (cancel the task)'
        elif parsed.kind == 'confirm':
            meaning = 'CONFIRM (hand-over done)'
        else:
            meaning = 'not a command'
        if parsed.source == 'manual':
            meaning += ' (chosen in the console, not from the words)'
        if parsed.source == 'llm' and parsed.reply:
            # The LLM's confirmation, or its question when it is unsure.
            meaning += f'; reply: "{parsed.reply}"'
        self.report(f'Understood as: {meaning} [by {parsed.source}]',
                    warn=parsed.kind == 'unknown')
        if 'llm_error' in trace:
            self.report(f'LLM failed, keyword rules used: '
                        f'{trace["llm_error"]}', warn=True)
        self.log_command(text, meaning, parsed.source, trace)
        try:
            if parsed.kind == 'stop':
                # Latch the software emergency stop and cancel the task.
                self.estop_pub.publish(Bool(data=True))
                response = self.control('CANCEL')
                outcome = ('cancel sent' if response.success
                           else f'nothing to cancel ({response.error})')
                self.log('stop', success=response.success,
                         error=response.error)
            elif parsed.kind == 'confirm':
                response = self.control('CONFIRM')
                outcome = ('confirmed' if response.success
                           else f'not confirmed ({response.error})')
                self.log('confirm', success=response.success,
                         error=response.error)
            elif parsed.kind == 'task':
                # The task drives at once: navigation needs its camera.
                self._release_camera()
                request = SubmitTask.Request(
                    task_type=parsed.task_type,
                    object_name=parsed.object_name,
                    description=parsed.description,
                    location='',
                )
                response = self._call(self.submit_client, request)
                outcome = (f'accepted as {response.task_id}'
                           if response.accepted
                           else f'rejected: {response.error}')
                self.log('task_submitted', task_type=parsed.task_type,
                         accepted=response.accepted,
                         task_id=response.task_id, error=response.error)
            else:
                self.say(parsed.reply)
                if waiting:
                    return None
                return self._ask_or_end(parsed.kind)
        except RuntimeError as problem:
            outcome = f'failed: {problem}'
            self.log('task_manager_error', error=str(problem))
        bad = ('reject' in outcome or 'failed' in outcome
               or 'not confirmed' in outcome)
        self.report(f'Result: {outcome}', warn=bad)
        if parsed.kind == 'task' and bad:
            self.say('Sorry, I cannot do that right now.')
        else:
            self.say(parsed.reply)

    # ---- the voice loop ----------------------------------------------

    def run_voice_loop(self):
        """Load the voice module and run its loop until Ctrl+C."""
        param = self.get_parameter
        voice_dir = Path(str(param('voice_dir').value))
        if not (voice_dir / 'voice_command.py').exists():
            self.get_logger().error(
                f'voice module not found at {voice_dir}; set voice_dir'
            )
            return
        sys.path.insert(0, str(voice_dir))
        try:
            import command_parser
            import voice_command
        except (ImportError, OSError) as problem:
            self.get_logger().error(
                f'Cannot load the voice module: {problem}. Run this node '
                'with the workspace venv (pip install -r '
                'voice/requirements.txt, python voice/download_models.py) '
                'and install PortAudio (sudo apt install libportaudio2).'
            )
            return

        llm = str(param('llm').value)
        # use_llm: the LLM (llm:=deepseek / gemini, its key from .env)
        # understands the command, with keyword rules when it fails or has
        # no key; false: keyword rules only. "Stop" never goes to it.
        if bool(param('use_llm').value) and llm in command_parser.PROVIDERS:
            self.ask = task_parser.make_asker(command_parser.PROVIDERS[llm])
        self.get_logger().info(
            f'Spoken task routing: LLM ({llm}), keyword rules as fallback'
            if self.ask is not None else 'Spoken task routing: keyword rules')

        mode = str(param('mic_service').value)
        url = str(param('xvf_url').value)
        calibrated = direction_calibration.load()
        self.calibration = calibrated
        if calibrated:
            print(f'Direction: microphone {calibrated["front_device_deg"]:.1f}'
                  f' deg is the front, sign {int(calibrated["sign"]):+d} '
                  f'({calibrated["source"]})')
        elif mode != 'none':
            print('Direction not calibrated yet: run '
                  '`ros2 run mlkdrg_control direction_calibrate` '
                  'first for a real turn.')
        service = None
        if mode == 'inprocess':
            address = urlparse(url)
            service = MicService(
                str(param('sound_dir').value),
                address.hostname or '127.0.0.1', address.port or 8765,
                offset_deg=calibrated['offset_deg'] if calibrated else None,
                min_energy=float(param('min_doa_energy').value),
            ).start()
            time.sleep(1.5)  # first audio blocks and direction readings
            self.mic_service = service
            self._pause_mic()

        sign = int(param('doa_sign').value)
        if sign == 0:
            sign = int(calibrated['sign']) if calibrated else 1

        # The loop only transcribes; this node turns the text into a task.
        argv = [
            '--no-llm', '--llm', llm,
            '--audio-source', 'local' if mode == 'none' else 'xvf',
            '--xvf-url', url,
            '--threshold', str(param('threshold').value),
            '--doa-sign', str(sign),
            '--min-doa-confidence', str(param('min_doa_confidence').value),
        ]
        for option in ('mic', 'speaker'):
            if str(param(option).value):
                argv += [f'--{option}', str(param(option).value)]
        if not bool(param('save_recordings').value):
            argv.append('--no-save')
        if not bool(param('wake_clip').value):
            argv.append('--no-wake-clip')
        elif float(param('wake_clip_threshold').value) > 0:
            argv += ['--wake-clip-threshold',
                     str(param('wake_clip_threshold').value)]
        parser = argparse.ArgumentParser(
            parents=[voice_command.build_parser()]
        )
        print(f'Log:     {self.log_path}')
        self.args = parser.parse_args(argv)
        try:
            voice_command.run(self.args, self, self.on_event)
        finally:
            if service is not None:
                service.stop()


def main(args=None):
    """Run the voice node."""
    # KWS runs continuously. Speech-to-text runs for task commands. On the Jetson
    # that is one to two cores, which starved navigation (obstacle cloud
    # at 2 Hz, the collision monitor stopping the base). A lower priority
    # gives the CPU to navigation first; threads started later inherit it.
    try:
        os.nice(VOICE_NICE)
    except OSError:
        pass
    rclpy.init(args=args)
    node = VoiceNode()

    def spin():
        try:
            rclpy.spin(node)
        except (KeyboardInterrupt, ExternalShutdownException):
            pass

    spinner = threading.Thread(target=spin, daemon=True)
    spinner.start()
    try:
        node.run_voice_loop()
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            rclpy.shutdown()
        # Let the spin thread leave ROS before the interpreter exits.
        spinner.join(2.0)


if __name__ == '__main__':
    main()
