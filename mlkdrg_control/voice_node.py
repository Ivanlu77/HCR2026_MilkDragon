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
* While the robot is moving, "stop" needs no wake word: the loop listens
  for it all the time and it goes to ``/stop`` (``safety_stop``), which
  cancels the task and holds the base. "Stop" given as a command after
  the wake word does the same.
* An accepted wake word that needs no turn is answered with a small
  left-right wiggle of the base (``wake_wiggle``), so the user can see
  the robot heard them even without a speaker.
* What the robot understood is said out loud (``speak``), if the speech
  model is installed: the confirmation, the question back, or a refusal.
* A wake word the Task Manager refuses with ``NOT_STARTED`` (nobody has
  pressed Start) is ignored: no answer, no beep, nothing recorded.
* Besides the openWakeWord models and "milk dragon" in the transcribed
  text, every short stretch of speech is checked by the clip classifier
  (``voice/wake_clip.py``, parameter ``wake_clip``, off by default),
  which also knows the Chinese 奶龙.
* For testing the wake word and the sound direction on their own, the
  node publishes the live wake score and direction on ``/voice/live``
  (10 Hz) and every wake word on ``/voice/wake_heard``, both JSON in a
  ``std_msgs/String``. With ``wake_test`` true a wake word is only
  reported there: the Task Manager is not told, nothing turns, nothing
  is recorded. ``threshold`` and ``min_doa_confidence`` can be changed
  while running.

How a command is understood can be switched while running, which the
debug console does when a run is started: ``understand`` is ``llm`` (the
LLM, or keyword rules without one) or ``manual``. With ``manual`` the
robot still turns and listens, but whatever is said, the task is
``manual_task`` (with ``manual_object`` for the two fetch tasks). "Stop"
and the hand-over confirmation always go by the words.

The wake word, audio, speech-to-text and LLM stay inside this module, as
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
from mlkdrg_control import direction_calibration, task_parser
from mlkdrg_control.xvf_service import default_repo_dir, MicService
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Empty, String
from xlerobot_interfaces.msg import TaskStatus
from xlerobot_interfaces.srv import SubmitTask, TaskControl, Wake

WAIT_STATES = ('WAIT_LOAD', 'WAIT_TAKE')
# States in which "stop" is listened for without a wake word.
MOVING_STATES = ('TURNING_TO_USER', 'NAVIGATING', 'ALIGNING', 'MANIPULATING',
                 'RETURNING')
# Task states in which the voice is switched off: the base is driving and
# navigation needs the CPU.
NAVIGATING_STATES = ('NAVIGATING', 'ALIGNING', 'RETURNING')
# Actions that drive the base whoever sent them (a task, the console's
# map page, a script): while one has a goal running, the voice is off too.
DRIVING_ACTIONS = ('/navigation/move_to', '/navigate_to_pose',
                   '/object_approach/align')


# Seconds over which /voice/live keeps the highest wake score, so a
# short peak between two messages is not lost.
LIVE_PERIOD = 0.1
# Wake words /voice/wake_heard is kept for, for a console that starts late.
WAKE_HISTORY = 20

# Priority of the voice process (0 normal, 19 lowest): below navigation.
VOICE_NICE = 10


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
        declare('threshold', 0.35)
        # Also check each short stretch of speech for 奶龙 / Milk Dragon
        # with the clip classifier (voice/wake_clip.py). Off by default:
        # it still takes much ordinary speech for a wake word. Its
        # threshold: 0 or less uses the one saved with its weights.
        declare('wake_clip', False)
        declare('wake_clip_threshold', 0.0)
        declare('llm', 'gemini')
        declare('use_llm', True)
        # llm: understand the command. manual: always start manual_task.
        declare('understand', 'llm')
        declare('manual_task', '')
        declare('manual_object', '')
        # 0: use the sign saved by direction_calibrate.
        declare('doa_sign', 0)
        declare('min_doa_confidence', 0.5)
        # A direction reading counts only while the microphone measures
        # at least this much sound energy.
        declare('min_doa_energy', direction_calibration.MIN_SPEECH_ENERGY)
        declare('turn_wait_s', 25.0)
        declare('save_recordings', True)
        # Say what was understood (needs the speech model).
        declare('speak', True)
        # Answer a wake word with a small left-right turn of the base.
        declare('wake_wiggle', True)
        # Test the wake word and direction alone: report, start nothing.
        declare('wake_test', False)
        declare('wiggle_speed', 0.6)      # rad/s
        declare('wiggle_seconds', 0.35)   # each way from the middle
        declare('cmd_vel_topic', '/cmd_vel')
        declare('log_dir', str(Path.home() / '.ros' / 'mlkdrg_voice_logs'))

        log_dir = Path(str(self.get_parameter('log_dir').value))
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = log_dir / f'{datetime.now():%Y%m%d_%H%M%S}.jsonl'
        # One readable line per spoken command, kept across runs.
        self.commands_path = log_dir / 'commands.log'
        self.turn_wait = float(self.get_parameter('turn_wait_s').value)
        self.interaction = 0
        self.ask = None
        self.state = ''
        self.turning = False
        self.turn_over = threading.Event()
        self.say_out_loud = None
        self.stop_pub = self.create_publisher(Empty, '/stop', 5)
        self.velocity_pub = self.create_publisher(
            Twist, str(self.get_parameter('cmd_vel_topic').value), 5
        )
        self.wiggling = threading.Lock()
        # The voice loop's parsed arguments: threshold and confidence are
        # read from them on every block, so changing them takes effect.
        self.args = None
        self.calibration = None
        self.live = {'score': 0.0, 'word': '', 'direction': None,
                     'scored_at': None}
        self.live_lock = threading.Lock()
        self.live_pub = self.create_publisher(String, '/voice/live', 10)
        self.wake_pub = self.create_publisher(
            String, '/voice/wake_heard',
            QoSProfile(depth=WAKE_HISTORY,
                       reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_timer(LIVE_PERIOD, self._publish_live)
        self.driving = {}    # action name -> whether a goal is running

        self.wake_client = self.create_client(Wake, '/interaction/wake')
        self.submit_client = self.create_client(SubmitTask, '/task/submit')
        self.control_client = self.create_client(
            TaskControl, '/task/control'
        )
        self.create_subscription(
            TaskStatus, '/task/status', self._on_status,
            QoSProfile(
                depth=10,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            ),
        )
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
        """Return whether the base is driving somewhere: voice off."""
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

    def on_event(self, name, **data):
        """Take one event from the voice loop."""
        if name == 'watch_stop':
            return self.state in MOVING_STATES
        if name == 'paused':
            return self.navigating()
        if name == 'ready':
            self.say_out_loud = data['say']
            return None
        if name == 'stop':
            # Heard without a wake word while the robot was moving.
            self.stop_pub.publish(Empty())
            self.log('stop', text=data['text'], source='always_listening',
                     state=self.state)
            self.report(f'STOP heard while {self.state}: '
                        f'"{data["text"]}"', warn=True)
            self.say('Stopping.')
            return None
        if name == 'score':
            with self.live_lock:
                live = self.live
                if data['score'] >= live['score'] or live['word'] == '':
                    live['score'], live['word'] = data['score'], data['word']
                live['direction'] = data['direction']
                live['scored_at'] = time.monotonic()
            return None
        if name == 'wake':
            self.interaction += 1
            return self._on_wake(data['event'], data['turn_to'],
                                 data.get('score'), data.get('samples', 0),
                                 data.get('by'))
        elif name == 'listening':
            self.log(name)
        elif name == 'no_command':
            self.log(name)
            if self._preset() is not None and self.state == 'LISTENING':
                # The task was chosen by hand: silence does not stop it.
                self._on_command('', None)
                return None
            self.report('Heard nothing: waiting for the wake word again')
            self._end_listening()
        elif name == 'command':
            return self._on_command(data['text'], data['user_direction'])
        return None

    def _preset(self):
        """Return the task chosen by hand, or None to understand speech."""
        if str(self.get_parameter('understand').value) != 'manual':
            return None
        preset = task_parser.preset_task(
            str(self.get_parameter('manual_task').value),
            str(self.get_parameter('manual_object').value),
        )
        if preset is None:
            self.report('understand is "manual" but manual_task is not a '
                        'task: understanding the command instead', warn=True)
        return preset

    def _on_wake(self, event, turn_to, score=None, samples=0, by=None):
        """Report a wake word. Returns 'ignore' if it starts nothing."""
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
                    f'robot is {response.state}'
                )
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

    def _publish_live(self):
        """Publish the live wake score and direction (/voice/live)."""
        param = self.get_parameter
        if self.args is not None:
            self.args.threshold = float(param('threshold').value)
            self.args.min_doa_confidence = float(
                param('min_doa_confidence').value)
        now = time.monotonic()
        with self.live_lock:
            live = dict(self.live)
            self.live['score'], self.live['word'] = 0.0, ''
        direction = live['direction']
        calibrated = self.calibration
        message = {
            'running': self.args is not None,
            'paused': self.navigating(),
            'test': bool(param('wake_test').value),
            'threshold': float(param('threshold').value),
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

    def _on_command(self, text, direction):
        after_deg = None
        if direction is not None:
            # Where the user was while speaking: about 0 if the turn
            # faced them.
            after_deg = round(math.degrees(direction.yaw_rad), 1)
            print(f'  [align] user at {after_deg:+.0f} deg after the turn '
                  '(0 = facing them)')
        where = '' if after_deg is None else f' (voice from {after_deg:+.0f} deg)'
        waiting = self.state in WAIT_STATES
        preset = None if waiting else self._preset()
        if not text and preset is None:
            # Sound, but no words: noise, or speech that was not recognised.
            self.log('command', text='', user_after_turn_deg=after_deg)
            self.report(f'Heard sound but no words{where}')
            return self._ask_or_end('unknown')
        trace = {}
        parsed = task_parser.parse(text, self.ask, waiting, trace, preset)
        self.log('command', text=text, parsed=vars(parsed), llm=trace,
                 state=self.state, user_after_turn_deg=after_deg)
        self.report(f'Heard: "{text}"{where}' if text
                    else 'Heard: no words')
        if parsed.kind == 'task':
            meaning = f'task {parsed.task_type}'
            if parsed.object_name:
                meaning += f', object "{parsed.object_name}"'
            if parsed.description:
                meaning += f', description "{parsed.description}"'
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
                # safety_stop holds the base and cancels as well; the
                # direct CANCEL is for when it is not running.
                self.stop_pub.publish(Empty())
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
                request = SubmitTask.Request(
                    task_type=parsed.task_type,
                    object_name=parsed.object_name,
                    description=parsed.description,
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
        if bool(param('use_llm').value):
            self.ask = task_parser.make_asker(command_parser.PROVIDERS[llm])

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
    # Listening never stops: wake word, voice detection and, for every
    # short stretch of speech (or noise), speech-to-text. On the Jetson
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
