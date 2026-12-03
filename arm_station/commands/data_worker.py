"""
Record training data on both arms: by hand, or while a policy acts (DAgger).

Run by arm_station with the LeRobot Python, from the folder that holds
``commands/``. The first option says which::

    python -m commands.data_worker --mode=record --robot.type=mixed_so_follower ...
        --teleop.type=remote_so_leader ... --dataset.repo_id=... --dataset.root=...
    python -m commands.data_worker --mode=dagger --strategy.type=dagger ...
        --policy.path=... (and the same robot, teleop and dataset)

The leader arms are on the laptop (``remote_so_leader``, see
``leader_link``). The dataset has the cameras, joints and names of the
recordings the models were trained on (``mixed_so_follower``); DAgger's
adds an ``intervention`` column (always true: only corrections are kept).

**record**: the followers copy the leaders; each episode is recorded
between ``start`` and ``save`` (or ``discard``). On opening, and after a
``halt``, the leaders are first moved to where the followers are, then let
go, so nothing jumps (``ALIGNING``).

**dagger**: ``start`` runs the policy (``AUTONOMOUS``). ``pause`` stops it
(``PAUSED``: the followers hold, the leaders are moved to them); ``correct``
lets the person take over with the leaders (``CORRECTING``, recorded);
``save`` ends the correction and keeps it as one episode, ``discard``
throws it away; ``resume`` gives the arms back to the policy.
Two commands do it in one click each: ``takeover`` pauses and, once the
leaders are at the followers, starts the correction; ``giveback`` saves
the correction and, once it is written, gives the arms back. A SmolVLA
model runs as the policy worker runs it (TensorRT, guided RTC) when
``ARM_STATION_SMOLVLA_BACKEND=tensorrt``. ``stop``
ends the run (the arms go back to where they were at opening). LeRobot's
DAgger strategy (``lerobot.rollout.strategies.dagger``) does the work;
these commands replace its keyboard.

Commands, one JSON object per line on stdin: ``{"cmd": "start"}``,
``pause``, ``resume``, ``correct``, ``save``, ``discard``, ``takeover``,
``giveback``, ``stop``,
``halt`` (the soft stop: stop moving, keep nothing unfinished) and
``close`` (finish the dataset, arms back, torque off, exit). End of stdin
closes too.

Events on stdout, ``@@ {"event": ...}``: ``loading``, ``ready``,
``status`` (twice a second), ``ack``, ``saved``, ``discarded``,
``warning``, ``failed``, ``closed``.
"""

from __future__ import annotations

import json
import logging
import queue
import sys
import threading
import time

from commands import orphan

logger = logging.getLogger(__name__)
_emit_lock = threading.Lock()
MODES = ('record', 'dagger')
ALIGN_S = 2.0           # the leaders going to the followers
RAMP_S = 1.5            # the followers going to the leaders
JUMP_LIMIT = 10.0       # leader and follower further apart than this: ramp


def emit(event, **fields):
    """Write one event line for arm_station."""
    line = '@@ ' + json.dumps({'event': event, 'time': time.time(), **fields},
                              default=str)
    with _emit_lock:
        sys.stdout.write(line + '\n')
        sys.stdout.flush()


def split_mode(argv):
    """Return ``(mode, argv without --mode=)``; raise ValueError if none."""
    mode, rest = None, []
    for arg in argv:
        if arg.startswith('--mode='):
            mode = arg.split('=', 1)[1]
        else:
            rest.append(arg)
    if mode not in MODES:
        raise ValueError(f'--mode= must be one of {MODES}, got {mode!r}')
    return mode, rest


def read_commands(lines, commands):
    """Put each command line into the ``commands`` queue; 'close' at the end."""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            command = json.loads(line)
            if not isinstance(command, dict) or 'cmd' not in command:
                raise ValueError(line)
        except ValueError:
            emit('ack', cmd='?', ok=False, error='BAD_COMMAND', line=line)
            continue
        commands.put(command)
    # End of stdin: arm_station has gone. Close, and if that hangs, exit.
    orphan.exit_if_stuck()
    commands.put({'cmd': 'close'})


def joints(values, keys):
    """Return ``{key: float}`` for the keys of ``values`` among ``keys``."""
    return {key: float(values[key]) for key in keys if key in values}


def farthest(a, b):
    """Return the largest difference between two poses (0 if none shared)."""
    shared = [key for key in a if key in b]
    return max((abs(a[key] - b[key]) for key in shared), default=0.0)


def ramp(send, start, end, seconds, fps, sleep):
    """Send poses from ``start`` to ``end`` over ``seconds``."""
    steps = max(int(seconds * fps), 1)
    for step in range(1, steps + 1):
        t = step / steps
        send({key: start[key] * (1 - t) + end[key] * t
              for key in start if key in end})
        sleep(1.0 / fps)


# ---- record ------------------------------------------------------------------

class RecordSession:
    """
    Recording by hand: the followers copy the leaders, episodes on request.

    No LeRobot inside: ``robot``, ``teleop`` and ``dataset`` are LeRobot's
    objects (or the tests' fakes), ``process(obs, action)`` returns
    ``(processed observation, processed action, action to send)`` and
    ``frame(obs, action)`` the dataset frame of one tick.
    """

    def __init__(self, robot, teleop, dataset, process, frame, task, fps,
                 max_episode_s, clock=time.monotonic, sleep=time.sleep):
        self.robot, self.teleop, self.dataset = robot, teleop, dataset
        self.process, self.frame = process, frame
        self.task, self.fps, self.max_episode_s = task, fps, max_episode_s
        self.clock, self.sleep = clock, sleep
        self.keys = list(teleop.action_features)
        self.phase = 'ALIGNING'
        self.frames = 0
        self.started = None
        self.saved = self.discarded = 0
        self.was_stale = False

    # -- what the person asks ----------------------------------------------

    def handle(self, command):
        """Carry out one command; return ``(ok, error)``."""
        name = command.get('cmd')
        if name == 'start':
            if self.phase != 'FOLLOWING':
                return False, 'NOT_FOLLOWING'
            if self.teleop_stale():
                return False, 'LEADER_SILENT'
            self.phase, self.frames, self.started = 'RECORDING', 0, self.clock()
            return True, ''
        if name == 'save':
            if self.phase != 'RECORDING':
                return False, 'NOT_RECORDING'
            return self.save()
        if name == 'discard':
            if self.phase != 'RECORDING':
                return False, 'NOT_RECORDING'
            self.discard('asked')
            return True, ''
        if name == 'halt':
            if self.phase == 'RECORDING':
                self.discard('stop')
            self.phase = 'HALTED'
            return True, ''
        if name == 'resume':
            if self.phase != 'HALTED':
                return False, 'NOT_HALTED'
            self.phase = 'ALIGNING'
            return True, ''
        return False, 'UNKNOWN_COMMAND'

    def save(self):
        frames = self.frames
        if frames == 0:
            self.discard('empty')
            return False, 'EMPTY_EPISODE'
        self.phase = 'SAVING'
        emit('saving', frames=frames)
        try:
            self.dataset.save_episode()
        except Exception as exc:    # noqa: BLE001 - reported, recording goes on
            logger.exception('Saving the episode failed')
            self._clear()
            self.phase = 'FOLLOWING'
            return False, f'SAVE_FAILED: {exc}'
        self.saved += 1
        self.phase = 'FOLLOWING'
        emit('saved', episodes=self.dataset.num_episodes, frames=frames)
        return True, ''

    def discard(self, why):
        frames = self.frames
        self._clear()
        self.discarded += 1
        self.phase = 'FOLLOWING' if self.phase == 'RECORDING' else self.phase
        emit('discarded', frames=frames, why=why)

    def _clear(self):
        self.dataset.clear_episode_buffer()
        self.frames, self.started = 0, None

    def teleop_stale(self):
        return bool(getattr(self.teleop, 'stale', False))

    # -- one control cycle --------------------------------------------------

    def align(self, obs):
        """Move the leaders to the followers, let them go; then follow."""
        follower = joints(obs, self.keys)
        if not getattr(self.teleop, 'feedback_features', None):
            self.phase = 'FOLLOWING'
            return
        self.teleop.enable_torque()
        leader = joints(self.teleop.get_action(), self.keys)
        if farthest(leader, follower) > 0.5:
            ramp(self.teleop.send_feedback, leader, follower, ALIGN_S,
                 self.fps, self.sleep)
            self.sleep(0.3)     # the leaders reach the last pose
        self.teleop.disable_torque()
        self.phase = 'FOLLOWING'
        self.was_stale = True   # check the distance before following

    def tick(self):
        """One cycle: read, copy the leaders (and record). Returns nothing."""
        obs = self.robot.get_observation()
        if self.phase == 'ALIGNING':
            self.align(obs)
            return
        if self.phase not in ('FOLLOWING', 'RECORDING'):
            return      # HALTED: the followers hold their last goal
        action = self.teleop.get_action()
        if self.teleop_stale():
            if self.phase == 'RECORDING':
                self.discard('leader arms silent')
                emit('warning', error='LEADER_SILENT')
            self.was_stale = True
            return      # no new goal: the followers hold
        processed_obs, processed, to_send = self.process(obs, action)
        if self.was_stale:
            # Back from silence or alignment: do not jump to the leaders.
            self.was_stale = False
            follower = joints(obs, self.keys)
            target = joints(to_send, self.keys)
            if farthest(follower, target) > JUMP_LIMIT:
                ramp(self.robot.send_action, follower, target, RAMP_S,
                     self.fps, self.sleep)
                return
        self.robot.send_action(to_send)
        if self.phase == 'RECORDING':
            self.dataset.add_frame(self.frame(processed_obs, processed))
            self.frames += 1
            if self.clock() - self.started >= self.max_episode_s:
                emit('warning', error='EPISODE_TIME_UP',
                     seconds=self.max_episode_s)
                self.save()

    def status(self):
        age = getattr(self.teleop, 'age_s', lambda: None)()
        return {
            'phase': self.phase, 'episodes': self.dataset.num_episodes,
            'frames': self.frames, 'saved': self.saved,
            'discarded': self.discarded,
            'episode_s': (None if self.started is None
                          else round(self.clock() - self.started, 1)),
            'leader_age_s': None if age is None else round(age, 3),
            'leader_stale': self.teleop_stale(),
        }


def writer_args(cfg, robot):
    """Return the dataset writer settings of ``--dataset.*`` (create and resume)."""
    data = cfg.dataset
    cameras = len(getattr(robot, 'cameras', {}) or {})
    return {
        'batch_encoding_size': data.video_encoding_batch_size,
        'rgb_encoder': data.rgb_encoder, 'depth_encoder': data.depth_encoder,
        'streaming_encoding': data.streaming_encoding,
        'encoder_queue_maxsize': data.encoder_queue_maxsize,
        'encoder_threads': data.encoder_threads,
        'image_writer_processes': data.num_image_writer_processes,
        'image_writer_threads': data.num_image_writer_threads_per_camera * cameras,
    }


def reopen_dataset(cfg, robot, dataset):
    """
    Return ``dataset`` ready to record again.

    A run's end finalizes it (LeRobot's ``VideoEncodingManager``), after
    which it takes no frames: resume it on disk instead.
    """
    if not getattr(dataset, '_is_finalized', False):
        return dataset
    from lerobot.datasets import LeRobotDataset
    return LeRobotDataset.resume(dataset.repo_id, root=dataset.root,
                                 **writer_args(cfg, robot))


def open_dataset(cfg, robot, features):
    """Open the dataset at ``cfg.dataset.root``: resume it, or create it."""
    from pathlib import Path

    from lerobot.datasets import LeRobotDataset

    data = cfg.dataset
    common = writer_args(cfg, robot)
    if (Path(data.root) / 'meta' / 'info.json').is_file():
        from lerobot.common.control_utils import (
            sanity_check_dataset_robot_compatibility,
        )
        dataset = LeRobotDataset.resume(data.repo_id, root=data.root, **common)
        sanity_check_dataset_robot_compatibility(dataset, robot, data.fps,
                                                 features)
        return dataset
    return LeRobotDataset.create(
        data.repo_id, data.fps, root=data.root, robot_type=robot.robot_type,
        features=features, use_videos=data.video, **common)


def run_record(cfg, commands):
    """Run the record mode: connect, follow and record on request, close."""
    from lerobot.datasets import (
        aggregate_pipeline_dataset_features, create_initial_features,
        VideoEncodingManager,
    )
    from lerobot.processor import make_default_processors
    from lerobot.robots import make_robot_from_config
    from lerobot.teleoperators import make_teleoperator_from_config
    from lerobot.utils.constants import ACTION, OBS_STR
    from lerobot.utils.feature_utils import (
        build_dataset_frame, combine_feature_dicts,
    )

    teleop_processor, action_processor, obs_processor = make_default_processors()
    robot = make_robot_from_config(cfg.robot)
    teleop = make_teleoperator_from_config(cfg.teleop)
    features = combine_feature_dicts(
        aggregate_pipeline_dataset_features(
            pipeline=teleop_processor,
            initial_features=create_initial_features(
                action=robot.action_features),
            use_videos=cfg.dataset.video),
        aggregate_pipeline_dataset_features(
            pipeline=obs_processor,
            initial_features=create_initial_features(
                observation=robot.observation_features),
            use_videos=cfg.dataset.video),
    )
    dataset = open_dataset(cfg, robot, features)
    start_pose = None
    try:
        teleop.connect()
        robot.connect()
        obs = robot.get_observation()
        start_pose = joints(obs, list(robot.action_features))

        def process(obs, action):
            processed = teleop_processor((action, obs))
            return obs_processor(obs), processed, action_processor((processed, obs))

        def frame(obs, action):
            return {**build_dataset_frame(dataset.features, obs, prefix=OBS_STR),
                    **build_dataset_frame(dataset.features, action, prefix=ACTION),
                    'task': cfg.dataset.single_task}

        session = RecordSession(
            robot, teleop, dataset, process, frame, cfg.dataset.single_task,
            cfg.dataset.fps, float(cfg.dataset.episode_time_s))
        emit('ready', mode='record', repo_id=dataset.repo_id,
             root=str(dataset.root), episodes=dataset.num_episodes,
             task=cfg.dataset.single_task)
        period = 1.0 / cfg.dataset.fps
        last_status, ticks, last_ticks = 0.0, 0, 0
        with VideoEncodingManager(dataset):
            while True:
                began = time.monotonic()
                try:
                    command = commands.get_nowait()
                except queue.Empty:
                    command = None
                if command is not None:
                    if command.get('cmd') == 'close':
                        if session.phase == 'RECORDING':
                            session.discard('closing')
                        emit('ack', cmd='close', ok=True, error='')
                        break
                    ok, error = session.handle(command)
                    emit('ack', cmd=command.get('cmd'), ok=ok, error=error,
                         phase=session.phase)
                session.tick()
                ticks += 1
                now = time.monotonic()
                if now - last_status >= 0.5:
                    hz = (ticks - last_ticks) / (now - last_status) if last_status else 0.0
                    emit('status', mode='record', control_hz=round(hz, 1),
                         **session.status())
                    last_status, last_ticks = now, ticks
                time.sleep(max(0.0, period - (time.monotonic() - began)))
    finally:
        try:
            dataset.finalize()
        except Exception:   # noqa: BLE001 - closing anyway
            logger.exception('Finalizing the dataset failed')
        if start_pose and robot.is_connected:
            try:
                now = joints(robot.get_observation(), list(start_pose))
                ramp(robot.send_action, now, start_pose, 3.0, 50, time.sleep)
            except Exception:   # noqa: BLE001 - closing anyway
                logger.exception('Going back to the start pose failed')
        for device in (teleop, robot):
            try:
                if device.is_connected:
                    device.disconnect()
            except Exception:   # noqa: BLE001 - closing anyway
                logger.exception('Disconnecting %s failed', device)


# ---- dagger ------------------------------------------------------------------

class DaggerControl:
    """
    The page's buttons for LeRobot's DAgger strategy (instead of its keys).

    ``events`` is the strategy's ``DAggerEvents``; ``dataset`` the dataset
    it records into: its ``save_episode`` is wrapped so that a correction
    can be thrown away instead (``discard``) and each save is reported.
    """

    def __init__(self, events, dataset, teleop):
        self.events, self.teleop = events, teleop
        self.running = False
        self.discard_next = False
        self.then = None    # (phase, command): sent once the phase is reached
        self.saved = self.discarded = 0
        self.correction_started = None
        self.attach(dataset)

    def attach(self, dataset):
        """Record into ``dataset`` (again after a run finalized the last one)."""
        self.dataset = dataset
        original = dataset.save_episode

        def save_episode(*args, **kwargs):
            frames = self.buffered()
            if self.discard_next:
                self.discard_next = False
                dataset.clear_episode_buffer()
                if frames:
                    self.discarded += 1
                    emit('discarded', frames=frames)
                return None
            if not frames:
                return None     # nothing recorded (the run's last save)
            # Encode the cameras one after another in this process: forked
            # encoder processes deadlock here (CUDA/TensorRT and camera
            # threads), and the save then never returns.
            kwargs['parallel_encoding'] = False
            result = original(*args, **kwargs)
            self.saved += 1
            emit('saved', episodes=dataset.num_episodes, frames=frames)
            return result

        dataset.save_episode = save_episode

    def buffered(self):
        """Frames waiting in the episode buffer (the writer holds it now)."""
        holder = getattr(self.dataset, 'writer', None) or self.dataset
        buffer = getattr(holder, 'episode_buffer', None) or {}
        return int(buffer.get('size') or 0)

    def phase(self):
        return self.events.phase.value.upper() if self.running else 'IDLE'

    def handle(self, command):
        """Carry out one command (not start / close); return ``(ok, error)``."""
        name, phase = command.get('cmd'), self.phase()
        if name in ('takeover', 'giveback'):
            # One click each: the second half waits for the first (LeRobot
            # takes one transition at a time, valid in the phase it is in).
            first, then = {
                ('takeover', 'AUTONOMOUS'): ('pause', ('PAUSED', 'correct')),
                ('takeover', 'PAUSED'): ('correct', None),
                ('giveback', 'CORRECTING'): ('save', ('PAUSED', 'resume')),
                ('giveback', 'PAUSED'): ('resume', None),
            }.get((name, phase), (None, None))
            if first is None:
                return False, f'DAGGER_CANNOT_{name.upper()}_IN_{phase}'
            ok, error = self.handle({'cmd': first})
            self.then = then if ok else None
            return ok, error
        self.then = None    # any other command replaces a pending step
        wanted = {
            'pause': ('AUTONOMOUS', 'pause_resume'),
            'resume': ('PAUSED', 'pause_resume'),
            'correct': ('PAUSED', 'correction'),
            'save': ('CORRECTING', 'correction'),
            'discard': ('CORRECTING', 'correction'),
        }
        if name in wanted:
            needed, event = wanted[name]
            if phase != needed:
                return False, f'DAGGER_NOT_{needed}'
            if name == 'correct' and getattr(self.teleop, 'stale', False):
                return False, 'LEADER_SILENT'
            if name == 'discard':
                self.discard_next = True
            self.events.request_transition(event)
            return True, ''
        if name in ('stop', 'halt'):
            if not self.running:
                return True, ''
            if phase == 'CORRECTING':
                self.discard_next = True
                self.events.request_transition('correction')
            elif phase == 'AUTONOMOUS' and name == 'halt':
                self.events.request_transition('pause_resume')
            if name == 'stop':
                self.events.stop_recording.set()
            return True, ''
        return False, 'UNKNOWN_COMMAND'

    def follow_up(self):
        """
        Send the second half of a one-click command once its phase is reached.

        Returns the ``ack`` event to report, or None. LeRobot changes the
        phase when it takes a transition, then moves the leaders or saves
        the episode before it takes the next one, so the step sent here
        runs after that work.
        """
        if self.then is None:
            return None
        phase, name = self.then
        now = self.phase()
        if now == phase:
            self.then = None
            ok, error = self.handle({'cmd': name})
            return {'cmd': name, 'ok': ok, 'error': error, 'phase': self.phase()}
        if now not in ('AUTONOMOUS', 'PAUSED', 'CORRECTING'):
            self.then = None    # the run ended meanwhile
        return None

    def watch_leader(self):
        """In a correction, silent leaders throw it away (followers hold)."""
        if self.phase() == 'CORRECTING' and getattr(self.teleop, 'stale', False):
            self.discard_next = True
            self.events.request_transition('correction')
            emit('warning', error='LEADER_SILENT')

    def status(self):
        age = getattr(self.teleop, 'age_s', lambda: None)()
        return {'phase': self.phase(), 'next': self.then[1] if self.then else '',
                'episodes': self.dataset.num_episodes,
                'frames': self.buffered(), 'saved': self.saved,
                'discarded': self.discarded,
                'leader_age_s': None if age is None else round(age, 3),
                'leader_stale': bool(getattr(self.teleop, 'stale', False))}


def run_dagger(cfg, commands):
    """Run the dagger mode: load the policy, run DAgger on request, close."""
    from commands.policy_worker import Meter, setup_smolvla_tensorrt
    from lerobot.rollout import build_rollout_context, create_strategy, LinkedEvent
    import lerobot.rollout.context as rollout_context
    from lerobot.rollout.strategies import dagger
    from lerobot.utils.process import ProcessSignalHandler

    # The page's buttons are the keyboard: no key listener (there is no
    # keyboard on the arm Jetson, and stdin is the command pipe).
    dagger._init_dagger_keyboard = lambda events, config: None
    signals = ProcessSignalHandler(use_threads=True, display_pid=False)
    meter = Meter()
    original_loader = rollout_context._load_pretrained_policy
    original_factory = rollout_context.create_inference_engine
    # SmolVLA on TensorRT with guided RTC, exactly as the policy worker runs it.
    trt_owner = setup_smolvla_tensorrt(cfg, rollout_context)
    try:
        _run_dagger(cfg, commands, signals, meter, rollout_context, LinkedEvent,
                    build_rollout_context, create_strategy, dagger)
    finally:
        rollout_context._load_pretrained_policy = original_loader
        rollout_context.create_inference_engine = original_factory
        if trt_owner is not None:
            trt_owner.close()


def _run_dagger(cfg, commands, signals, meter, rollout_context, LinkedEvent,
                build_rollout_context, create_strategy, dagger):
    """Run the DAgger session itself (see :func:`run_dagger`)."""
    from commands.policy_worker import install_hooks, time_policy_calls
    install_hooks(rollout_context, meter)   # state clamp, ACT chunks, finite actions
    ctx = build_rollout_context(cfg, LinkedEvent(signals.shutdown_event))
    time_policy_calls(ctx.policy.policy, meter)
    strategy = create_strategy(cfg.strategy)
    strategy.setup(ctx)
    teleop = ctx.hardware.teleop
    control = DaggerControl(strategy._events, ctx.data.dataset, teleop)
    emit('ready', mode='dagger', repo_id=ctx.data.dataset.repo_id,
         root=str(ctx.data.dataset.root),
         episodes=ctx.data.dataset.num_episodes, task=cfg.task)
    quit_status = threading.Event()

    def report():
        while not quit_status.wait(0.5):
            control.watch_leader()
            follow_up()
            _, sends_hz, inference_ms = meter.rates()
            emit('status', mode='dagger', control_hz=round(sends_hz, 1),
                 inference_ms=None if inference_ms is None else round(inference_ms, 1),
                 **control.status())

    def serve():
        """Commands while a run goes on (the main thread is in it)."""
        while control.running:
            follow_up()
            try:
                command = commands.get(timeout=0.1)
            except queue.Empty:
                continue
            if command.get('cmd') == 'close':
                control.handle({'cmd': 'stop'})
                commands.put(command)   # for the main loop, after the run
                return
            if command.get('cmd') == 'start':
                emit('ack', cmd='start', ok=False, error='ALREADY_RUNNING')
                continue
            ok, error = control.handle(command)
            emit('ack', cmd=command.get('cmd'), ok=ok, error=error,
                 phase=control.phase())

    def follow_up():
        with follow_lock:
            done = control.follow_up()
        if done is not None:
            emit('ack', **done)

    follow_lock = threading.Lock()
    threading.Thread(target=report, daemon=True).start()
    try:
        while True:
            command = commands.get()
            name = command.get('cmd')
            if name == 'close':
                emit('ack', cmd='close', ok=True, error='')
                break
            if name != 'start':
                ok, error = control.handle(command)
                emit('ack', cmd=name, ok=ok, error=error, phase=control.phase())
                continue
            try:    # the last run finalized it
                ctx.data.dataset = reopen_dataset(cfg, ctx.hardware.robot_wrapper.inner,
                                                  ctx.data.dataset)
            except Exception as exc:    # noqa: BLE001 - the page shows it
                logger.exception('Reopening the dataset failed')
                emit('ack', cmd='start', ok=False, error=f'DATASET: {exc}')
                continue
            if ctx.data.dataset is not control.dataset:
                control.attach(ctx.data.dataset)
            strategy._events.stop_recording.clear()
            control.discard_next = False
            control.running = True
            emit('ack', cmd='start', ok=True, error='', phase='AUTONOMOUS')
            server = threading.Thread(target=serve, daemon=True)
            server.start()
            try:
                strategy.run(ctx)
            finally:
                control.running = False
                server.join(1.0)
                if teleop is not None and hasattr(teleop, 'disable_torque'):
                    teleop.disable_torque()
                emit('returning')
                strategy.return_to_initial_position(ctx.hardware)
                emit('run_done', episodes=ctx.data.dataset.num_episodes)
    finally:
        quit_status.set()
        strategy.teardown(ctx)  # finalize the dataset, arms back, torque off


# ---- main --------------------------------------------------------------------

def main() -> None:
    from lerobot.configs import parser
    from lerobot.utils.import_utils import register_third_party_plugins
    from lerobot.utils.utils import init_logging

    from commands import mixed_so  # noqa: F401  (mixed_so_follower)
    from commands import remote_leader  # noqa: F401  (remote_so_leader)

    init_logging()
    register_third_party_plugins()
    try:
        mode, argv = split_mode(sys.argv[1:])
    except ValueError as exc:
        emit('failed', error=str(exc))
        sys.exit(2)
    commands = queue.Queue()
    threading.Thread(target=read_commands, args=(sys.stdin, commands),
                     daemon=True).start()
    emit('loading', mode=mode)
    code = 0

    copy = None
    if mode == 'record':
        from lerobot.scripts.lerobot_record import RecordConfig as Config
        run = run_record
    else:
        from lerobot.rollout import RolloutConfig as Config
        run = run_dagger
        from commands.policy_worker import sanitized_policy_path
        argv, copy = sanitized_policy_path(argv)

    def entry(cfg):
        run(cfg, commands)

    entry.__annotations__ = {'cfg': Config}
    sys.argv = [sys.argv[0], *argv]
    try:
        parser.wrap()(entry)()
    except Exception as exc:    # noqa: BLE001 - reported to arm_station
        logger.exception('Data worker failed')
        emit('failed', error=f'{type(exc).__name__}: {exc}')
        code = 1
    finally:
        if copy:
            import shutil
            shutil.rmtree(copy, ignore_errors=True)
    emit('closed', failed=bool(code))
    sys.exit(code)


if __name__ == '__main__':
    main()
