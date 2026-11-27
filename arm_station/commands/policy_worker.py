"""Keep one policy loaded and run it on both arms on request.

Run with the LeRobot Python, from the folder that holds ``commands/``,
with the same options as ``mixed_rollout`` (arm_station builds them)::

    python -m commands.policy_worker --strategy.type=base \
        --robot.type=mixed_so_follower ... --policy.path=<pretrained_model>

At start it loads the policy onto the GPU, connects both arms (torque
on: they hold where they are) and remembers that pose: every run ends
there. Then it waits for commands, one JSON object per line on stdin:

``{"cmd": "start", "task": "...", "duration_s": 60}``
    Run the policy (one *segment*) for ``duration_s`` seconds (0: until
    stopped). ``task`` is the sentence a language policy is given.
``{"cmd": "stop"}``
    End the run: the arms go back to the pose of the load and hold
    there. The policy stays loaded.
``{"cmd": "unload"}``
    Go back, let go of the arms (torque off), free the GPU and exit.

SIGINT does the same as ``unload``; SIGKILL leaves the servos holding
where they are (the hard stop). End of stdin (the station has gone)
unloads too.

It reports on stdout, one line each, ``@@ {"event": ...}``: ``loading``,
``loaded``, ``running``, ``run_done`` (the duration is up; it then goes
back by itself), ``returning``, ``ready``, ``failed``, ``unloading``,
``unloaded``, ``ack`` (the answer to a command) and ``stats`` once a
second (GPU and process memory, CPU, inference time and rates). Anything
else on stdout or stderr is LeRobot's log.

Built on LeRobot's ``RolloutController`` (``lerobot.rollout``), with the
safety hooks of ``mixed_rollout``: the state clamp to the checkpoint's
range and no non-finite action ever sent. ACT uses local asynchronous
20-action chunks with aligned overlap blending.
"""

from __future__ import annotations

import collections
import dataclasses
import json
import logging
import os
import shutil
import sys
import tempfile
import threading
import time

from commands import mixed_so  # noqa: F401  (registers mixed_so_follower)
from commands.act_async import configure_chunk_blending
from commands.mixed_rollout import (
    _enable_normalized_state_clamp,
    _find_nonfinite_values,
)

logger = logging.getLogger(__name__)
_emit_lock = threading.Lock()


def emit(event: str, **fields) -> None:
    """Write one event line for arm_station."""
    line = '@@ ' + json.dumps({'event': event, 'time': time.time(), **fields},
                              default=str)
    with _emit_lock:
        sys.stdout.write(line + '\n')
        sys.stdout.flush()


# ---- the checkpoint's config -------------------------------------------

def sanitized_policy_path(argv: list[str]) -> tuple[list[str], str | None]:
    """
    Return argv with a ``--policy.path`` LeRobot can read, and a temp dir.

    A checkpoint trained with a modified LeRobot may carry config fields
    this LeRobot does not know (training-only loss settings). They are
    left out of a copy (the other files are linked); the checkpoint
    itself is not changed. The temp dir is None when nothing was removed.
    """
    from lerobot.configs.policies import PreTrainedConfig
    import lerobot.policies  # noqa: F401  (registers the policy configs)

    index = next((i for i, a in enumerate(argv)
                  if a.startswith('--policy.path=')), None)
    if index is None:
        return argv, None
    path = os.path.expanduser(argv[index].split('=', 1)[1])
    try:
        with open(os.path.join(path, 'config.json'), encoding='utf-8') as f:
            config = json.load(f)
        kind = PreTrainedConfig.get_choice_class(config['type'])
    except (OSError, ValueError, KeyError):
        return argv, None
    known = {f.name for f in dataclasses.fields(kind)} | {'type'}
    extra = sorted(set(config) - known)
    if not extra:
        return argv, None
    copy = tempfile.mkdtemp(prefix='policy_worker_')
    for name in os.listdir(path):
        if name != 'config.json':
            os.symlink(os.path.join(path, name), os.path.join(copy, name))
    with open(os.path.join(copy, 'config.json'), 'w', encoding='utf-8') as f:
        json.dump({k: v for k, v in config.items() if k not in extra}, f,
                  indent=2)
    logger.warning('Checkpoint config fields this LeRobot does not know, '
                   'left out: %s', ', '.join(extra))
    argv = list(argv)
    argv[index] = f'--policy.path={copy}'
    return argv, copy


# ---- measurements --------------------------------------------------------

class Meter:
    """Policy calls and actions sent, for their latency and rates."""

    def __init__(self):
        self.lock = threading.Lock()
        self.calls = collections.deque(maxlen=200)    # (end time, ms)
        self.sends = collections.deque(maxlen=400)    # time
        self.last_ms = None

    def call(self, ms):
        with self.lock:
            self.calls.append((time.monotonic(), ms))
            self.last_ms = ms

    def send(self):
        with self.lock:
            self.sends.append(time.monotonic())

    def rates(self, window=2.0):
        now = time.monotonic()
        with self.lock:
            calls = sum(1 for t, _ in self.calls if now - t <= window)
            sends = sum(1 for t in self.sends if now - t <= window)
            return calls / window, sends / window, self.last_ms


def time_policy_calls(policy, meter):
    """Time every chunk the policy predicts (ACT's select_action calls it)."""
    import torch
    original = policy.predict_action_chunk

    def timed(*args, **kwargs):
        start = time.perf_counter()
        result = original(*args, **kwargs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        meter.call((time.perf_counter() - start) * 1000.0)
        return result

    policy.predict_action_chunk = timed


def process_stats():
    """Return a function giving (rss MB, CPU % of one core) since last call."""
    try:
        import psutil
        process = psutil.Process()
        process.cpu_percent(None)
        return lambda: (process.memory_info().rss / 2**20,
                        process.cpu_percent(None))
    except ImportError:
        last = [time.monotonic(), sum(os.times()[:2])]

        def fallback():
            now, cpu = time.monotonic(), sum(os.times()[:2])
            percent = 100.0 * (cpu - last[1]) / max(now - last[0], 1e-6)
            last[:] = [now, cpu]
            with open('/proc/self/statm', encoding='ascii') as f:
                rss = int(f.read().split()[1]) * os.sysconf('SC_PAGE_SIZE')
            return rss / 2**20, percent
        return fallback


# ---- the worker ------------------------------------------------------------

def install_hooks(rollout_context, meter):
    """Wrap LeRobot's engine factory: state clamp, finite actions, metering."""
    original = rollout_context.create_inference_engine

    def create(*args, **kwargs):
        policy = kwargs.get('policy')
        preprocessor = kwargs.get('preprocessor')
        config = getattr(policy, 'config', None)
        if (config is not None and preprocessor is not None
                and getattr(config, 'type', None) in {'act', 'smolvla'}):
            _enable_normalized_state_clamp(
                preprocessor, limit=3.0, model_path=str(
                    getattr(config, 'pretrained_path', '<unknown>')))
        engine = original(*args, **kwargs)
        robot = kwargs.get('robot_wrapper')
        if getattr(config, 'type', None) == 'act':
            from lerobot.inference.rtc import RTCInferenceEngine
            if not isinstance(engine, RTCInferenceEngine) or robot is None:
                raise ValueError('ACT requires local asynchronous chunk inference')
            configure_chunk_blending(engine, robot)
        if robot is not None:
            send = robot.send_action

            def checked_send(action):
                invalid = _find_nonfinite_values(action)
                if invalid:
                    if robot.supports_hold:
                        robot.hold()
                    raise ValueError('Refusing a non-finite policy action: '
                                     + ', '.join(invalid))
                meter.send()
                return send(action)

            robot.send_action = checked_send
        return engine

    rollout_context.create_inference_engine = create


def serve_commands(controller, ctx, state):
    """Read JSON commands from stdin until it closes."""
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            command = json.loads(line)
            name = command['cmd']
        except (ValueError, KeyError, TypeError):
            emit('ack', cmd='?', ok=False, error='BAD_COMMAND', line=line)
            continue
        if name == 'start':
            duration = max(float(command.get('duration_s') or 0.0), 0.0)
            task = str(command.get('task') or '')
            ctx.runtime.cfg.duration = duration
            if task and task != controller.task:
                controller.set_task(task)
            ok = controller.start()
            if ok:
                state['duration_s'] = duration
                state['task'] = controller.task
            emit('ack', cmd=name, ok=ok,
                 error='' if ok else ('ALREADY_RUNNING' if controller.running
                                      else 'NOT_STARTABLE'))
        elif name == 'stop':
            controller.reset()
            emit('ack', cmd=name, ok=True, error='')
        elif name == 'unload':
            controller.stop()
            emit('ack', cmd=name, ok=True, error='')
            return
        else:
            emit('ack', cmd=name, ok=False, error='UNKNOWN_COMMAND')
    controller.stop()     # end of stdin: arm_station has gone


def run(cfg) -> int:
    """Load, serve commands, unload. Returns the exit code."""
    import torch
    from lerobot.rollout import (
        build_rollout_context, create_strategy, LinkedEvent,
        RolloutController,
    )
    from lerobot.rollout.controller import RolloutEvent
    import lerobot.rollout.context as rollout_context
    from lerobot.utils.process import ProcessSignalHandler

    started = time.monotonic()
    emit('loading', policy=str(cfg.policy.pretrained_path),
         policy_type=cfg.policy.type, device=str(cfg.device))
    signals = ProcessSignalHandler(use_threads=True, display_pid=False)
    meter = Meter()
    install_hooks(rollout_context, meter)
    ctx = build_rollout_context(cfg, LinkedEvent(signals.shutdown_event))
    time_policy_calls(ctx.policy.policy, meter)
    strategy = create_strategy(cfg.strategy)
    strategy.setup(ctx)
    state = {'running_since': None, 'duration_s': 0.0, 'task': cfg.task}

    def gpu_mb():
        return (torch.cuda.memory_allocated() / 2**20
                if torch.cuda.is_available() else 0.0)

    def on_event(event, payload=None):
        if event is RolloutEvent.SEGMENT_STARTED:
            state['running_since'] = time.monotonic()
            emit('running', task=state['task'],
                 duration_s=state['duration_s'])
        elif event is RolloutEvent.SEGMENT_ENDED:
            state['running_since'] = None
            emit('run_done')
            controller.reset()          # back to the pose of the load
        elif event is RolloutEvent.RESET_STARTED:
            state['running_since'] = None
            emit('returning')
        elif event in (RolloutEvent.RESET_DONE, RolloutEvent.RESET_SKIPPED,
                       RolloutEvent.RESET_FAILED):
            emit('ready', at_start_pose=event is RolloutEvent.RESET_DONE)
        elif event in (RolloutEvent.ENGINE_FAILED,
                       RolloutEvent.STRATEGY_FAILED):
            state['running_since'] = None
            emit('failed', error=event.value,
                 traceback=controller.failure_traceback or '')

    controller = RolloutController(strategy, ctx, on_event=on_event)
    position = ctx.hardware.initial_position or {}
    emit('loaded', load_s=round(time.monotonic() - started, 2),
         policy_type=cfg.policy.type, gpu_mb=round(gpu_mb(), 1),
         start_pose={k: round(float(v), 2) for k, v in position.items()})
    emit('ready', at_start_pose=True)

    stats = process_stats()
    quit_stats = threading.Event()

    def report():
        while not quit_stats.wait(1.0):
            rss, cpu = stats()
            calls_hz, sends_hz, last_ms = meter.rates()
            since = state['running_since']
            emit('stats', gpu_mb=round(gpu_mb(), 1),
                 gpu_reserved_mb=round(torch.cuda.memory_reserved() / 2**20
                                       if torch.cuda.is_available() else 0, 1),
                 rss_mb=round(rss, 1), cpu_percent=round(cpu, 1),
                 inference_ms=None if last_ms is None else round(last_ms, 1),
                 inference_hz=round(calls_hz, 2),
                 control_hz=round(sends_hz, 1),
                 running=controller.running,
                 elapsed_s=None if since is None
                 else round(time.monotonic() - since, 1))

    threading.Thread(target=report, daemon=True).start()
    threading.Thread(target=serve_commands, args=(controller, ctx, state),
                     daemon=True).start()
    try:
        controller.serve()
    finally:
        quit_stats.set()
        emit('unloading')
        strategy.teardown(ctx)     # back to the pose of the load, torque off
    failed = controller.failed
    emit('unloaded', failed=failed,
         traceback=(controller.failure_traceback or '') if failed else '')
    return 1 if failed else 0


def main() -> None:
    from lerobot.configs import parser
    from lerobot.rollout import RolloutConfig
    from lerobot.utils.import_utils import register_third_party_plugins
    from lerobot.utils.utils import init_logging

    init_logging()
    register_third_party_plugins()
    argv, copy = sanitized_policy_path(list(sys.argv))
    sys.argv = argv
    code = 1

    def entry(cfg):
        nonlocal code
        code = run(cfg)

    # The parser reads the config class from the annotation, which must be
    # the class itself (this module's annotations are strings).
    entry.__annotations__ = {'cfg': RolloutConfig}
    entry = parser.wrap()(entry)

    try:
        entry()
    except Exception as exc:        # noqa: BLE001 - reported to arm_station
        logger.exception('Policy worker failed')
        emit('failed', error=f'{type(exc).__name__}: {exc}', traceback='')
        emit('unloaded', failed=True)
        code = 1
    finally:
        if copy:
            shutil.rmtree(copy, ignore_errors=True)
    sys.exit(code)


if __name__ == '__main__':
    main()
