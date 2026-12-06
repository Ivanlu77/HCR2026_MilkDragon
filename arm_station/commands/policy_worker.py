"""Keep the policies loaded and run one of them on both arms on request.

Run with the LeRobot Python, from the folder that holds ``commands/``,
with the same options as ``mixed_rollout`` (arm_station builds them)::

    python -m commands.policy_worker --strategy.type=base \
        --robot.type=mixed_so_follower ... --policy.path=<pretrained_model>

At start it loads the policy onto the GPU, connects both arms (torque
on: they hold where they are) and remembers that pose: every run ends
there. ``ARM_STATION_MODELS`` (JSON ``[{"name": ..., "path": ...}]``)
names more checkpoints of the same kind (ACT, the same cameras, joints
and state) to load next to it; ``ARM_STATION_MODEL`` is the name of the
one of ``--policy.path``. An entry with ``"same_as": <name>`` loads
nothing: it is another name for that loaded model (the tasks of one ACT
Multi checkpoint, told apart by their task sentence). Each gets its own policy, processors and
inference engine on the same arms and cameras, all on the GPU from the
start, so a run of any of them starts at once. A checkpoint that does
not match is left out (``skipped`` in the ``loaded`` event).

Then it waits for commands, one JSON object per line on stdin:

``{"cmd": "start", "model": "table", "task": "...", "duration_s": 60}``
    Run a policy (one *segment*) for ``duration_s`` seconds (0: until
    stopped). ``model`` picks one of the loaded ones (default: the one
    that ran last). ``task`` is the sentence a language policy is given.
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
20-action chunks with aligned overlap blending. TensorRT SmolVLA uses the
same position alignment with a 40-action prediction window and no RTC guidance.
ACT Multi runs synchronously instead, a whole 100-step chunk per prediction
as on the act-infer branch, and ends a run early once its task is done
(``commands/act_multi_done.py``; ``run_done`` then says ``end: task_done``,
else ``end: duration``; ``done_check`` reports each 5 Hz check).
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
from commands import act_multi_support
from commands.act_async import configure_chunk_blending
from commands.mixed_rollout import (
    _enable_normalized_state_clamp,
    _find_nonfinite_values,
    _jsonable,
)

logger = logging.getLogger(__name__)
# Policy types run as ACT (state clamp, ACT worker settings). Plain ACT:
# async chunks with aligned overlap blending; ACT Multi: synchronous.
ACT_TYPES = frozenset({'act', act_multi_support.TYPE})
_emit_lock = threading.Lock()
temp_dirs: list[str] = []      # sanitized checkpoint copies, removed at exit
# SmolVLA: state joints whose training std is below this (joint units) are
# fed the training mean. The table data never moves the left arm (std
# 0.00-0.52), so any live offset of it saturated the normalized state to +-3
# and pulled the right arm off the vial. Idle joints of the four tasks have
# std <= 1.45, moving ones >= 3.19.
SMOLVLA_PIN_STATE_STD = 2.0


class ObservationDump:
    """
    Debugging aid: save what the policy sees.

    With ``ARM_STATION_OBS_DUMP=<dir>``, every ``ARM_STATION_OBS_DUMP_EVERY``
    observations (default 30, about 1 s) the camera pictures go to
    ``<dir>/<time>_<model>_<camera>.jpg`` and the joints to ``..._state.json``.
    A background thread writes them; a full queue drops pictures instead of
    slowing the control loop.
    """

    def __init__(self, root, every):
        import queue
        self.root = root
        self.every = max(1, int(every))
        self.count = 0
        self.queue = queue.Queue(maxsize=4)
        os.makedirs(root, exist_ok=True)
        threading.Thread(target=self._run, name='ObservationDump', daemon=True).start()

    @classmethod
    def from_env(cls):
        root = os.environ.get('ARM_STATION_OBS_DUMP')
        if not root:
            return None
        return cls(os.path.expanduser(root), os.environ.get('ARM_STATION_OBS_DUMP_EVERY', '30'))

    def offer(self, observation, model):
        self.count += 1
        if self.count % self.every:
            return
        import numpy as np
        pictures = {key: np.asarray(value).copy() for key, value in observation.items()
                    if getattr(value, 'ndim', 0) == 3}
        state = {key: float(value) for key, value in observation.items() if key.endswith('.pos')}
        try:
            self.queue.put_nowait((time.time(), model or 'model', pictures, state))
        except Exception:
            pass

    def _run(self):
        import cv2
        while True:
            stamp, model, pictures, state = self.queue.get()
            base = os.path.join(self.root, f'{stamp:.3f}_{model}')
            for name, picture in pictures.items():
                # LeRobot cameras give RGB; OpenCV writes BGR.
                cv2.imwrite(f'{base}_{name}.jpg', picture[..., ::-1])
            with open(f'{base}_state.json', 'w') as f:
                json.dump(state, f)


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
        self.latest_observation = {}
        self.active_model = ''
        self.debug_sends = 0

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
        if getattr(policy, 'backend', '') != 'tensorrt' and torch.cuda.is_available():
            torch.cuda.synchronize()
        meter.call((time.perf_counter() - start) * 1000.0)
        if getattr(policy, 'backend', '') == 'tensorrt':
            emit('prediction', model_task=policy.trt_task, rtc=getattr(policy, 'last_rtc', {}),
                 normalized_first=_jsonable(result[0, 0]), normalized_last=_jsonable(result[0, -1]))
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

def install_hooks(rollout_context, meter, watches=None):
    """
    Wrap LeRobot's engine factory: state clamp, finite actions, metering.

    Each ACT Multi engine gets a done check, in ``watches`` by id(engine).
    """
    original = rollout_context.create_inference_engine

    def create(*args, **kwargs):
        policy = kwargs.get('policy')
        preprocessor = kwargs.get('preprocessor')
        config = getattr(policy, 'config', None)
        if (config is not None and preprocessor is not None
                and getattr(config, 'type', None) in ACT_TYPES | {'smolvla'}):
            _enable_normalized_state_clamp(
                preprocessor, limit=3.0, model_path=str(
                    getattr(config, 'pretrained_path', '<unknown>')),
                pin_below_std=(SMOLVLA_PIN_STATE_STD
                               if config.type == 'smolvla' else None))
        engine = original(*args, **kwargs)
        robot = kwargs.get('robot_wrapper')
        if getattr(config, 'type', None) == act_multi_support.TYPE:
            from lerobot.inference.sync import SyncInferenceEngine
            if not isinstance(engine, SyncInferenceEngine) or robot is None:
                raise ValueError('ACT Multi runs with synchronous inference')
            if watches is not None:
                watches[id(engine)] = make_done_watch(policy, engine, kwargs)
        elif getattr(config, 'type', None) in ACT_TYPES:
            from lerobot.inference.rtc import RTCInferenceEngine
            if not isinstance(engine, RTCInferenceEngine) or robot is None:
                raise ValueError('ACT requires local asynchronous chunk inference')
            configure_chunk_blending(engine, robot)
        elif getattr(policy, 'backend', '') == 'tensorrt':
            from lerobot.inference.rtc import RTCInferenceEngine
            if not isinstance(engine, RTCInferenceEngine) or robot is None:
                raise ValueError('TensorRT SmolVLA requires local asynchronous chunk inference')
            if not engine._rtc_config.enabled:
                configure_chunk_blending(engine, robot, chunk_steps=config.chunk_size)
        if robot is not None and not getattr(robot, '_mlkdrg_checked', False):
            # One robot for every engine: check and meter its actions once.
            robot._mlkdrg_checked = True
            send = robot.send_action
            observe = robot.get_observation

            dump = ObservationDump.from_env()

            def observed(*args, **kwargs):
                observation = observe(*args, **kwargs)
                meter.latest_observation = _jsonable({key: value for key, value in observation.items()
                                                     if key.endswith('.pos')})
                if dump is not None:
                    dump.offer(observation, meter.active_model)
                return observation

            robot.get_observation = observed

            def checked_send(action):
                invalid = _find_nonfinite_values(action)
                if invalid:
                    if robot.supports_hold:
                        robot.hold()
                    raise ValueError('Refusing a non-finite policy action: '
                                     + ', '.join(invalid))
                meter.send()
                meter.debug_sends += 1
                if meter.debug_sends % 3 == 0:
                    emit('action_debug', model=meter.active_model,
                         observed=meter.latest_observation, commanded=_jsonable(action))
                return send(action)

            robot.send_action = checked_send
        return engine

    rollout_context.create_inference_engine = create


def make_done_watch(policy, engine, kwargs):
    """The done check of an ACT Multi engine, or None without one."""
    from commands.act_multi_completion import CompletionConfig
    from commands.act_multi_done import DoneWatch
    segment = kwargs.get('shutdown_event')   # the run's own stop (a LinkedEvent)
    try:
        threshold = float(os.environ.get('ARM_STATION_ACT_MULTI_DONE_THRESHOLD') or 0.6)
        return DoneWatch(
            policy, engine, kwargs['ordered_action_keys'],
            kwargs['dataset_features']['observation.state']['names'],
            config=CompletionConfig(threshold=threshold),
            stop_run=segment.set,
            report=lambda **fields: emit('done_check', **_jsonable(fields)))
    except (KeyError, ValueError, AttributeError) as exc:
        logger.warning('No done check for %s: %s',
                       getattr(policy.config, 'pretrained_path', 'ACT Multi'), exc)
        return None


def warm_up_policy(policy, meter):
    """
    Warm up a synchronous policy with made-up inputs (its engine predicts
    only inside a run). Returns the time it took, or None.
    """
    import torch
    started = time.monotonic()
    try:
        config = policy.config
        device = next(policy.parameters()).device
        batch = {key: torch.rand(1, 3, 480, 640, device=device) for key in config.image_features}
        batch['observation.state'] = torch.zeros(1, config.robot_state_feature.shape[0], device=device)
        batch['task'] = [config.task_names[0]] if getattr(config, 'task_names', None) else ['']
        with torch.inference_mode():
            policy.predict_action_chunk(batch)
            if getattr(config, 'use_task_complete_head', False):
                policy.predict_task_completion(batch)
    except Exception:   # noqa: BLE001 - a warm-up is only an optimisation
        logger.exception('Warm-up failed')
        return None
    finally:
        policy.reset()
    return round(time.monotonic() - started, 2)


def sanitized_checkpoint(path: str) -> tuple[str, str | None]:
    """Return a checkpoint folder LeRobot can read, and a temp dir or None."""
    argv, copy = sanitized_policy_path([f'--policy.path={path}'])
    return argv[0].split('=', 1)[1], copy


def same_features(a, b) -> bool:
    """Whether two policy configs take and give the same features."""
    def table(features):
        return {name: (str(getattr(f, 'type', '')), tuple(getattr(f, 'shape', ())))
                for name, f in (features or {}).items()}
    return (table(a.input_features) == table(b.input_features)
            and table(a.output_features) == table(b.output_features)
            and list(getattr(a, 'action_feature_names', None) or [])
            == list(getattr(b, 'action_feature_names', None) or []))


def load_extra_model(cfg, ctx, path, meter):
    """
    Load one more checkpoint on the arms of ``ctx``; return its PolicyContext.

    The same steps as LeRobot's ``build_rollout_context`` for the policy
    part, with the hardware, features and inference settings of the first
    model. Raises ValueError when the checkpoint does not fit them.
    """
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.inference import validate_local_chunk_policy
    from lerobot.policies import make_pre_post_processors
    from lerobot.processor import bind_relative_anchor
    import lerobot.rollout.context as rollout_context

    first = cfg.policy
    config = PreTrainedConfig.from_pretrained(path)
    if config.type != first.type:
        raise ValueError(f'a {config.type} policy next to a {first.type} one')
    if not same_features(config, first):
        raise ValueError('other cameras, joints or state than the first model')
    config.pretrained_path = path
    config.device = cfg.device
    for name in ('n_action_steps',):        # the worker's settings for ACT
        if hasattr(first, name) and hasattr(config, name):
            setattr(config, name, getattr(first, name))
    if hasattr(config, 'compile_model'):
        config.compile_model = False
    policy = rollout_context._load_pretrained_policy(config)
    validate_local_chunk_policy(policy)
    rtc_config = getattr(cfg.inference, 'rtc', None)
    if rtc_config is not None and rtc_config.enabled:
        from lerobot.inference.rtc import supports_rtc_inference
        if not supports_rtc_inference(policy):
            raise ValueError('Selected policy does not support RTC guidance')
        policy.config.rtc_config = rtc_config
        policy.init_rtc_processor()
    policy = policy.to(cfg.device)
    policy.eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=config,
        pretrained_path=config.pretrained_path,
        pretrained_revision=config.pretrained_revision,
        dataset_stats=None,
        preprocessor_overrides={
            'device_processor': {'device': cfg.device},
            'rename_observations_processor': {'rename_map': cfg.rename_map},
        },
    )
    bind_relative_anchor(policy, preprocessor)
    # Through the hooked factory: state clamp, ACT chunk blending.
    engine = rollout_context.create_inference_engine(
        cfg.inference,
        policy=policy,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        robot_wrapper=ctx.hardware.robot_wrapper,
        dataset_features=ctx.data.dataset_features,
        ordered_action_keys=ctx.data.ordered_action_keys,
        task=cfg.task,
        fps=cfg.fps,
        device=cfg.device,
        use_torch_compile=False,
        compile_warmup_inferences=cfg.compile_warmup_inferences,
        shutdown_event=ctx.runtime.shutdown_event,
    )
    time_policy_calls(policy, meter)
    return rollout_context.PolicyContext(
        policy=policy, preprocessor=preprocessor,
        postprocessor=postprocessor, inference=engine)


def unique(contexts):
    """The distinct PolicyContexts of ``contexts`` (names share one)."""
    seen = {}
    for policy_context in contexts.values():
        seen.setdefault(id(policy_context), policy_context)
    return list(seen.values())


def warm_up(ctx, engine, meter, timeout_s=10.0):
    """
    Let ``engine`` predict one chunk from a real observation, then forget it.

    The first CUDA call of a model is slow (about 1 s); after this a run
    starts with a usual one. Nothing is sent to the arms: only the control
    loop of a run sends actions. Returns the time it took, or None.
    """
    calls = len(meter.calls)
    started = time.monotonic()
    try:
        engine.reset()
        engine.resume()
        obs = ctx.hardware.robot_wrapper.get_observation()
        engine.notify_observation(ctx.processors.robot_observation_processor(obs))
        while len(meter.calls) == calls and time.monotonic() - started < timeout_s:
            time.sleep(0.02)
    except Exception:   # noqa: BLE001 - a warm-up is only an optimisation
        logger.exception('Warm-up failed')
    finally:
        engine.pause()
        engine.reset()
    return (round(time.monotonic() - started, 2)
            if len(meter.calls) > calls else None)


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
            model = str(command.get('model') or state['model'])
            if model not in state['models']:
                emit('ack', cmd=name, ok=False, error='UNKNOWN_MODEL',
                     model=model)
                continue
            if model != state['model']:
                if controller.running or state['returning']:
                    emit('ack', cmd=name, ok=False, error='ALREADY_RUNNING')
                    continue
                try:
                    state['select'](model)
                except Exception as exc:
                    logger.exception('Cannot select model %s', model)
                    emit('ack', cmd=name, ok=False, error=f'BACKEND_SWITCH_FAILED: {exc}', model=model)
                    continue
            duration = max(float(command.get('duration_s') or 0.0), 0.0)
            task = str(command.get('task') or '')
            ctx.runtime.cfg.duration = duration
            if task and task != controller.task:
                controller.set_task(task)
            ok = controller.start()
            if ok:
                state['duration_s'] = duration
                state['task'] = controller.task
            emit('ack', cmd=name, ok=ok, model=state['model'],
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
    from commands.orphan import exit_if_stuck
    exit_if_stuck()
    controller.stop()     # end of stdin: arm_station has gone


def setup_smolvla_tensorrt(cfg, rollout_context):
    """
    Make a SmolVLA config run on the shared TensorRT runtime, as deployed.

    With ``ARM_STATION_SMOLVLA_BACKEND=tensorrt`` and a SmolVLA policy:
    CPU processors, guided RTC over whole chunks (horizon and queue
    threshold from ``ARM_STATION_SMOLVLA_RTC_*``), the engine precision
    profile from ``ARM_STATION_SMOLVLA_TRT_PRECISION``, the checkpoint's camera
    renaming, and LeRobot's policy loader replaced so that the policy runs
    on TensorRT. Call before ``build_rollout_context``. Returns the runtime
    owner (close it when done), or None for any other policy or backend.
    Used by the policy worker and by the data worker's DAgger.
    """
    backend = os.environ.get('ARM_STATION_SMOLVLA_BACKEND', 'torch')
    if backend not in ('torch', 'tensorrt'):
        raise ValueError(f'Unknown SmolVLA backend: {backend}')
    if cfg.policy.type != 'smolvla' or backend != 'tensorrt':
        return None
    from commands.smolvla_trt import install_loader, saved_camera_map
    from lerobot.inference.factory import RTCInferenceConfig
    from lerobot.policies.rtc.configuration_rtc import RTCConfig
    cfg.device = 'cpu'  # CPU processors, TensorRT owns CUDA model execution.
    import torch
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    cfg.use_torch_compile = False
    if not isinstance(cfg.inference, RTCInferenceConfig):
        cfg.inference = RTCInferenceConfig(rtc=RTCConfig(enabled=True), queue_threshold=20)
    cfg.inference.rtc.enabled = True
    cfg.inference.rtc.mode = 'guided'
    cfg.inference.rtc.execution_horizon = int(os.environ.get('ARM_STATION_SMOLVLA_RTC_HORIZON', '20'))
    cfg.inference.queue_threshold = int(os.environ.get('ARM_STATION_SMOLVLA_RTC_QUEUE_THRESHOLD', '20'))
    if not 0 < cfg.inference.rtc.execution_horizon < cfg.policy.chunk_size:
        raise ValueError('RTC horizon must be positive and shorter than the prediction chunk')
    if not 0 < cfg.inference.queue_threshold < cfg.policy.chunk_size:
        raise ValueError('RTC queue threshold must be positive and shorter than the prediction chunk')
    cfg.policy.rtc_config = None
    cfg.policy.n_action_steps = cfg.policy.chunk_size
    cfg.rename_map = {**saved_camera_map(cfg.policy), **cfg.rename_map}
    root = os.environ.get('ARM_STATION_SMOLVLA_TRT_ROOT', '~/HCR_ws/deployment/smolvla')
    precision = os.environ.get('ARM_STATION_SMOLVLA_TRT_PRECISION', 'fp32')
    owner, _ = install_loader(rollout_context, root, precision)
    return owner


def run(cfg) -> int:
    """Own the shared TensorRT runtime for the entire worker lifetime."""
    import lerobot.rollout.context as rollout_context
    original_loader = rollout_context._load_pretrained_policy
    original_factory = rollout_context.create_inference_engine
    owner = None
    try:
        owner = setup_smolvla_tensorrt(cfg, rollout_context)
        return _run(cfg, owner)
    finally:
        rollout_context._load_pretrained_policy = original_loader
        rollout_context.create_inference_engine = original_factory
        if owner is not None:
            owner.close()


def _run(cfg, trt_owner=None) -> int:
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
    watches = {}                    # id(engine) -> DoneWatch (ACT Multi)
    install_hooks(rollout_context, meter, watches)
    ctx = build_rollout_context(cfg, LinkedEvent(signals.shutdown_event))
    time_policy_calls(ctx.policy.policy, meter)
    first = os.environ.get('ARM_STATION_MODEL') or 'model'
    meter.active_model = first
    contexts = {first: ctx.policy}
    skipped = {}
    for entry in json.loads(os.environ.get('ARM_STATION_MODELS') or '[]'):
        name, path = str(entry['name']), os.path.expanduser(str(entry['path']))
        if name in contexts:
            continue
        same_as = entry.get('same_as')
        if same_as:
            if same_as in contexts:
                contexts[name] = contexts[same_as]
                logger.info('The %s model is %s (one checkpoint)', name, same_as)
            else:
                skipped[name] = f'{same_as} is not loaded'
            continue
        local, copy = sanitized_checkpoint(path)
        if copy:
            temp_dirs.append(copy)
        try:
            contexts[name] = load_extra_model(cfg, ctx, local, meter)
            logger.info('Loaded the %s model too (%s)', name, path)
        except Exception as exc:    # noqa: BLE001 - reported, the rest run
            logger.exception('The %s model is left out', name)
            skipped[name] = f'{type(exc).__name__}: {exc}'
    strategy = create_strategy(cfg.strategy)
    strategy.setup(ctx)             # starts the first model's engine
    for policy_context in unique(contexts):
        if policy_context is not ctx.policy:
            policy_context.inference.start()
    state = {'running_since': None, 'duration_s': 0.0, 'task': cfg.task,
             'model': first, 'models': list(contexts), 'returning': False}

    def gpu_mb():
        if trt_owner is not None:
            return trt_owner.memory_stats()['gpu_device_used_mb']
        return (torch.cuda.memory_allocated() / 2**20
                if torch.cuda.is_available() else 0.0)

    def on_event(event, payload=None):
        watch = watches.get(id(ctx.policy.inference))
        if event is RolloutEvent.SEGMENT_STARTED:
            if watch is not None:
                watch.begin(ctx.policy.inference.task)
            state['running_since'] = time.monotonic()
            emit('running', task=state['task'], model=state['model'],
                 duration_s=state['duration_s'])
        elif event is RolloutEvent.SEGMENT_ENDED:
            state['running_since'] = None
            done = watch is not None and watch.done
            if watch is not None:
                watch.end()
            emit('run_done', end='task_done' if done else 'duration')
            controller.reset()          # back to the pose of the load
        elif event is RolloutEvent.RESET_STARTED:
            if watch is not None:
                watch.end()
            state['running_since'] = None
            state['returning'] = True
            emit('returning')
        elif event in (RolloutEvent.RESET_DONE, RolloutEvent.RESET_SKIPPED,
                       RolloutEvent.RESET_FAILED):
            state['returning'] = False
            emit('ready', at_start_pose=event is RolloutEvent.RESET_DONE)
        elif event in (RolloutEvent.ENGINE_FAILED,
                       RolloutEvent.STRATEGY_FAILED):
            state['running_since'] = None
            emit('failed', error=event.value,
                 traceback=controller.failure_traceback or '')

    controller = RolloutController(strategy, ctx, on_event=on_event)

    def select(name):
        """Make ``name`` the model the next run uses (none is running)."""
        chosen = contexts[name]
        if hasattr(chosen.policy, 'activate'):
            chosen.policy.activate()
        ctx.policy = chosen
        strategy._engine = chosen.inference
        controller._initial_task = chosen.inference.task
        chosen.inference.set_answer_observer(controller._on_query_answer)
        state['model'] = name
        meter.active_model = name
        logger.info('Model %s selected', name)

    state['select'] = select
    warm, warmed = {}, set()        # once per checkpoint, not per name
    for name, policy_context in contexts.items():
        if id(policy_context) not in warmed:
            warmed.add(id(policy_context))
            warm[name] = (warm_up_policy(policy_context.policy, meter)
                          if id(policy_context.inference) in watches
                          or getattr(policy_context.policy.config, 'type', '') == act_multi_support.TYPE
                          else warm_up(ctx, policy_context.inference, meter))
    if hasattr(ctx.policy.policy, 'activate'):
        ctx.policy.policy.activate()
    position = ctx.hardware.initial_position or {}
    emit('loaded', load_s=round(time.monotonic() - started, 2),
         inference_backend='tensorrt' if trt_owner is not None else 'torch',
         rtc_guidance=bool(getattr(getattr(cfg.inference, 'rtc', None), 'enabled', False)),
         policy_type=cfg.policy.type, gpu_mb=round(gpu_mb(), 1),
         models=list(contexts), model=first, skipped=skipped, warm_up_s=warm,
         chunk_merge={name: getattr(getattr(policy_context.inference,
                                            '_runtime', None),
                                    'chunk_merge', None)
                      for name, policy_context in contexts.items()},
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
                 inference_backend='tensorrt' if trt_owner is not None else 'torch',
                 **(trt_owner.memory_stats() if trt_owner is not None else {}),
                 gpu_reserved_mb=round(torch.cuda.memory_reserved() / 2**20
                                       if torch.cuda.is_available() else 0, 1),
                 rss_mb=round(rss, 1), cpu_percent=round(cpu, 1),
                 inference_ms=None if last_ms is None else round(last_ms, 1),
                 inference_hz=round(calls_hz, 2),
                 control_hz=round(sends_hz, 1),
                 running=controller.running, model=state['model'],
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
        for policy_context in unique(contexts):
            if policy_context.inference is not strategy._engine:
                policy_context.inference.stop()
        for watch in watches.values():
            if watch is not None:
                watch.close()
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
    act_multi_support.register()    # before the checkpoint's type is read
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
        for path in [copy, *temp_dirs]:
            if path:
                shutil.rmtree(path, ignore_errors=True)
    sys.exit(code)


if __name__ == '__main__':
    main()
