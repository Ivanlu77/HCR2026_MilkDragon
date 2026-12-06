"""
The arm station's settings and the commands it runs. No ROS imports.

Everything machine-specific is in one YAML file
(``config/arm_station.yaml``): the two servo boards, the two wrist
cameras, the LeRobot Python, the models (checkpoints) by name, and which
model each arm operation of a task uses.

The station loads a model by its name (``models:``). A task asks for an
operation; ``policies:`` says which model that is. An older file without
``models:`` gives each operation its own checkpoint: the model is then
named after the operation.
"""

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re

import yaml

OPERATIONS = ('PICK_TO_TRAY', 'TURN_OFF_LIGHT', 'DROP_TRASH')
# Policy types the worker runs as ACT. act_multi: one checkpoint with an
# ACT expert per task, chosen by the exact task sentence; several models
# may name its folder, one per task (commands/act_multi_support.py).
ACT_TYPES = ('act', 'act_multi')
MULTI_TASK_TYPES = ('act_multi',)
SIDES = ('left', 'right')
JOINTS = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex',
          'wrist_roll', 'gripper')
# Where commands/ is: installed next to this package's share files.
COMMANDS_PARENT_ENV = 'ARM_STATION_COMMANDS_PARENT'


MODEL_NAME = re.compile(r'^[A-Za-z0-9_-]{1,40}$')


@dataclass
class Policy:
    """One model: its checkpoint, how long it runs, its default sentence."""

    path: str = ''
    duration_s: float = 60.0
    instruction: str = ''           # used when the goal brings none
    extra_args: list = field(default_factory=list)
    # TensorRT SmolVLA only: a key of TRT_PROFILES; '' = smolvla_trt_precision.
    precision: str = ''


# TensorRT SmolVLA precision profiles: each part's engines/<folder>.
# Keep equal to commands/smolvla_trt_runtime.PROFILES (a test checks).
# 'mixed' keeps prefill in FP32: its K/V cache is wrong in FP16.
TRT_PROFILES = {
    'fp32': {'vision': 'fp32', 'prefill': 'fp32', 'state': 'fp32', 'expert': 'fp32'},
    'mixed': {'vision': 'fp16', 'prefill': 'fp32', 'state': 'fp32', 'expert': 'fp16'},
}


def trt_engine_files(precision, task):
    """Return the engines (relative to engines/) one task needs."""
    folder = TRT_PROFILES[precision]
    return [f'{folder["vision"]}/shared/vision.engine',
            f'{folder["prefill"]}/shared/prefill.engine',
            f'{folder["state"]}/{task}/state_proj.engine',
            f'{folder["expert"]}/{task}/expert_rtc_step.engine']


@dataclass
class Config:
    """Everything in config/arm_station.yaml."""

    robot_id: str = 'follower_arm'
    left_port: str = ''
    right_port: str = ''
    left_wrist_camera: str = ''
    right_wrist_camera: str = ''
    lerobot_python: str = 'python3'
    # The calibration root LeRobot reads (HF_LEROBOT_CALIBRATION): it holds
    # robots/so_follower/<robot_id>_left.json and _right.json. Relative to
    # this settings file; '' = LeRobot's own, ~/.cache/huggingface/lerobot/
    # calibration. Set, every process of the station uses these files only.
    calibration_dir: str = ''
    device: str = 'cuda'
    smolvla_backend: str = 'torch'  # torch or tensorrt; ACT keeps device above
    smolvla_trt_root: str = '~/HCR_ws/deployment/smolvla'
    # Default TensorRT profile (TRT_PROFILES); a model's precision overrides.
    smolvla_trt_precision: str = 'fp32'
    smolvla_rtc_horizon: int = 20
    smolvla_rtc_queue_threshold: int = 20
    # ACT Multi's done check: the task-complete head must say this or more
    # three times in a row (5 Hz) before the run waits for the end pose.
    # The act-infer branch uses 0.8; on our table runs the head peaked at
    # 0.72-0.88 for about 1.5 s around the placing, so 0.8 rarely latched.
    act_multi_done_threshold: float = 0.6
    # A task's arm step uses the model of its task in the family of the
    # model in use (loaded, else last loaded on the console's Arm page):
    # with act_multi_1206_light loaded, the table step runs
    # act_multi_1206_table. With none in use, or a family without the task,
    # the step has no model: no task starts, nothing is preloaded until a
    # model is loaded on the Arm page. false: always policies: /
    # target_models:, and preload_models loads those.
    follow_loaded_model: bool = True
    fps: int = 30
    camera_width: int = 640
    camera_height: int = 480
    camera_fps: int = 30
    head_zmq_port: int = 5555
    stow_file: str = '~/.ros/arm_station_stow.yaml'
    stow_tolerance_deg: float = 8.0
    stow_speed_deg_s: float = 20.0  # Go to stow: average joint speed
    stow_min_s: float = 4.0         # Go to stow: the shortest move
    # Whenever the arms are needed (a task's goal, LOAD, PREPARE) and they
    # are not in the stow pose, move them there first instead of refusing
    # with NOT_STOWED_AT_START; and after a run that did not bring them
    # back, move them there too. Never after a hard stop (they hold).
    auto_stow: bool = True
    startup_s: float = 45.0         # loading the policy, before it acts
    return_s: float = 10.0          # the arms going back after it acts
    main_timeout_s: float = 1.0     # /robot/state silent this long: stop
    head_timeout_s: float = 1.0     # head pictures silent this long: stop
    idle_check_s: float = 30.0      # read the joints this often when idle
    # A task's goal loads the policy when needed; afterwards keep it loaded
    # (the next one starts at once, the arms hold with torque on) or not.
    keep_loaded: bool = True
    # Asleep (no head pictures, no reading the arms) until something needs
    # the arms: a PREPARE, a LOAD, a task's goal. SLEEP (or an unload)
    # puts it back to sleep. False: always awake, as before.
    sleep_when_idle: bool = True
    # Load every ACT model (models:) at start, in one worker on the GPU,
    # and keep them loaded: a run of any of them starts at once. The arms
    # hold the stow pose with torque on meanwhile. UNLOAD by hand lets go;
    # LOAD, PREPARE or a task loads them all again.
    preload_models: bool = False
    # preload_models: at start, when the arms are read out of the stow
    # pose, move them there (auto_stow) so the models load at once
    # instead of waiting for a task. Once only: never after a hard stop.
    preload_stow_at_start: bool = False
    unload_s: float = 20.0          # going back + letting go, at most
    log_dir: str = '~/.ros/arm_station_logs'
    models: dict = field(default_factory=dict)      # name -> Policy
    policies: dict = field(default_factory=dict)    # operation -> Policy
    operation_models: dict = field(default_factory=dict)  # operation -> name
    # A task goal's target (the waypoint it was sent to: box, table, ...)
    # -> the model to use there, before policies: (FETCH_BOX and
    # FETCH_TABLE are both PICK_TO_TRAY, at different places).
    target_models: dict = field(default_factory=dict)
    # Recording data (commands/data_worker.py, the console's Data page).
    # The leader arms are on the laptop, read by its leader_bridge.
    leader_host: str = '192.168.50.1'
    leader_state_port: int = 5571
    leader_command_port: int = 5572
    leader_stale_s: float = 0.25    # leaders silent this long: hold, discard
    data_dir: str = '~/HCR_ws/data'  # datasets: <data_dir>/<owner>/<name>
    # The grippers' torque limit while recording (0.1 %, 0-1000; 0: the
    # LeRobot default). The training data was recorded with 200.
    data_gripper_torque: int = 0
    data_episode_s: float = 120.0   # an episode longer than this is saved


DATASET_NAME = re.compile(r'^[A-Za-z0-9_-]{1,40}/[A-Za-z0-9_.-]{1,80}$')
DATA_MODES = ('record', 'dagger')


def expand(path):
    """Return a path with ``~`` and environment variables expanded."""
    return os.path.expandvars(os.path.expanduser(str(path))) if path else ''


def _policy(path, where, entry):
    entry = dict(entry or {})
    unknown = set(entry) - set(Policy.__dataclass_fields__)
    if unknown:
        raise ValueError(f'{path}: {where}: unknown settings {sorted(unknown)}')
    policy = Policy(**entry)
    policy.path = expand(policy.path)
    policy.extra_args = [str(arg) for arg in policy.extra_args]
    return policy


def load(path):
    """
    Read the settings file.

    Unknown keys and unknown operations are an error, so a typo does not
    silently leave a setting at its default.

    ``models:`` maps a name to a checkpoint (path, duration_s,
    instruction, extra_args); ``policies:`` maps an operation to a model
    name (``PICK_TO_TRAY: table``) or '' for none. Without ``models:``
    (an older file) each ``policies:`` entry is a checkpoint itself, as a
    model named after its operation.
    """
    data = yaml.safe_load(Path(path).read_text(encoding='utf-8')) or {}
    if not isinstance(data, dict):
        raise ValueError(f'{path}: expected a mapping')
    models = data.pop('models', None) or {}
    policies = data.pop('policies', None) or {}
    known = set(Config.__dataclass_fields__) - {
        'models', 'policies', 'operation_models'}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f'{path}: unknown settings {sorted(unknown)}')
    config = Config(**data)
    if config.smolvla_backend not in ('torch', 'tensorrt'):
        raise ValueError('smolvla_backend must be torch or tensorrt')
    if not 0 < float(config.act_multi_done_threshold) <= 1:
        raise ValueError('act_multi_done_threshold must be in (0, 1]')
    if config.smolvla_trt_precision not in TRT_PROFILES:
        raise ValueError('smolvla_trt_precision must be one of '
                         + ', '.join(TRT_PROFILES))
    for name in ('lerobot_python', 'stow_file', 'log_dir', 'data_dir',
                 'smolvla_trt_root'):
        setattr(config, name, expand(getattr(config, name)))
    if config.calibration_dir:
        # The file may be an installed symlink: relative to the real one.
        where = Path(expand(config.calibration_dir))
        if not where.is_absolute():
            where = Path(path).resolve().parent / where
        config.calibration_dir = str(where.resolve())
    for name, entry in models.items():
        name = str(name)
        if not MODEL_NAME.match(name) or name in OPERATIONS:
            raise ValueError(f'{path}: bad model name {name!r}')
        config.models[name] = _policy(path, name, entry)
        if config.models[name].precision not in ('', *TRT_PROFILES):
            raise ValueError(f'{path}: {name}: precision must be one of '
                             + ', '.join(TRT_PROFILES))
    for operation, entry in policies.items():
        if operation not in OPERATIONS:
            raise ValueError(f'{path}: unknown operation {operation!r}')
        if models:
            name = '' if entry is None else str(entry).strip()
            if name and name not in config.models:
                raise ValueError(
                    f'{path}: {operation}: no model named {name!r}')
            if name:
                config.operation_models[operation] = name
                config.policies[operation] = config.models[name]
        else:
            policy = _policy(path, operation, entry)
            config.models[operation] = policy
            config.policies[operation] = policy
            config.operation_models[operation] = operation
    for target, name in dict(config.target_models or {}).items():
        if str(name) not in model_table(config):
            raise ValueError(
                f'{path}: target_models: {target}: no model named {name!r}')
    config.target_models = {str(target): str(name) for target, name
                            in dict(config.target_models or {}).items()}
    return config


def model_table(config):
    """Return ``{model name: Policy}`` (one per operation for an old file)."""
    return config.models or dict(config.policies)


def model_of(config, name):
    """
    Return the model a LOAD / PREPARE / goal means by ``name``, or ''.

    ``name`` is a model's name or an operation (its model, from
    ``policies:``).
    """
    if name in config.models:
        return name
    if name in config.operation_models:
        return config.operation_models[name]
    if not config.models and name in config.policies:
        return name
    return ''


def model_for_goal(config, operation, target=''):
    """Return the model a task's goal uses: by its target, else its operation."""
    return config.target_models.get(str(target or '')) or model_of(
        config, operation)


def _same_family(a, b):
    """Whether two model names differ in one word at most (the task)."""
    a, b = a.split('_'), b.split('_')
    return len(a) == len(b) and sum(x != y for x, y in zip(a, b)) <= 1


def follow_model(config, default, current):
    """
    Return the model a task's step uses when ``current`` is in use.

    ``default`` is the step's model from the settings (model_for_goal).
    The one with ``default``'s instruction (its task) among ``current``
    itself, then the other tasks of its multi-task checkpoint, then the
    models whose name differs from it in one word (``smolvla_table_fp32``
    and ``smolvla_light_fp32``; ``table`` and ``light``). '' when there is
    none or nothing is in use (``current`` '' or not ready): the step has
    no model. Without follow_loaded_model, ``default``.
    """
    if not config.follow_loaded_model:
        return default
    ready = ready_models(config)
    if not (default and current in ready):
        return ''
    table = model_table(config)
    sentence = table[default].instruction if default in table else ''
    if not sentence:
        return ''
    tasks = [name for name in ready if table[name].instruction == sentence]
    for rule in (lambda name: name == current,
                 lambda name: same_checkpoint(config, current, name),
                 lambda name: _same_family(current, name)):
        found = [name for name in tasks if rule(name)]
        if found:
            return found[0]
    return ''


def goal_operations(config, current):
    """
    Return ``{operation: policy type}`` for the operations a task can run
    now: those whose model (follow_model) is ready.
    """
    ready = ready_models(config)
    found = {}
    for operation in OPERATIONS:
        model = follow_model(config, model_of(config, operation), current)
        if model in ready:
            found[operation] = ready[model]
    return found


def operations_of(config, model):
    """Return the operations that use ``model``, in OPERATIONS order."""
    return [operation for operation in OPERATIONS
            if model_of(config, operation) == model]


def policy_type(path):
    """Return the checkpoint's policy type (act, smolvla, ...), or ''."""
    try:
        text = (Path(path) / 'config.json').read_text(encoding='utf-8')
        return str(json.loads(text).get('type', ''))
    except (OSError, ValueError, AttributeError):
        return ''


def ready_models(config):
    """Return ``{model name: policy type}`` for the checkpoints that exist."""
    ready = {}
    for name, policy in model_table(config).items():
        kind = policy_type(policy.path) if policy.path else ''
        if kind == 'smolvla' and config.smolvla_backend == 'tensorrt':
            root = Path(config.smolvla_trt_root).expanduser().resolve()
            assets = Path(policy.path).resolve()
            task = assets.parent.name
            if (assets != root/'onnx'/task/'assets'
                    or not all((root/'engines'/part).is_file() for part in
                               trt_engine_files(trt_precision(config, name), task))):
                continue
        if kind:
            ready[name] = kind
    return ready


def ready_operations(config):
    """Return ``{operation: policy type}`` for those with a model there."""
    models = ready_models(config)
    ready = {}
    for operation in OPERATIONS:
        model = model_of(config, operation)
        if model in models:
            ready[operation] = models[model]
    return ready


def devices(config):
    """Return which of the four USB devices are there (their nodes exist)."""
    return {
        'left_arm': bool(config.left_port)
        and os.path.exists(config.left_port),
        'right_arm': bool(config.right_port)
        and os.path.exists(config.right_port),
        'left_wrist': bool(config.left_wrist_camera)
        and os.path.exists(config.left_wrist_camera),
        'right_wrist': bool(config.right_wrist_camera)
        and os.path.exists(config.right_wrist_camera),
    }


def duration(config, operation, timeout_s):
    """
    Return how long the policy may act, in seconds.

    ``operation`` is an operation or a model name.

    Its own ``duration_s``, but short enough that loading it and the arms
    going back fit in the goal's ``timeout_s`` (0: no limit).
    """
    wanted = float(model_table(config)[model_of(config, operation)].duration_s)
    if timeout_s and timeout_s > 0:
        wanted = min(wanted, timeout_s - config.startup_s - config.return_s)
    return max(wanted, 0.0)


def _camera_source(path):
    """Return LeRobot's index_or_path: a number stays a number."""
    return str(path) if str(path).isdigit() else f"'{path}'"


def robot_args(config):
    """
    Return LeRobot's options for both arms and the three cameras.

    A wrist camera on each arm, and the head camera from the ZMQ feed this
    station serves on localhost.
    """
    camera = (f'width: {config.camera_width}, '
              f'height: {config.camera_height}, fps: {config.camera_fps}')

    def wrist(path):
        return (f'{{wrist: {{type: opencv, index_or_path: '
                f'{_camera_source(path)}, {camera}, fourcc: MJPG}}}}')

    return [
        '--robot.type=mixed_so_follower',
        f'--robot.left_arm_config.port={config.left_port}',
        f'--robot.right_arm_config.port={config.right_port}',
        f'--robot.id={config.robot_id}',
        f'--robot.left_arm_config.cameras={wrist(config.left_wrist_camera)}',
        f'--robot.right_arm_config.cameras='
        f'{wrist(config.right_wrist_camera)}',
        f"--robot.cameras={{head: {{type: zmq, server_address: '127.0.0.1', "
        f'port: {config.head_zmq_port}, camera_name: head, {camera}}}}}',
    ]


def rollout_command(config, model, instruction, seconds,
                    module='commands.mixed_rollout'):
    """
    Return the command that runs one model with LeRobot.

    It uses both arms and the three cameras (:func:`robot_args`).
    ``instruction`` is the task given to the policy (SmolVLA uses it; ACT
    ignores it).
    """
    policy = model_table(config)[model_of(config, model)]
    return [
        config.lerobot_python, '-m', module,
        '--strategy.type=base',
        *robot_args(config),
        f'--policy.path={policy.path}',
        f'--task={instruction or policy.instruction}',
        f'--duration={seconds:.1f}',
        f'--fps={config.fps}',
        f'--device={config.device}',
        '--display_data=false',
        '--play_sounds=false',
        *policy.extra_args,
    ]


def multi_worker_args(policy_config):
    """ACT Multi: synchronous, the checkpoint's whole chunk per prediction."""
    return ('--inference.type=sync',
            f'--policy.n_action_steps={int(policy_config["chunk_size"])}')


ACT_WORKER_ARGS = (
    '--inference.type=rtc',
    '--inference.rtc.enabled=false',
    '--inference.queue_threshold=10',
    '--policy.n_action_steps=20',
)


def _with_act_args(command, path, config=None):
    """
    Run the model as the policy worker runs it.

    ACT: async 20-action chunks. ACT Multi: synchronous, a whole chunk per
    prediction (as on the act-infer branch), so the worker's done check
    sees the task through. SmolVLA on the TensorRT backend: CPU
    processors, guided RTC over whole chunks (docs/SMOLVLA_TENSORRT.md).
    """
    with open(os.path.join(path, 'config.json'), encoding='utf-8') as f:
        policy_config = json.load(f)
    policy_type = policy_config.get('type')
    if policy_type in MULTI_TASK_TYPES:
        command = [arg for arg in command if not arg.startswith(
            ('--inference.', '--policy.n_action_steps='))]
        return [*command, *multi_worker_args(policy_config)]
    if policy_type in ACT_TYPES:
        command = [arg for arg in command
                   if not arg.startswith('--policy.n_action_steps=')]
        return [*command, *ACT_WORKER_ARGS]
    if (policy_type == 'smolvla' and config is not None
            and config.smolvla_backend == 'tensorrt'):
        controlled = ('--device=', '--inference.type=', '--inference.rtc.enabled=',
                      '--inference.rtc.mode=', '--inference.rtc.execution_horizon=',
                      '--inference.queue_threshold=', '--use_torch_compile=',
                      '--policy.n_action_steps=')
        command = [arg for arg in command if not arg.startswith(controlled)]
        return [*command, '--device=cpu', '--inference.type=rtc',
                '--inference.rtc.enabled=true', '--inference.rtc.mode=guided',
                f'--inference.rtc.execution_horizon={config.smolvla_rtc_horizon}',
                f'--inference.queue_threshold={config.smolvla_rtc_queue_threshold}',
                '--use_torch_compile=false',
                f'--policy.n_action_steps={policy_config["chunk_size"]}']
    return command


def worker_command(config, model, instruction=''):
    """
    Return the command of the policy worker for one model.

    The same robot, cameras and policy as :func:`rollout_command`; the
    worker keeps the policy loaded and runs it on request
    (commands/policy_worker.py), so no duration is given here.
    """
    command = rollout_command(config, model, instruction, 0.0,
                              module='commands.policy_worker')
    policy = model_table(config)[model_of(config, model)]
    return _with_act_args(command, policy.path, config)


def dataset_name(mode, name):
    """
    Return the dataset's ``owner/name`` for a mode, or raise ValueError.

    LeRobot wants a DAgger dataset's name to start with ``rollout_``: it
    is added when missing.
    """
    name = str(name or '').strip()
    if not DATASET_NAME.match(name) or '..' in name:
        raise ValueError(f'bad dataset name {name!r}: owner/name, letters, '
                         'digits, _ - .')
    owner, short = name.split('/', 1)
    if mode == 'dagger' and not short.startswith('rollout_'):
        short = 'rollout_' + short
    return f'{owner}/{short}'


def dataset_root(config, name):
    """Return the folder of the dataset ``owner/name``."""
    return os.path.join(config.data_dir, name)


def data_command(config, mode, name, task, model=''):
    """
    Return the command of the data worker (commands/data_worker.py).

    ``mode`` is ``record`` (by hand) or ``dagger`` (``model`` acts, the
    person corrects). ``name`` is the dataset's ``owner/name`` (see
    :func:`dataset_name`), kept under ``data_dir``; one that exists is
    added to. ``task`` is the sentence stored with every frame: keep it
    the same as the recordings the model was trained on.
    """
    if mode not in DATA_MODES:
        raise ValueError(f'unknown data mode {mode!r}')
    name = dataset_name(mode, name)
    root = dataset_root(config, name)
    torque = ([f'--robot.{side}_arm_config.max_gripper_torque='
               f'{config.data_gripper_torque}' for side in SIDES]
              if config.data_gripper_torque else [])
    command = [
        config.lerobot_python, '-m', 'commands.data_worker', f'--mode={mode}',
        *robot_args(config), *torque,
        '--teleop.type=remote_so_leader',
        f'--teleop.host={config.leader_host}',
        f'--teleop.state_port={config.leader_state_port}',
        f'--teleop.command_port={config.leader_command_port}',
        f'--teleop.stale_s={config.leader_stale_s}',
        f'--dataset.repo_id={name}',
        f'--dataset.root={root}',
        f'--dataset.single_task={task}',
        f'--dataset.fps={config.fps}',
        f'--dataset.episode_time_s={config.data_episode_s:g}',
        '--dataset.num_episodes=1000',
        '--dataset.push_to_hub=false',
        '--dataset.no_stamp=true',
        '--display_data=false',
        '--play_sounds=false',
    ]
    if mode == 'record':
        return command
    policy = model_table(config)[model_of(config, model)]
    command += [
        '--strategy.type=dagger',
        '--strategy.record_autonomous=false',
        f'--resume={str(os.path.isfile(os.path.join(root, "meta", "info.json"))).lower()}',
        f'--policy.path={policy.path}',
        f'--task={task}',
        '--duration=0',
        f'--fps={config.fps}',
        f'--device={config.device}',
        *policy.extra_args,
    ]
    return _with_act_args(command, policy.path, config)


def trt_precision(config, model):
    """Return the TensorRT profile of a model (by its name)."""
    policy = model_table(config).get(model)
    return (policy.precision if policy is not None and policy.precision
            else config.smolvla_trt_precision)


def inference_env(config, model=''):
    """Backend settings for the worker of ``model``, preloaded or not."""
    return {'ARM_STATION_SMOLVLA_BACKEND': config.smolvla_backend,
            'ARM_STATION_SMOLVLA_TRT_ROOT': expand(config.smolvla_trt_root),
            'ARM_STATION_SMOLVLA_TRT_PRECISION': trt_precision(config, model),
            'ARM_STATION_SMOLVLA_RTC_HORIZON': str(config.smolvla_rtc_horizon),
            'ARM_STATION_SMOLVLA_RTC_QUEUE_THRESHOLD': str(config.smolvla_rtc_queue_threshold),
            'ARM_STATION_ACT_MULTI_DONE_THRESHOLD': str(float(config.act_multi_done_threshold))}


def _preloadable(config, kind):
    return kind in ACT_TYPES or (kind == 'smolvla' and config.smolvla_backend == 'tensorrt')


def preload_order(config, first):
    """
    Return the names of the models one preloading worker holds.

    ``first`` (the one of the worker's command) and then the other ready
    compatible ACT or TensorRT SmolVLA models, in the settings' order.
    Models of another type, or SmolVLA of another TensorRT precision,
    keep their own worker: one profile's engines are resident at a time,
    so choosing the other reloads.
    """
    ready = ready_models(config)
    def same(name):
        return ready.get(first) != 'smolvla' or (
            trt_precision(config, name) == trt_precision(config, first))
    names = [first] + [name for name, kind in ready.items()
                       if name != first and kind == ready.get(first)
                       and _preloadable(config, kind) and same(name)]
    return [name for name in names if name in ready]


def preload_first(config):
    """Return the model a preloading worker starts with, or ''."""
    ready = ready_models(config)
    for operation in OPERATIONS:
        model = model_of(config, operation)
        if _preloadable(config, ready.get(model)):
            return model
    return next((name for name, kind in ready.items() if _preloadable(config, kind)), '')


def calibration_files(config):
    """Return the two arms' calibration files under ``calibration_dir``."""
    root = Path(config.calibration_dir) / 'robots' / 'so_follower'
    return [root / f'{config.robot_id}_{side}.json'
            for side in ('left', 'right')]


def calibration_env(config):
    """
    Return the environment that points LeRobot at ``calibration_dir``.

    {} without one. Raises ValueError when a calibration file is missing,
    so the station never falls back to another copy.
    """
    if not config.calibration_dir:
        return {}
    missing = [str(f) for f in calibration_files(config) if not f.is_file()]
    if missing:
        raise ValueError('calibration missing: ' + ', '.join(missing))
    return {'HF_LEROBOT_CALIBRATION': config.calibration_dir}


def fixed_instruction(config, model):
    """Whether runs of ``model`` always get its own instruction.

    True for a multi-task checkpoint: its sentence picks the expert, and
    one it was not trained on is refused.
    """
    return ready_models(config).get(model) in MULTI_TASK_TYPES


def _checkpoint(config, name):
    path = model_table(config)[name].path
    return Path(path).expanduser().resolve() if path else None


def same_checkpoint(config, a, b):
    """Whether models ``a`` and ``b`` are tasks of one multi-task checkpoint."""
    ready = ready_models(config)
    return (a != b and ready.get(a) in MULTI_TASK_TYPES and ready.get(a) == ready.get(b)
            and _checkpoint(config, a) == _checkpoint(config, b))


def worker_models(config, first, preload=False):
    """
    Return the names a worker holds: :func:`preload_order` when preloading,
    else ``first``; then the other tasks of their multi-task checkpoints,
    which are the same loaded model under another name.
    """
    names = preload_order(config, first) if preload else [first]
    for name in list(names):
        names += [other for other in ready_models(config)
                  if other not in names and same_checkpoint(config, name, other)]
    return names


def preload_env(config, first, preload=True):
    """
    Return the worker's environment for :func:`worker_models`.

    A model whose checkpoint an earlier one already loads is sent as
    ``same_as`` that one, not loaded again.
    """
    table = model_table(config)
    names = worker_models(config, first, preload)
    entries = []
    for i, name in enumerate(names[1:], 1):
        owner = next((earlier for earlier in names[:i]
                      if same_checkpoint(config, earlier, name)), None)
        entries.append({'name': name, 'path': table[name].path,
                        **({'same_as': owner} if owner else {})})
    return {'ARM_STATION_MODEL': first, 'ARM_STATION_MODELS': json.dumps(entries)}


def tool_command(config, action):
    """Return the command of ``commands/arm_tool.py`` (read or release)."""
    return [
        config.lerobot_python, '-m', 'commands.arm_tool', action,
        '--robot-id', config.robot_id,
        '--left-port', config.left_port,
        '--right-port', config.right_port,
    ]


def load_stow(path):
    """Return ``{side: {joint: value}}`` from the stow file, or None."""
    try:
        data = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    except OSError:
        return None
    try:
        return {side: {joint: float(data[side][joint]) for joint in JOINTS}
                for side in SIDES}
    except (KeyError, TypeError, ValueError):
        return None


def save_stow(path, joints):
    """Save ``{side: {joint: value}}`` as the stow pose."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {side: {joint: round(float(joints[side][joint]), 2)
                   for joint in JOINTS} for side in SIDES}
    path.write_text(
        '# The stow pose of both arms: degrees (gripper 0-100), from\n'
        '# ros2 run arm_station teach_stow\n' + yaml.safe_dump(data),
        encoding='utf-8')


def stowed(reading, stow, tolerance):
    """
    Return whether both arms are in the stow pose, or None if not known.

    ``reading`` is what ``arm_tool read`` printed:
    ``{side: {'responding': bool, 'joints': {joint: value} or None}}``.
    """
    if stow is None or reading is None:
        return None
    for side in SIDES:
        arm = reading.get(side) or {}
        joints = arm.get('joints')
        if not arm.get('responding') or not joints:
            return None
        for joint in JOINTS:
            if abs(float(joints[joint]) - stow[side][joint]) > tolerance:
                return False
    return True
