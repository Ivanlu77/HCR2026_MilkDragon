"""
The arm station's settings and the commands it runs. No ROS imports.

Everything machine-specific is in one YAML file
(``config/arm_station.yaml``): the two servo boards, the two wrist
cameras, the LeRobot Python, and one policy per arm operation.
"""

from dataclasses import dataclass, field
import json
import os
from pathlib import Path

import yaml

OPERATIONS = ('PICK_TO_TRAY', 'TURN_OFF_LIGHT', 'DROP_TRASH')
SIDES = ('left', 'right')
JOINTS = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex',
          'wrist_roll', 'gripper')
# Where commands/ is: installed next to this package's share files.
COMMANDS_PARENT_ENV = 'ARM_STATION_COMMANDS_PARENT'


@dataclass
class Policy:
    """One arm operation's checkpoint and how long it runs."""

    path: str = ''
    duration_s: float = 60.0
    instruction: str = ''           # used when the goal brings none
    extra_args: list = field(default_factory=list)


@dataclass
class Config:
    """Everything in config/arm_station.yaml."""

    robot_id: str = 'follower_arm1'
    left_port: str = ''
    right_port: str = ''
    left_wrist_camera: str = ''
    right_wrist_camera: str = ''
    lerobot_python: str = 'python3'
    device: str = 'cuda'
    fps: int = 30
    camera_width: int = 640
    camera_height: int = 480
    camera_fps: int = 30
    head_zmq_port: int = 5555
    stow_file: str = '~/.ros/arm_station_stow.yaml'
    stow_tolerance_deg: float = 8.0
    stow_speed_deg_s: float = 20.0  # Go to stow: average joint speed
    stow_min_s: float = 4.0         # Go to stow: the shortest move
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
    unload_s: float = 20.0          # going back + letting go, at most
    log_dir: str = '~/.ros/arm_station_logs'
    policies: dict = field(default_factory=dict)    # operation -> Policy


def expand(path):
    """Return a path with ``~`` and environment variables expanded."""
    return os.path.expandvars(os.path.expanduser(str(path))) if path else ''


def load(path):
    """
    Read the settings file.

    Unknown keys and unknown operations are an error, so a typo does not
    silently leave a setting at its default.
    """
    data = yaml.safe_load(Path(path).read_text(encoding='utf-8')) or {}
    if not isinstance(data, dict):
        raise ValueError(f'{path}: expected a mapping')
    policies = data.pop('policies', None) or {}
    known = set(Config.__dataclass_fields__) - {'policies'}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f'{path}: unknown settings {sorted(unknown)}')
    config = Config(**data)
    for name in ('lerobot_python', 'stow_file', 'log_dir'):
        setattr(config, name, expand(getattr(config, name)))
    for operation, entry in policies.items():
        if operation not in OPERATIONS:
            raise ValueError(f'{path}: unknown operation {operation!r}')
        entry = dict(entry or {})
        unknown = set(entry) - set(Policy.__dataclass_fields__)
        if unknown:
            raise ValueError(
                f'{path}: {operation}: unknown settings {sorted(unknown)}')
        policy = Policy(**entry)
        policy.path = expand(policy.path)
        policy.extra_args = [str(arg) for arg in policy.extra_args]
        config.policies[operation] = policy
    return config


def policy_type(path):
    """Return the checkpoint's policy type (act, smolvla, ...), or ''."""
    try:
        text = (Path(path) / 'config.json').read_text(encoding='utf-8')
        return str(json.loads(text).get('type', ''))
    except (OSError, ValueError, AttributeError):
        return ''


def ready_operations(config):
    """Return ``{operation: policy type}`` for the policies that exist."""
    ready = {}
    for operation in OPERATIONS:
        policy = config.policies.get(operation)
        if policy and policy.path:
            kind = policy_type(policy.path)
            if kind:
                ready[operation] = kind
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

    Its own ``duration_s``, but short enough that loading it and the arms
    going back fit in the goal's ``timeout_s`` (0: no limit).
    """
    wanted = float(config.policies[operation].duration_s)
    if timeout_s and timeout_s > 0:
        wanted = min(wanted, timeout_s - config.startup_s - config.return_s)
    return max(wanted, 0.0)


def _camera_source(path):
    """Return LeRobot's index_or_path: a number stays a number."""
    return str(path) if str(path).isdigit() else f"'{path}'"


def rollout_command(config, operation, instruction, seconds,
                    module='commands.mixed_rollout'):
    """
    Return the command that runs one operation's policy with LeRobot.

    The same as the data collection branch's ``infer_dual_act.sh``: both
    arms, a wrist camera on each, and the head camera from the ZMQ feed
    this station serves on localhost. ``instruction`` is the task given to
    the policy (SmolVLA uses it; ACT ignores it).
    """
    policy = config.policies[operation]
    camera = (f'width: {config.camera_width}, '
              f'height: {config.camera_height}, fps: {config.camera_fps}')

    def wrist(path):
        return (f'{{wrist: {{type: opencv, index_or_path: '
                f'{_camera_source(path)}, {camera}, fourcc: MJPG}}}}')

    return [
        config.lerobot_python, '-m', module,
        '--strategy.type=base',
        '--robot.type=mixed_so_follower',
        f'--robot.left_arm_config.port={config.left_port}',
        f'--robot.right_arm_config.port={config.right_port}',
        f'--robot.id={config.robot_id}',
        f'--robot.left_arm_config.cameras={wrist(config.left_wrist_camera)}',
        f'--robot.right_arm_config.cameras='
        f'{wrist(config.right_wrist_camera)}',
        f"--robot.cameras={{head: {{type: zmq, server_address: '127.0.0.1', "
        f'port: {config.head_zmq_port}, camera_name: head, {camera}}}}}',
        f'--policy.path={policy.path}',
        f'--task={instruction or policy.instruction}',
        f'--duration={seconds:.1f}',
        f'--fps={config.fps}',
        f'--device={config.device}',
        '--display_data=false',
        '--play_sounds=false',
        *policy.extra_args,
    ]


def worker_command(config, operation, instruction=''):
    """
    Return the command of the policy worker for one operation.

    The same robot, cameras and policy as :func:`rollout_command`; the
    worker keeps the policy loaded and runs it on request
    (commands/policy_worker.py), so no duration is given here.
    """
    return rollout_command(config, operation, instruction, 0.0,
                           module='commands.policy_worker')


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
