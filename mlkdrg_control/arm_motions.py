"""
Taught arm poses: where they are kept and how they are read.

One YAML file (``~/.ros/mlkdrg_arm_motions.yaml`` unless told otherwise)
holds the stow pose and, per arm operation, the list of poses to move
through. Every pose is the six SO-101 joints in the bridge's units:
shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll in
degrees and gripper 0-100. No ROS imports.
"""

from pathlib import Path

import yaml

JOINTS = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex',
          'wrist_roll', 'gripper')
OPERATIONS = ('PICK_TO_TRAY', 'TURN_OFF_LIGHT', 'DROP_TRASH')
DEFAULT_PATH = Path.home() / '.ros' / 'mlkdrg_arm_motions.yaml'


def _pose(value, what):
    if (not isinstance(value, (list, tuple)) or len(value) != len(JOINTS)
            or not all(isinstance(v, (int, float)) for v in value)):
        raise ValueError(f'{what} must be {len(JOINTS)} numbers')
    return [float(v) for v in value]


def load(path=DEFAULT_PATH):
    """
    Return ``{'stow': pose or None, 'operations': {name: [pose, ...]}}``.

    A missing file is an empty set of motions.

    :raises ValueError: if the file does not have that shape.
    """
    path = Path(path)
    data = {}
    if path.exists():
        data = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    if not isinstance(data, dict):
        raise ValueError(f'{path}: expected a mapping')
    stow = data.get('stow')
    operations = data.get('operations') or {}
    if not isinstance(operations, dict):
        raise ValueError(f'{path}: operations must be a mapping')
    return {
        'stow': None if stow is None else _pose(stow, 'stow'),
        'operations': {
            str(name): [_pose(p, f'{name}[{i}]')
                        for i, p in enumerate(poses or [])]
            for name, poses in operations.items()
        },
    }


def save(motions, path=DEFAULT_PATH):
    """Write the motions back, one pose per line."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def line(pose):
        return '[' + ', '.join(f'{v:.1f}' for v in pose) + ']'

    text = ['# Taught by `ros2 run mlkdrg_control arm_teach`. Joints: '
            + ', '.join(JOINTS)]
    if motions.get('stow') is not None:
        text.append(f'stow: {line(motions["stow"])}')
    text.append('operations:')
    for name, poses in motions.get('operations', {}).items():
        text.append(f'  {name}:' + ('' if poses else ' []'))
        text += [f'    - {line(pose)}' for pose in poses]
    path.write_text('\n'.join(text) + '\n', encoding='utf-8')


def near(pose, target, tolerance):
    """Return whether every joint is within ``tolerance`` of the target."""
    return all(abs(a - b) <= tolerance for a, b in zip(pose, target))


def step_towards(current, goal, step):
    """Return ``current`` moved at most ``step`` per joint towards goal."""
    return [c + max(-step, min(step, g - c)) for c, g in zip(current, goal)]
