"""
The launch settings of the robot service, as the console edits them.

``scripts/robot_service.sh`` reads ``~/HCR_ws/robot.env`` before it starts
``robot.launch.py``. This module reads and writes the four settings of
that file and leaves every other line of it alone. No ROS imports.
"""

from pathlib import Path

DEFAULT_PATH = Path.home() / 'HCR_ws' / 'robot.env'
CHOICES = {
    'MLKDRG_MODE': ('task', 'mapping', 'turn'),
    'MLKDRG_ARM': ('none', 'remote', 'local', 'sim'),
    'MLKDRG_HARDWARE': ('true', 'false'),
}
DEFAULTS = {'MLKDRG_MODE': 'task', 'MLKDRG_ARM': 'local',
            'MLKDRG_HARDWARE': 'true', 'MLKDRG_ARGS': ''}


def _unquote(value):
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in '"\'':
        value = value[1:-1]
    return value


def read(path=DEFAULT_PATH):
    """Return the four settings; a missing file or key gives the default."""
    settings = dict(DEFAULTS)
    try:
        lines = Path(path).read_text(encoding='utf-8').splitlines()
    except OSError:
        return settings
    for line in lines:
        key, sep, value = line.split('#', 1)[0].partition('=')
        if sep and key.strip() in settings:
            settings[key.strip()] = _unquote(value)
    return settings


def check(settings):
    """
    Return the settings as they will be written.

    :raises ValueError: for an unknown key, a value that is not one of
        the choices, or launch arguments that are not ``name:=value``.
    """
    clean = {}
    for key, value in settings.items():
        value = str(value).strip()
        if key not in DEFAULTS:
            raise ValueError(f'unknown setting {key}')
        if key in CHOICES and value not in CHOICES[key]:
            raise ValueError(
                f'{key} must be one of {", ".join(CHOICES[key])}')
        if key == 'MLKDRG_ARGS':
            for word in value.split():
                name, sep, _ = word.partition(':=')
                if not sep or not name.replace('_', '').isalnum():
                    raise ValueError(
                        f'launch arguments are name:=value, not {word!r}')
            if any(c in value for c in '"\'`$;&|<>\\\n'):
                raise ValueError('launch arguments may not hold quotes '
                                 'or shell characters')
        clean[key] = value
    return clean


def write(settings, path=DEFAULT_PATH):
    """
    Set the given settings in the file, keeping its other lines.

    :raises ValueError: as :func:`check`.
    """
    clean = check(settings)
    path = Path(path)
    try:
        lines = path.read_text(encoding='utf-8').splitlines()
    except OSError:
        lines = ['# Settings of mlkdrg-robot.service '
                 '(scripts/robot_service.sh).']
    left = dict(clean)
    for index, line in enumerate(lines):
        key = line.split('#', 1)[0].partition('=')[0].strip()
        if key in left:
            lines[index] = _line(key, left.pop(key))
    lines += [_line(key, value) for key, value in left.items()]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def _line(key, value):
    return f'{key}="{value}"' if ' ' in value or not value else f'{key}={value}'
