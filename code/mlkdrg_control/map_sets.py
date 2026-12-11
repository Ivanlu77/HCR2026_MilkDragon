"""
Map sets: several surveyed maps, each with its own waypoints.

A set is a folder ``<root>/<name>/`` with the RTAB-Map database
(``map.db``) and the waypoints placed in that map (``waypoints.yaml``).
The two belong together: waypoint coordinates only mean something in the
map they were placed in. ``config/map_sets.yaml`` names the root folder
and the set that is used when a launch is not given ``map:=<name>``.
Choosing a set on the debug console's map writes its name to
``<root>/active``, which then takes the place of the config's ``active``.

The launch files call :func:`launch_actions` to turn their ``map``
argument into the ``database_path`` and ``waypoint_file`` of that set;
nodes started on their own use the active set (:func:`resolve`).
"""

from datetime import datetime
import os
from pathlib import Path
import re
import shutil

from ament_index_python.packages import get_package_share_directory
import yaml

DEFAULT_ROOT = '~/HCR_ws/map_sets'
DEFAULT_SET = '1'
NAME = re.compile(r'[A-Za-z0-9_-]+')


def _share():
    return Path(get_package_share_directory('mlkdrg_control')) / 'config'


def load(config=None):
    """Return ``(active set name, root folder)`` from the config file."""
    # MLKDRG_MAP_SETS names another config file, for trying things out
    # without touching the real sets.
    config = config or os.environ.get('MLKDRG_MAP_SETS')
    path = Path(config) if config else _share() / 'map_sets.yaml'
    try:
        document = yaml.safe_load(path.read_text()) or {}
    except (OSError, yaml.YAMLError):
        document = {}
    if not isinstance(document, dict):
        document = {}
    active = str(document.get('active') or DEFAULT_SET)
    root = Path(str(document.get('root') or DEFAULT_ROOT)).expanduser()
    try:
        # The set last chosen on the debug console's map.
        chosen = (root / 'active').read_text().strip()
    except OSError:
        chosen = ''
    if NAME.fullmatch(chosen) and (root / chosen).is_dir():
        active = chosen
    return active, root


def set_active(name, config=None):
    """Make an existing set the one used by default from now on."""
    chosen = resolve(name, config)
    if not Path(chosen['folder']).is_dir():
        raise ValueError(f'there is no map set {chosen["name"]!r}')
    (Path(chosen['folder']).parent / 'active').write_text(
        chosen['name'] + '\n'
    )
    return chosen


def name_of(waypoints, config=None):
    """Return the set a waypoint file belongs to, or '' if to none."""
    _, root = load(config)
    path = Path(waypoints)
    return path.parent.name if path.parent.parent == root else ''


def resolve(name='', config=None):
    """
    Return the name, folder, database and waypoint file of a map set.

    An empty ``name`` means the active set. Raises ValueError for a name
    that could not be a folder name.
    """
    active, root = load(config)
    name = str(name or active)
    if not NAME.fullmatch(name):
        raise ValueError(
            f'map set name {name!r}: use letters, digits, "-" and "_"'
        )
    folder = root / name
    return {
        'name': name,
        'folder': str(folder),
        'database': str(folder / 'map.db'),
        'waypoints': str(folder / 'waypoints.yaml'),
    }


def names(config=None):
    """Return the map sets that exist, sorted."""
    _, root = load(config)
    try:
        return sorted(
            entry.name for entry in root.iterdir()
            if entry.is_dir() and NAME.fullmatch(entry.name)
        )
    except OSError:
        return []


def prepare(name='', config=None, packaged_waypoints=None):
    """
    Make sure a set's folder and waypoint file exist; return the set.

    A new set starts with the packaged waypoints (``home`` at the map's
    origin, where the survey starts), so navigation always finds a file.
    """
    chosen = resolve(name, config)
    Path(chosen['folder']).mkdir(parents=True, exist_ok=True)
    waypoints = Path(chosen['waypoints'])
    if not waypoints.exists():
        source = Path(packaged_waypoints or _share() / 'waypoints.yaml')
        if source.exists():
            shutil.copyfile(source, waypoints)
    return chosen


def set_aside(name='', config=None, stamp=None):
    """
    Move a set's map and waypoints out of the way; return where, or None.

    For a survey that starts from nothing. The old files are kept, in
    ``<root>/.old/<name>_<date>_<time>/``: a waypoint only means something
    in the map it was placed in, so the two go together. Returns None
    when the set has no map yet.
    """
    chosen = resolve(name, config)
    database = Path(chosen['database'])
    if not database.exists():
        return None
    stamp = stamp or datetime.now().strftime('%Y-%m-%d_%H%M%S')
    kept = database.parent.parent / '.old' / f'{chosen["name"]}_{stamp}'
    kept.mkdir(parents=True)
    for path in (database, Path(chosen['waypoints'])):
        if path.exists():
            shutil.move(str(path), str(kept / path.name))
    return kept


def launch_actions(context):
    """
    Set ``database_path`` and ``waypoint_file`` from the ``map`` argument.

    For an ``OpaqueFunction`` placed before the actions that use them. A
    ``database_path`` given on the command line is kept. With the launch's
    ``fresh`` argument true, the set's map is set aside first, so that the
    survey starts from nothing (see :func:`set_aside`).
    """
    from launch.actions import LogInfo, SetLaunchConfiguration

    settings = context.launch_configurations
    name = settings.get('map', '')
    notes = []
    fresh = settings.get('fresh', 'false').lower() in ('true', '1')
    if fresh and not settings.get('database_path'):
        kept = set_aside(name)
        if kept is not None:
            notes.append(LogInfo(
                msg='New survey: the previous map and waypoints of this '
                    f'set were moved to {kept}'))
    chosen = prepare(name)
    database = settings.get('database_path') or chosen['database']
    state = 'existing map' if Path(database).exists() else 'no map yet'
    return notes + [
        SetLaunchConfiguration('database_path', database),
        SetLaunchConfiguration('waypoint_file', chosen['waypoints']),
        LogInfo(msg=f'Map set {chosen["name"]!r}: {database} ({state}), '
                    f'waypoints {chosen["waypoints"]}'),
    ]
