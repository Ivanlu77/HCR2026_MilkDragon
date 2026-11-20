"""
The map picture and the waypoint file behind the debug console's map.

The console page draws the 2D occupancy grid and lets the user place the
six poses the task flows drive to (see ``task_fsm.TASK_FLOWS``): where
each task works, where the robot waits, and where it meets the user.
This module has the parts of that which need no ROS graph: turning a grid
into a PNG, and reading and writing the waypoint file.

Waypoints set on the page are written to the ``waypoints.yaml`` of a map
set (see ``map_sets``), beside the RTAB-Map database they belong to, not
into the package: map coordinates only mean something for one map.
``nav_goal`` and ``move_to_server`` read the same file (``waypoint_file``
in ``nav_goal.py``).
"""

import math
import os
from pathlib import Path
import struct
import zlib

from mlkdrg_control.task_fsm import LOCATION_STEPS, TABLE_WAYPOINTS, TASK_FLOWS
import numpy as np
import yaml

# Grey levels of the picture, as map_server writes its .pgm files.
FREE, OCCUPIED, UNKNOWN = 254, 0, 205

# The names the task flows use, in the order the page lists them.
WAYPOINT_LABELS = {
    'home': 'Home (initial pose)',
    'user_delivery': 'In front of the user',
    'box': 'Box',
    'table': 'Table',
    'table_left': 'Left table (gaze)',
    'table_right': 'Right table (gaze)',
    'light_switch': 'Light switch',
    'rubbish_bin': 'Rubbish bin',
}

HEADER = """\
# Named goals in the RTAB-Map "map" frame, set from the debug console's
# map (or by hand). x and y are metres, yaw_degrees is the heading the
# robot ends up facing. The values only mean anything for the map
# database they were placed in.
"""


def location_waypoints(pairs=TABLE_WAYPOINTS):
    """Return {location: waypoint} from 'location:waypoint' pairs."""
    found = {}
    for pair in pairs:
        location, _, waypoint = str(pair).partition(':')
        if location.strip() and waypoint.strip():
            found[location.strip()] = waypoint.strip()
    return found


def waypoint_table():
    """Return the page's waypoints: id, label and the tasks that use it."""
    used = {}
    for task, steps in TASK_FLOWS.items():
        for kind, target, _ in steps:
            if kind == 'NAVIGATE':
                used.setdefault(target, [])
                if task not in used[target]:
                    used[target].append(task)
    # A FETCH_TABLE at the table the user looked at drives to these.
    for task, source in LOCATION_STEPS.items():
        for waypoint in location_waypoints().values():
            if waypoint != source:
                used.setdefault(waypoint, [])
                if task not in used[waypoint]:
                    used[waypoint].append(task)
    names = list(WAYPOINT_LABELS) + sorted(set(used) - set(WAYPOINT_LABELS))
    return [
        {'id': name, 'label': WAYPOINT_LABELS.get(name, name),
         'used_by': used.get(name, [])}
        for name in names
    ]


def grid_png(width, height, data):
    """
    Return an occupancy grid as a greyscale PNG, north (+y) at the top.

    ``data`` is the grid's cells, row by row from the lowest y: -1 for
    unknown, otherwise 0 (free) to 100 (occupied).
    """
    cells = np.frombuffer(bytes(data), dtype=np.int8)
    if width <= 0 or height <= 0 or cells.size != width * height:
        raise ValueError('grid size does not match its data')
    image = np.full(cells.shape, UNKNOWN, dtype=np.uint8)
    known = cells >= 0
    level = np.clip(cells[known].astype(np.int32), 0, 100)
    image[known] = FREE - level * (FREE - OCCUPIED) // 100
    return _png(image.reshape(height, width))


def costmap_palette():
    """
    Return RViz's "costmap" colours as 256 (r, g, b, a) entries.

    The entry is the cell's value as an unsigned byte: 0 is free and
    transparent, 1 to 98 run from blue to red as the cost rises, 99 (the
    robot's centre would touch an obstacle) is cyan and 100 (an obstacle)
    is purple. Unknown (-1, so 255) is transparent: the map underneath
    already shows it.
    """
    palette = [(0, 0, 0, 0)] * 256
    for cost in range(1, 99):
        level = 255 * cost // 100
        palette[cost] = (level, 0, 255 - level, 255)
    palette[99] = (0, 255, 255, 255)
    palette[100] = (255, 0, 255, 255)
    return palette


def costmap_png(width, height, data):
    """
    Return a costmap as a PNG in RViz's costmap colours, north at the top.

    ``data`` is laid out as for :func:`grid_png`. Free and unknown cells
    are transparent, so the picture can be laid over the map.
    """
    cells = np.frombuffer(bytes(data), dtype=np.uint8)
    if width <= 0 or height <= 0 or cells.size != width * height:
        raise ValueError('grid size does not match its data')
    return _png(cells.reshape(height, width), costmap_palette())


def _png(rows, palette=None):
    """
    Encode rows of bytes, lowest y first, as a PNG with north at the top.

    Without a palette the bytes are grey levels; with one they are
    indexes into its (r, g, b, a) entries.
    """
    height, width = rows.shape
    # Each PNG row starts with its filter type; 0 is "none".
    raw = np.hstack(
        [np.zeros((height, 1), dtype=np.uint8), rows[::-1]]
    ).tobytes()

    def chunk(kind, body):
        return (struct.pack('>I', len(body)) + kind + body
                + struct.pack('>I', zlib.crc32(kind + body)))

    colour = 0 if palette is None else 3
    extra = b''
    if palette is not None:
        extra = (
            chunk(b'PLTE', bytes(v for entry in palette for v in entry[:3]))
            + chunk(b'tRNS', bytes(entry[3] for entry in palette))
        )
    return (
        b'\x89PNG\r\n\x1a\n'
        + chunk(b'IHDR',
                struct.pack('>IIBBBBB', width, height, 8, colour, 0, 0, 0))
        + extra
        + chunk(b'IDAT', zlib.compress(raw, 6))
        + chunk(b'IEND', b'')
    )


def load_waypoints(path):
    """
    Return the usable waypoints in a file as name -> x, y, yaw_degrees.

    A missing file or an entry that is not three finite numbers is left
    out rather than reported: the page shows it as not set.
    """
    try:
        document = yaml.safe_load(Path(path).read_text()) or {}
    except (OSError, yaml.YAMLError):
        return {}
    entries = document.get('waypoints') if isinstance(document, dict) else {}
    found = {}
    for name, entry in (entries or {}).items():
        try:
            values = [float(entry[key]) for key in ('x', 'y', 'yaw_degrees')]
        except (TypeError, KeyError, ValueError):
            continue
        if all(math.isfinite(value) for value in values):
            found[str(name)] = dict(zip(('x', 'y', 'yaw_degrees'), values))
    return found


def save_waypoint(path, name, pose, seed=None):
    """
    Set one waypoint in a file, or remove it when ``pose`` is None.

    ``pose`` is (x, y, yaw_degrees). The other waypoints in the file are
    kept. A file that does not exist yet starts from the waypoints in
    ``seed`` (the packaged file), so nothing defined there is lost.
    """
    path = Path(os.path.realpath(path))     # keep a symlink a symlink
    waypoints = load_waypoints(path if path.exists() else seed or path)
    if pose is None:
        waypoints.pop(name, None)
    else:
        x, y, yaw = (float(value) for value in pose)
        if not all(math.isfinite(value) for value in (x, y, yaw)):
            raise ValueError('a waypoint needs finite x, y and yaw_degrees')
        yaw = (yaw + 180.0) % 360.0 - 180.0
        waypoints[name] = {
            'x': round(x, 3), 'y': round(y, 3), 'yaw_degrees': round(yaw, 1),
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    text = HEADER + yaml.safe_dump(
        {'waypoints': waypoints}, sort_keys=False, default_flow_style=False
    )
    # Written whole or not at all: move_to_server may read it any time.
    scratch = path.with_name(path.name + '.tmp')
    scratch.write_text(text)
    os.replace(scratch, path)
    return waypoints
