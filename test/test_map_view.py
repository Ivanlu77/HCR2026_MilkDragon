"""Tests for the map picture and the waypoint file of the debug console."""

import struct
import threading
from types import SimpleNamespace
import zlib

from mlkdrg_control import map_sets, map_view, nav_goal
from mlkdrg_control.debug_console import DebugConsole
import pytest


def pixels(png):
    """Return (width, height, rows of grey levels) of a PNG from grid_png."""
    assert png[:8] == b'\x89PNG\r\n\x1a\n'
    width, height, depth, colour = struct.unpack('>IIBB', png[16:26])
    assert (depth, colour) == (8, 0)
    length = struct.unpack('>I', png[33:37])[0]
    assert png[37:41] == b'IDAT'
    raw = zlib.decompress(png[41:41 + length])
    rows = [raw[i * (width + 1):(i + 1) * (width + 1)] for i in range(height)]
    assert all(row[0] == 0 for row in rows)
    return width, height, [list(row[1:]) for row in rows]


def test_grid_png_puts_north_at_the_top():
    """The grid's first row is the lowest y, the picture's last row."""
    cells = [0, 100, -1,     # y = 0: free, occupied, unknown
             50, 0, 0]       # y = 1
    data = bytes(value & 0xff for value in cells)
    width, height, rows = pixels(map_view.grid_png(3, 2, data))
    assert (width, height) == (3, 2)
    assert rows[1] == [map_view.FREE, map_view.OCCUPIED, map_view.UNKNOWN]
    assert rows[0] == [127, map_view.FREE, map_view.FREE]


def test_grid_png_rejects_a_size_that_does_not_match():
    """A grid whose data is short is an error, not a skewed picture."""
    with pytest.raises(ValueError):
        map_view.grid_png(3, 2, bytes(5))


def test_waypoint_table_lists_every_place_the_tasks_drive_to():
    """The page offers every pose, each with the tasks using it."""
    table = {entry['id']: entry for entry in map_view.waypoint_table()}
    assert list(table) == [
        'home', 'user_delivery', 'box', 'table', 'table_left',
        'table_right', 'light_switch', 'rubbish_bin',
    ]
    # The tables a FETCH_TABLE goes to when the user looks at them.
    assert table['table_left']['used_by'] == ['FETCH_TABLE']
    assert table['table_right']['used_by'] == ['FETCH_TABLE']
    assert table['box']['used_by'] == ['FETCH_BOX']
    assert len(table['home']['used_by']) == 4
    assert 'TURN_OFF_LIGHT' not in table['user_delivery']['used_by']


def test_save_waypoint_keeps_the_others_and_starts_from_the_seed(tmp_path):
    """The first save copies the packaged waypoints, later ones add."""
    seed = tmp_path / 'packaged.yaml'
    seed.write_text('waypoints:\n  home: {x: 1, y: 2, yaw_degrees: 3}\n')
    path = tmp_path / 'ros' / 'waypoints.yaml'
    map_view.save_waypoint(path, 'box', (1.23456, -0.5, 270.0), seed=seed)
    map_view.save_waypoint(path, 'table', (2, 3, 45), seed=seed)
    assert map_view.load_waypoints(path) == {
        'home': {'x': 1.0, 'y': 2.0, 'yaw_degrees': 3.0},
        'box': {'x': 1.235, 'y': -0.5, 'yaw_degrees': -90.0},
        'table': {'x': 2.0, 'y': 3.0, 'yaw_degrees': 45.0},
    }
    # Navigation reads what the page wrote.
    assert nav_goal.load_waypoint(path, 'box') == (1.235, -0.5, -90.0)
    map_view.save_waypoint(path, 'box', None, seed=seed)
    assert sorted(map_view.load_waypoints(path)) == ['home', 'table']
    with pytest.raises(ValueError):
        map_view.save_waypoint(path, 'box', (float('nan'), 0, 0))


def test_load_waypoints_skips_what_it_cannot_use(tmp_path):
    """A missing file or a broken entry shows as not set."""
    assert map_view.load_waypoints(tmp_path / 'none.yaml') == {}
    path = tmp_path / 'w.yaml'
    path.write_text('waypoints:\n  a: {x: 1, y: 2}\n  b: nonsense\n'
                    '  c: {x: 1, y: 2, yaw_degrees: .nan}\n'
                    '  d: {x: 1, y: 2, yaw_degrees: 0}\n')
    assert list(map_view.load_waypoints(path)) == ['d']


def test_waypoint_file_prefers_configured_then_the_active_set(
    tmp_path, monkeypatch
):
    """Navigation reads the active map set's file as soon as it exists."""
    config = tmp_path / 'map_sets.yaml'
    config.write_text(f'active: lab\nroot: {tmp_path}\n')
    real = map_sets.load
    monkeypatch.setattr(map_sets, 'load', lambda _=None: real(config))
    assert nav_goal.waypoint_file().endswith('config/waypoints.yaml')
    chosen = map_sets.prepare()
    assert chosen['name'] == 'lab'
    assert nav_goal.waypoint_file() == chosen['waypoints']
    assert nav_goal.waypoint_file('/some/where.yaml') == '/some/where.yaml'


def test_map_sets_are_folders_with_a_map_and_its_waypoints(tmp_path):
    """A name gives a folder; the config names the one used by default."""
    config = tmp_path / 'map_sets.yaml'
    config.write_text(f'active: 1\nroot: {tmp_path}/maps\n')
    first = map_sets.resolve('', config)
    assert first == {
        'name': '1', 'folder': f'{tmp_path}/maps/1',
        'database': f'{tmp_path}/maps/1/map.db',
        'waypoints': f'{tmp_path}/maps/1/waypoints.yaml',
    }
    assert map_sets.resolve(2, config)['folder'] == f'{tmp_path}/maps/2'
    assert map_sets.names(config) == []
    for bad in ('../1', 'a b', 'x/y'):
        with pytest.raises(ValueError):
            map_sets.resolve(bad, config)


def test_a_new_map_set_starts_with_the_packaged_waypoints(tmp_path):
    """Preparing a set makes its folder and never overwrites its points."""
    config = tmp_path / 'map_sets.yaml'
    config.write_text(f'active: 1\nroot: {tmp_path}/maps\n')
    packaged = tmp_path / 'packaged.yaml'
    packaged.write_text('waypoints:\n  home: {x: 0, y: 0, yaw_degrees: 0}\n')
    chosen = map_sets.prepare('2', config, packaged)
    assert list(map_view.load_waypoints(chosen['waypoints'])) == ['home']
    map_view.save_waypoint(chosen['waypoints'], 'box', (1, 2, 3))
    map_sets.prepare('2', config, packaged)
    assert sorted(map_view.load_waypoints(chosen['waypoints'])) == [
        'box', 'home',
    ]
    assert map_sets.names(config) == ['2']
    # A missing or broken config falls back to set 1 in the workspace.
    active, root = map_sets.load(tmp_path / 'none.yaml')
    assert active == '1' and root.name == 'map_sets'


def test_console_only_saves_known_names_and_real_numbers(tmp_path):
    """The page cannot write other names or broken poses to the file."""
    path = tmp_path / 'waypoints.yaml'
    notes = []
    console = SimpleNamespace(
        _waypoint_files=lambda: (str(path), ''),
        _note=lambda level, text: notes.append(text),
    )
    save = DebugConsole.waypoint.__get__(console)
    assert save({'name': 'kitchen', 'x': 0, 'y': 0, 'yaw_degrees': 0}) == {
        'ok': False, 'error': 'UNKNOWN_WAYPOINT',
    }
    assert not save({'name': 'box', 'x': '1', 'y': 0, 'yaw_degrees': 0})['ok']
    assert not path.exists()
    assert save({'name': 'box', 'x': 1.5, 'y': -2, 'yaw_degrees': 90})['ok']
    assert map_view.load_waypoints(path)['box']['yaw_degrees'] == 90.0
    assert save({'name': 'box', 'clear': True})['ok']
    assert map_view.load_waypoints(path) == {} and len(notes) == 2


def test_costmap_png_uses_the_rviz_costmap_colours():
    """Free and unknown are transparent; obstacles are purple."""
    cells = [0, 100, 99, -1, 50, 1]
    png = map_view.costmap_png(6, 1, bytes(v & 0xff for v in cells))
    assert png[25] == 3                     # colour type: palette
    plte = png.index(b'PLTE') + 4
    trns = png.index(b'tRNS') + 4
    idat = png.index(b'IDAT')
    length = struct.unpack('>I', png[idat - 4:idat])[0]
    row = zlib.decompress(png[idat + 4:idat + 4 + length])
    assert list(row) == [0, 0, 100, 99, 255, 50, 1]     # filter, then cells

    def colour(index):
        return tuple(png[plte + 3 * index:plte + 3 * index + 3]) + (
            png[trns + index],
        )

    assert colour(0)[3] == 0 and colour(255)[3] == 0
    assert colour(100) == (255, 0, 255, 255)
    assert colour(99) == (0, 255, 255, 255)
    assert colour(1)[2] > colour(1)[0] and colour(98)[0] > colour(98)[2]
    assert colour(50) == (127, 0, 128, 255)


def test_the_set_chosen_on_the_page_becomes_the_default(tmp_path):
    """Choosing a set is remembered beside the sets, over the config."""
    config = tmp_path / 'map_sets.yaml'
    config.write_text(f'active: 1\nroot: {tmp_path}/maps\n')
    map_sets.prepare('1', config)
    second = map_sets.prepare('2', config)
    assert map_sets.resolve('', config)['name'] == '1'
    map_sets.set_active('2', config)
    assert map_sets.resolve('', config)['name'] == '2'
    assert map_sets.name_of(second['waypoints'], config) == '2'
    assert map_sets.name_of('/somewhere/else/waypoints.yaml', config) == ''
    with pytest.raises(ValueError):
        map_sets.set_active('3', config)


def go_console(tmp_path, state='IDLE', move_to=True, slots=()):
    """Return a console stand-in that can be asked to drive to a pose."""
    path = tmp_path / 'waypoints.yaml'
    map_view.save_waypoint(path, 'box', (1, 2, 3))
    map_view.save_waypoint(path, 'bin', (4, 5, 6))
    sent = []
    console = SimpleNamespace(
        lock=threading.Lock(), going=None, go_count=0, sent=sent,
        status=SimpleNamespace(state=state),
        submit_client=SimpleNamespace(service_is_ready=lambda: True),
        move_to=SimpleNamespace(
            server_is_ready=lambda: move_to,
            send_goal_async=lambda goal, feedback_callback=None: (
                sent.append(goal),
                SimpleNamespace(add_done_callback=lambda _: None),
            )[1],
        ),
        _waypoint_files=lambda: (str(path), ''),
        _note=lambda level, text: None,
        prerequisites=lambda: {'slots': list(slots)},
    )
    for name in ('go', '_task_running', '_align_slot'):
        setattr(console, name, getattr(DebugConsole, name).__get__(console))
    return console


def test_go_sends_the_waypoint_to_the_move_to_server(tmp_path):
    """Go drives to a set pose as a task would, one drive at a time."""
    console = go_console(tmp_path)
    assert console.go({'name': 'table'})['error'] == 'WAYPOINT_NOT_SET'
    assert console.go({'name': 'box'}) == {'ok': True}
    goal = console.sent[0]
    assert (goal.target_type, goal.waypoint) == ('WAYPOINT', 'box')
    assert console.go({'name': 'box'})['error'] == 'ALREADY_GOING'
    # Stop before the goal was accepted: remembered, cancelled on accept.
    assert console.go({'stop': True}) == {'ok': True}
    assert console.going['stopping'] and len(console.sent) == 1


def test_go_is_refused_while_a_task_runs_or_without_the_server(tmp_path):
    """The page must not fight a running task for the base."""
    busy = go_console(tmp_path, state='NAVIGATING')
    assert busy.go({'name': 'box'})['error'] == 'BUSY'
    absent = go_console(tmp_path, move_to=False)
    assert absent.go({'name': 'box'})['error'] == 'MOVE_TO_UNAVAILABLE'
    assert not busy.sent and not absent.sent


def test_new_survey_sets_the_old_map_and_waypoints_aside(tmp_path):
    """A fresh survey keeps the old files, out of the set's folder."""
    config = tmp_path / 'sets.yaml'
    config.write_text(f'active: "1"\nroot: {tmp_path / "maps"}\n')
    packaged = tmp_path / 'packaged.yaml'
    packaged.write_text('waypoints:\n  home: {x: 0, y: 0, yaw_degrees: 0}\n')
    chosen = map_sets.prepare('1', config, packaged)
    # Nothing surveyed yet: nothing to set aside.
    assert map_sets.set_aside('1', config) is None
    database = tmp_path / 'maps' / '1' / 'map.db'
    database.write_bytes(b'old map')
    map_view.save_waypoint(chosen['waypoints'], 'box', (1, 2, 3))

    kept = map_sets.set_aside('1', config, stamp='2026-11-18_150000')
    assert kept == tmp_path / 'maps' / '.old' / '1_2026-11-18_150000'
    assert (kept / 'map.db').read_bytes() == b'old map'
    assert 'box' in map_view.load_waypoints(kept / 'waypoints.yaml')
    assert not database.exists()
    # The kept files are not offered as a map set.
    assert map_sets.names(config) == ['1']
    # The set starts again with only the packaged waypoints.
    map_sets.prepare('1', config, packaged)
    assert sorted(map_view.load_waypoints(chosen['waypoints'])) == ['home']


class Pending:
    """A future whose done-callbacks run when the test resolves it."""

    def __init__(self):
        self.callbacks = []

    def add_done_callback(self, callback):
        self.callbacks.append(callback)

    def resolve(self, value):
        for callback in self.callbacks:
            callback(SimpleNamespace(result=lambda: value))


class FakeActionClient:
    """Records goals; the test accepts them and hands back results."""

    def __init__(self):
        self.goals, self.accepts = [], []

    def server_is_ready(self):
        return True

    def send_goal_async(self, goal, feedback_callback=None):
        self.goals.append(goal)
        accepted = Pending()
        self.accepts.append(accepted)
        return accepted

    def finish(self, success=True, error=''):
        """Accept the last goal and end it with this result."""
        done = Pending()
        handle = SimpleNamespace(
            accepted=True, get_result_async=lambda: done,
            cancel_goal_async=lambda: None)
        self.accepts[-1].resolve(handle)
        done.resolve(SimpleNamespace(
            result=SimpleNamespace(success=success, error=error)))


def test_go_fine_positions_where_the_object_and_distance_are_known(tmp_path):
    """After the drive, the base lines up on the place's object."""
    slots = [
        {'slot': 'box', 'ready': True, 'depth_m': 0.4},
        {'slot': 'bin', 'ready': False, 'depth_m': None},
    ]
    console = go_console(tmp_path, slots=slots)
    console.move_to, console.approach = FakeActionClient(), FakeActionClient()

    assert console.go({'name': 'box'}) == {'ok': True}
    assert console.going['align']
    console.move_to.finish()
    assert console.going['stage'] == 'ALIGNING' and not console.going['done']
    assert console.approach.goals[0].waypoint == 'box'
    console.approach.finish()
    assert console.going['done'] and console.going['error'] == ''

    # A place the detector cannot serve: the drive alone.
    assert console.go({'name': 'bin'}) == {'ok': True}
    console.move_to.finish()
    assert console.going['done'] and len(console.approach.goals) == 1

    # Asked not to, or the object lost: said so.
    assert console.go({'name': 'box', 'align': False}) == {'ok': True}
    console.move_to.finish()
    assert console.going['done'] and len(console.approach.goals) == 1
    console.go({'name': 'box'})
    console.move_to.finish()
    console.approach.finish(success=False, error='OBJECT_LOST')
    assert console.going['error'] == 'fine positioning: OBJECT_LOST'


def test_location_waypoints_reads_location_waypoint_pairs():
    """'location:waypoint' pairs, the Task Manager's table_waypoints."""
    assert map_view.location_waypoints() == {
        'left': 'table_left', 'middle': 'table', 'right': 'table_right'}
    assert map_view.location_waypoints(['a:b', 'bad', ':x']) == {'a': 'b'}
