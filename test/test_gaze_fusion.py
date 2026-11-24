"""Tests for joining gaze with the spoken command."""

from mlkdrg_control.gaze_fusion import (
    decide, dwell, fuse, llm_hint, look_expired, trusted_facing,
    words_location,
)
from mlkdrg_control.task_parser import Parsed


def samples(*tables, start=100.0, step=0.1, via_robot=False):
    """One sample per table id (None: no answer that frame)."""
    return [{'time': start + i * step, 'table': table,
             'via_robot': via_robot}
            for i, table in enumerate(tables)]


def test_decide_takes_the_table_looked_at_most():
    result = decide(samples('left', 'left', None, 'left', 'middle'))
    assert result['found'] and result['table'] == 'left'
    assert result['share'] == 0.6 and result['frames'] == 5


def test_decide_only_counts_the_window():
    frames = samples('right', 'right', 'right', 'left', 'left', 'left',
                     'left')
    assert decide(frames, start=100.25)['table'] == 'left'
    assert decide(frames, end=100.15)['table'] == ''  # too few frames
    assert decide(frames, end=100.15, min_frames=2)['table'] == 'right'


def test_decide_reports_why_nothing_was_found():
    assert decide([])['error'] == 'NO_FRAMES'
    assert decide(samples(None, None, None))['error'] == 'NO_TABLE'
    unsure = decide(samples('left', 'right', 'middle', None, None, 'left'))
    assert unsure['error'] == 'UNSURE' and not unsure['found']


def test_decide_flags_a_ray_through_the_robot():
    result = decide(samples('middle', 'middle', 'middle', via_robot=True))
    assert result['found'] and result['via_robot']


def test_words_name_a_table_only_with_the_word_table():
    assert words_location('get the cup from the left table') == 'left'
    assert words_location('the one on the centre desk') == 'middle'
    assert words_location('turn right') == ''
    assert words_location('the right one') == ''
    assert words_location('the table right now') == ''
    assert words_location('left or right table') == ''


def test_fetch_table_goes_where_the_user_looked():
    parsed = Parsed('task', 'FETCH_TABLE', 'cup', '', 'ok', 'llm')
    gaze = decide(samples('right', 'right', 'right'))
    same, location, how = fuse(parsed, 'bring me the cup', gaze)
    assert same is parsed and location == 'right' and 'looked' in how


def test_words_win_over_the_eyes():
    parsed = Parsed('task', 'FETCH_TABLE', 'cup', '', 'ok', 'llm')
    gaze = decide(samples('right', 'right', 'right'))
    _, location, how = fuse(parsed, 'the cup on the left table', gaze)
    assert location == 'left' and 'eyes on right' in how


def test_a_fetch_without_a_place_becomes_fetch_table():
    parsed = Parsed('unknown', reply='Box or table?', source='llm')
    gaze = decide(samples('left', 'left', 'left'))
    task, location, how = fuse(parsed, 'bring me that', gaze)
    assert task.kind == 'task' and task.task_type == 'FETCH_TABLE'
    assert task.description == 'bring me that'
    assert location == 'left' and how


def test_without_gaze_nothing_changes():
    unknown = Parsed('unknown', reply='Box or table?')
    assert fuse(unknown, 'bring me that', None) == (unknown, '', '')
    unsure = decide(samples('left', 'right', None, None))
    assert fuse(unknown, 'bring me that', unsure) == (unknown, '', '')
    table = Parsed('task', 'FETCH_TABLE', 'cup')
    assert fuse(table, 'the cup from the table', None) == (table, '', '')


def test_other_tasks_ignore_gaze():
    gaze = decide(samples('left', 'left', 'left'))
    for parsed in (Parsed('task', 'FETCH_BOX', 'cup'),
                   Parsed('task', 'TURN_OFF_LIGHT'),
                   Parsed('stop'), Parsed('unknown')):
        assert fuse(parsed, 'hello there', gaze) == (parsed, '', '')


def test_llm_hint_only_with_an_answer():
    assert llm_hint(None) == ''
    assert llm_hint(decide([])) == ''
    assert 'left table' in llm_hint(decide(samples('left', 'left', 'left')))


def test_facing_turns_clockwise_for_a_right_turn():
    from mlkdrg_control.gaze_fusion import facing_from_yaw
    assert facing_from_yaw(0.0, 0.0, 180.0) == 180.0
    # Turning left (yaw grows) turns the facing anticlockwise.
    assert facing_from_yaw(30.0, 0.0, 180.0) == 150.0
    assert facing_from_yaw(-90.0, 0.0, 180.0) == 270.0
    assert facing_from_yaw(170.0, -170.0, 0.0) == 20.0


def test_table_line_says_where_the_table_came_from():
    """The console's "Table:" line: location and words/gaze/default."""
    from mlkdrg_control.voice_node import table_line
    found = {'found': True, 'table': 'left'}
    assert table_line('the cup on the left table', 'left', found) \
        == 'left | words'
    assert table_line('bring me that', 'left', found) == 'left | gaze'
    assert table_line('the cup from the table', '', None) \
        == 'middle | default'


TASK_TABLES = ('left', 'right')


def test_dwell_needs_two_seconds_on_one_table():
    assert dwell(samples(*['left'] * 21), TASK_TABLES) == ('left', 2.0)
    assert dwell(samples(*['right'] * 20), TASK_TABLES) == (None, 1.9)


def test_dwell_takes_the_first_table_held_long_enough():
    looks = ['right'] * 10 + ['left'] * 25 + ['right'] * 30
    assert dwell(samples(*looks), TASK_TABLES)[0] == 'left'


def test_dwell_another_table_breaks_the_run():
    looks = ['left'] * 15 + ['middle'] + ['left'] * 15
    assert dwell(samples(*looks), TASK_TABLES) == (None, 1.4)


def test_dwell_bridges_a_blink_but_not_a_long_gap():
    blink = ['left'] * 10 + [None] * 3 + ['left'] * 10
    assert dwell(samples(*blink), TASK_TABLES) == ('left', 2.0)
    away = ['left'] * 10 + [None] * 8 + ['left'] * 10
    assert dwell(samples(*away), TASK_TABLES)[0] is None


def test_dwell_at_a_low_frame_rate():
    # Measured on the robot under load: about 1.6 fps, 12 s on the left
    # table never added up before (every gap was over 0.5 s).
    steps = [0.6, 0.65, 0.7, 0.6, 0.62]
    slow = [{'time': 100.0 + sum(steps[j % 5] for j in range(i)),
             'table': 'left'} for i in range(10)]
    table, held = dwell(slow, TASK_TABLES)
    assert table == 'left' and held >= 2.0
    # One lost frame at that rate is still a blink...
    blink = samples(*['left'] * 3 + [None] + ['left'] * 3, step=0.6)
    assert dwell(blink, TASK_TABLES)[0] == 'left'
    # ...but looking away for several frames still breaks the run.
    away = samples(*['left'] * 3 + [None] * 4 + ['left'] * 3, step=0.6)
    assert dwell(away, TASK_TABLES)[0] is None


def test_dwell_ignores_other_tables_and_earlier_frames():
    assert dwell(samples(*['middle'] * 30), TASK_TABLES) == (None, 0.0)
    frames = samples(*['right'] * 30)
    assert dwell(frames, TASK_TABLES, start=101.5)[0] is None
    assert dwell(frames, TASK_TABLES, start=100.5) == ('right', 2.0)


def test_look_time_counts_from_the_camera_watching():
    # Camera took 8.9 s to open: the 15 s to look start then.
    assert not look_expired(20.0, 0.0, None, 15.0, 28.0)
    assert not look_expired(20.0, 0.0, 8.9, 15.0, 28.0)
    assert look_expired(24.0, 0.0, 8.9, 15.0, 28.0)
    # Never past the whole limit, open or not.
    assert look_expired(28.0, 0.0, None, 15.0, 28.0)
    assert look_expired(28.0, 0.0, 20.0, 15.0, 28.0)


def test_heading_far_from_home_without_a_turn_is_drift():
    # Seen on the robot: +76 deg in map with home +4, no turn asked.
    facing, turned, trusted = trusted_facing(76.0, 4.0, 180.0, False, 30.0)
    assert (facing, round(turned), trusted) == (180.0, 72, False)
    # A small offset without a turn is believed.
    facing, _, trusted = trusted_facing(11.0, 4.0, 180.0, False, 30.0)
    assert trusted and round(facing) == 173
    # After a turn toward the user TF is used even far from home.
    facing, _, trusted = trusted_facing(76.0, 4.0, 180.0, True, 30.0)
    assert trusted and round(facing) == 108
    # Wrapping: -178 and +178 are 4 deg apart.
    assert trusted_facing(-178.0, 178.0, 180.0, False, 30.0)[2]


def test_session_summary_counts_tables_and_where_the_person_was():
    from mlkdrg_control.gaze_fusion import session_summary
    frames = [{'time': 100.0 + i * 0.5, 'table': table, 'source': source,
               'yaw': yaw, 'person': [-5.0, -80.0]}
              for i, (table, source, yaw) in enumerate([
                  (None, 'lost', None), (None, 'head', 10.0),
                  ('middle', 'head', 20.0), ('left', 'gaze', 35.0),
                  ('left', 'gaze', 40.0)])]
    line = session_summary(frames)
    assert line.startswith('5 frames in 2.0 s (2.0 fps); left 2, ')
    assert 'lost 1' in line and 'none 1' in line and 'middle 1' in line
    assert 'from eyes 2, head 2' in line
    assert 'yaw from camera +35' in line
    assert 'person at x -5' in line
    assert session_summary(frames, start=200.0) == 'no frames'
