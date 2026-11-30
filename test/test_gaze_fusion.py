"""Tests for joining gaze with the spoken command."""

import json

from mlkdrg_control.gaze_fusion import (
    decide, dwell, fuse, hinted_ask, llm_hint, look_expired, region_of,
    trusted_facing,
)
from mlkdrg_control.task_parser import Parsed


def samples(*tables, start=100.0, step=0.1, via_robot=False):
    """One sample per table id (None: no answer that frame)."""
    return [{'time': start + i * step, 'table': table,
             'via_robot': via_robot}
            for i, table in enumerate(tables)]


def test_decide_takes_the_table_looked_at_most():
    result = decide(samples('left', 'left', None, 'left', 'table'))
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
    unsure = decide(samples('left', 'right', 'box', None, None, 'left'))
    assert unsure['error'] == 'UNSURE' and not unsure['found']


def test_decide_flags_a_ray_through_the_robot():
    result = decide(samples('table', 'table', 'table', via_robot=True))
    assert result['found'] and result['via_robot']


def looking_at(region):
    """Return a clear answer from /gaze/decide."""
    return decide(samples(region, region, region))


def test_a_spoken_fetch_stays_as_said():
    """Words win: the eyes on the other fetch region only make a note."""
    table = Parsed('task', 'FETCH_TABLE', 'cup', '', 'ok', 'llm')
    assert fuse(table, 'the cup from the table', looking_at('table')) \
        == (table, False, '')
    same, by_gaze, note = fuse(table, 'the cup from the table',
                               looking_at('box'))
    assert same is table and not by_gaze
    assert note == 'words chose table, eyes on box'
    box = Parsed('task', 'FETCH_BOX', 'cup')
    assert fuse(box, 'the cup in the box', looking_at('table'))[2] \
        == 'words chose box, eyes on table'


def test_a_fetch_without_a_place_takes_the_region_looked_at():
    """A fetch verb without a place ('bring me that') takes the look."""
    parsed = Parsed('unknown', reply='Box or table?', source='llm')
    task, by_gaze, note = fuse(parsed, 'bring me that', looking_at('table'))
    assert task.kind == 'task' and task.task_type == 'FETCH_TABLE'
    assert task.description == 'bring me that'
    assert task.reply == 'Fetching it from the table.'
    assert by_gaze and 'table' in note
    task, by_gaze, _ = fuse(parsed, 'grab that one', looking_at('box'))
    assert task.task_type == 'FETCH_BOX' and by_gaze
    assert task.reply == 'Fetching it from the box.'


def test_a_look_at_the_light_or_the_bin_changes_no_command():
    """Looking at left or right never changes what was said."""
    unknown = Parsed('unknown', reply='Box or table?')
    for region in ('left', 'right'):
        assert fuse(unknown, 'bring me that', looking_at(region)) \
            == (unknown, False, '')
        table = Parsed('task', 'FETCH_TABLE', 'cup')
        assert fuse(table, 'the cup', looking_at(region)) \
            == (table, False, '')


def test_without_gaze_nothing_changes():
    """No clear look: the command stays as understood."""
    unknown = Parsed('unknown', reply='Box or table?')
    assert fuse(unknown, 'bring me that', None) == (unknown, False, '')
    unsure = decide(samples('table', 'box', None, None))
    assert fuse(unknown, 'bring me that', unsure) == (unknown, False, '')
    table = Parsed('task', 'FETCH_TABLE', 'cup')
    assert fuse(table, 'the cup from the table', None) == (table, False, '')


def test_other_commands_ignore_gaze():
    """Only an unplaced fetch is changed by the look."""
    gaze = looking_at('table')
    for parsed in (Parsed('task', 'TURN_OFF_LIGHT'),
                   Parsed('task', 'THROW_TRASH'),
                   Parsed('stop'), Parsed('unknown')):
        assert fuse(parsed, 'hello there', gaze) == (parsed, False, '')


def test_region_of_names_the_fetch_regions():
    """Each fetch task has its region; other tasks have none."""
    assert region_of('FETCH_TABLE') == 'table'
    assert region_of('FETCH_BOX') == 'box'
    assert region_of('TURN_OFF_LIGHT') == ''


def test_llm_hint_only_for_a_fetch_region():
    """The LLM hears of the look only at table or box."""
    assert llm_hint(None) == ''
    assert llm_hint(decide([])) == ''
    assert llm_hint(looking_at('left')) == ''
    assert llm_hint(looking_at('right')) == ''
    assert 'use FETCH_TABLE' in llm_hint(looking_at('table'))
    assert 'use FETCH_BOX' in llm_hint(looking_at('box'))


def test_asking_without_a_fetch_verb_takes_the_look():
    """'I want that one' or 'can I have that' asks for the looked-at item."""
    parsed = Parsed('unknown', source='llm')
    for text in ('I want that one', 'can I have that', 'I need it',
                 "I'd like that please", 'that one', 'the red one over there',
                 'the small green one'):
        task, by_gaze, _ = fuse(parsed, text, looking_at('box'))
        assert task.task_type == 'FETCH_BOX' and by_gaze, text
    # Not asking for anything, refusing, another task or a place said:
    # still not understood.
    for text in ('hello there', 'not that one', "I don't need that",
                 'I need a minute', 'I want to go home', 'not the red one',
                 'I want you to turn on the light',
                 'get the cup from the crate', 'a pen from the boxes'):
        task, by_gaze, _ = fuse(parsed, text, looking_at('table'))
        assert task.kind == 'unknown' and not by_gaze, text


def test_a_hinted_llm_that_declined_a_refusal_stays_declined():
    """A refusal the LLM did not take as a fetch stays not understood."""
    parsed = Parsed('unknown', reply='Okay, nothing then.', source='llm')
    for text in ("I don't need that anymore", 'not that one', 'never mind'):
        task, by_gaze, _ = fuse(parsed, text, looking_at('table'),
                                hinted=True)
        assert task.kind == 'unknown' and not by_gaze, text
    # A plain request the LLM missed still takes the look.
    task, by_gaze, _ = fuse(parsed, 'that one please', looking_at('box'),
                            hinted=True)
    assert task.task_type == 'FETCH_BOX' and by_gaze


def test_hinted_ask_without_an_llm_or_a_fetch_look():
    """No LLM stays None; the hint is only added for table or box."""
    assert hinted_ask(None, looking_at('table'), 'that') is None
    sent = []

    def ask(command):
        sent.append(command)
        return '{}'

    for gaze in (None, decide([]), looking_at('left'), looking_at('right')):
        assert hinted_ask(ask, gaze, 'that') is ask
    assert hinted_ask(ask, looking_at('table'), "I don't need that") is ask
    for region in ('table', 'box'):
        hinted_ask(ask, looking_at(region), 'that')('give that to me')
        assert sent[-1].startswith('give that to me')
        assert llm_hint(looking_at(region)) in sent[-1]


def test_hinted_ask_fills_the_description_of_a_bare_fetch():
    """A hinted fetch with no object or description gets the words."""
    answer = {'understood': True, 'task_type': 'FETCH_TABLE',
              'object_name': '', 'description': '', 'reply': 'Okay.'}
    ask = hinted_ask(lambda c: json.dumps(answer), looking_at('table'),
                     'give that to me')
    assert json.loads(ask('give that to me'))['description'] == (
        'give that to me')
    # A stand-in object name is no object: the words describe it.
    vague = dict(answer, object_name='object')
    ask = hinted_ask(lambda c: json.dumps(vague), looking_at('table'),
                     'I want that one')
    got = json.loads(ask('I want that one'))
    assert (got['object_name'], got['description']) == ('', 'I want that one')
    # Nothing named, described or asked for: not a fetch after all.
    ask = hinted_ask(lambda c: json.dumps(answer), looking_at('table'),
                     'I need a minute')
    assert json.loads(ask('I need a minute'))['understood'] is False
    # A named object, another task or no JSON comes back as it was.
    named = dict(answer, object_name='cup')
    ask = hinted_ask(lambda c: json.dumps(named), looking_at('table'), 'x')
    assert json.loads(ask('x')) == named
    ask = hinted_ask(lambda c: 'oops', looking_at('table'), 'x')
    assert ask('x') == 'oops'


def test_an_llm_fetch_from_the_look_counts_as_gaze():
    """The hinted LLM chose the look's fetch: by gaze, unless words said."""
    parsed = Parsed('task', 'FETCH_TABLE', '', 'red', 'Okay.', 'llm')
    _, by_gaze, note = fuse(parsed, 'the red one', looking_at('table'),
                            hinted=True)
    assert by_gaze and 'LLM' in note
    _, by_gaze, _ = fuse(parsed, 'the red one on the table',
                         looking_at('table'), hinted=True)
    assert not by_gaze
    _, by_gaze, _ = fuse(parsed, 'the red one', looking_at('table'))
    assert not by_gaze


def test_facing_turns_clockwise_for_a_right_turn():
    from mlkdrg_control.gaze_fusion import facing_from_yaw
    assert facing_from_yaw(0.0, 0.0, 180.0) == 180.0
    # Turning left (yaw grows) turns the facing anticlockwise.
    assert facing_from_yaw(30.0, 0.0, 180.0) == 150.0
    assert facing_from_yaw(-90.0, 0.0, 180.0) == 270.0
    assert facing_from_yaw(170.0, -170.0, 0.0) == 20.0


def test_table_line_says_where_the_fetch_came_from():
    """The console's "Table:" line: region and words/gaze/default."""
    from mlkdrg_control.voice_node import table_line
    assert table_line('FETCH_TABLE') == 'table | words'
    assert table_line('FETCH_BOX', by_gaze=True) == 'box | gaze'
    assert table_line('FETCH_TABLE', source='manual') == 'table | default'


TASK_TABLES = ('left', 'right', 'table', 'box')


def test_dwell_needs_two_seconds_on_one_table():
    assert dwell(samples(*['left'] * 21), TASK_TABLES) == ('left', 2.0)
    assert dwell(samples(*['right'] * 20), TASK_TABLES) == (None, 1.9)


def test_dwell_takes_the_first_table_held_long_enough():
    looks = ['right'] * 10 + ['left'] * 25 + ['right'] * 30
    assert dwell(samples(*looks), TASK_TABLES)[0] == 'left'


def test_dwell_another_table_breaks_the_run():
    looks = ['left'] * 15 + ['box'] + ['left'] * 15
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
    assert dwell(samples(*['robot'] * 30), TASK_TABLES) == (None, 0.0)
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
                  ('table', 'head', 20.0), ('left', 'gaze', 35.0),
                  ('left', 'gaze', 40.0)])]
    line = session_summary(frames)
    assert line.startswith('5 frames in 2.0 s (2.0 fps); left 2, ')
    assert 'lost 1' in line and 'none 1' in line and 'table 1' in line
    assert 'from eyes 2, head 2' in line
    assert 'yaw from camera +35' in line
    assert 'person at x -5' in line
    assert session_summary(frames, start=200.0) == 'no frames'
