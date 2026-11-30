"""Tests for turning a spoken command into a task."""

import json

from mlkdrg_control import task_parser

import pytest


def answer(**fields):
    """Return an LLM answer as JSON text."""
    data = {'understood': True, 'task_type': 'NONE', 'object_name': '',
            'description': '', 'reply': 'ok'}
    data.update(fields)
    return json.dumps(data)


def test_stop_never_reaches_the_llm():
    """Stop must work at once, with or without a network."""
    def ask(_text):
        raise AssertionError('the LLM was asked')

    assert task_parser.parse('Stop!', ask).kind == 'stop'
    assert task_parser.parse('please cancel that').kind == 'stop'


@pytest.mark.parametrize('text, task_type', [
    ('turn off the light', 'TURN_OFF_LIGHT'),
    ('switch the lights off please', 'TURN_OFF_LIGHT'),
    ('throw away the trash', 'THROW_TRASH'),
    ('take out the rubbish', 'THROW_TRASH'),
    ('get the pen from the box', 'FETCH_BOX'),
    ('bring me the phone on the table', 'FETCH_TABLE'),
])
def test_keyword_rules(text, task_type):
    """Without an LLM, keywords choose the task."""
    parsed = task_parser.parse(text)
    assert (parsed.kind, parsed.task_type) == ('task', task_type)
    assert parsed.source == 'rules'


def test_rules_pass_the_sentence_on_for_fetch_tasks():
    """Keywords cannot name the object, so the sentence is the description."""
    parsed = task_parser.parse('get the red pen from the box')
    assert parsed.object_name == ''
    assert parsed.description == 'get the red pen from the box'


def test_rules_do_not_turn_a_light_on_into_off():
    """The robot can only turn the light off."""
    assert task_parser.parse('turn on the light').kind == 'unknown'


def test_unrelated_text_is_not_a_task():
    """Small talk is not understood as a task."""
    assert task_parser.parse("what's the weather today").kind == 'unknown'


def test_llm_answer_becomes_a_task():
    """A valid LLM answer is used as given."""
    parsed = task_parser.parse(
        'get the throne from the table',
        lambda _text: answer(task_type='FETCH_TABLE', object_name='phone',
                             description='black'),
    )
    assert parsed == task_parser.Parsed(
        'task', 'FETCH_TABLE', 'phone', 'black', 'ok', 'llm'
    )


def test_llm_object_is_dropped_for_tasks_without_one():
    """Only fetch tasks carry an object."""
    parsed = task_parser.from_llm_json(
        answer(task_type='THROW_TRASH', object_name='bag')
    )
    assert (parsed.object_name, parsed.description) == ('', '')


def test_llm_not_understood():
    """The LLM may decline, with a question to ask the user."""
    parsed = task_parser.from_llm_json(
        answer(understood=False, reply='Box or table?')
    )
    assert (parsed.kind, parsed.reply) == ('unknown', 'Box or table?')


def test_llm_fetch_without_an_object_is_not_a_task():
    """A fetch task must say what to fetch."""
    parsed = task_parser.from_llm_json(answer(task_type='FETCH_BOX'))
    assert parsed.kind == 'unknown'


def test_llm_fetch_with_only_a_description_is_a_task():
    """A description alone ('the red one') is enough for the Task Manager."""
    parsed = task_parser.from_llm_json(
        answer(task_type='FETCH_TABLE', description='red'))
    assert (parsed.kind, parsed.object_name, parsed.description) == (
        'task', '', 'red')


@pytest.mark.parametrize('content', [
    'not json', '[]', answer(task_type='DANCE'),
])
def test_bad_llm_answers_are_rejected(content):
    """An answer outside the schema is an error, not a task."""
    with pytest.raises(ValueError):
        task_parser.from_llm_json(content)


def test_llm_failure_falls_back_to_rules(capsys):
    """A failing LLM must not lose a command the rules understand."""
    def ask(_text):
        raise RuntimeError('no connection')

    parsed = task_parser.parse('turn off the light', ask)
    assert (parsed.task_type, parsed.source) == ('TURN_OFF_LIGHT', 'rules')
    assert 'no connection' in capsys.readouterr().out


def test_no_api_key_means_no_llm(monkeypatch, capsys):
    """Without a key there is no asker, and the reason is printed."""
    monkeypatch.delenv('TEST_LLM_KEY', raising=False)
    provider = {'base_url': None, 'key_env': 'TEST_LLM_KEY', 'model': 'm'}
    assert task_parser.make_asker(provider) is None
    assert 'TEST_LLM_KEY' in capsys.readouterr().out


@pytest.mark.parametrize('text', ['done', "okay I've taken it", 'all set'])
def test_confirmation_while_waiting(text):
    """During a hand-over a confirmation sends the robot on its way."""
    def ask(_text):
        raise AssertionError('the LLM was asked')

    assert task_parser.parse(text, ask, waiting=True).kind == 'confirm'


def test_waiting_still_understands_stop_and_nothing_else():
    """Stop wins over a confirmation; a new task is not started."""
    assert task_parser.parse('stop, done', waiting=True).kind == 'stop'
    parsed = task_parser.parse('turn off the light', waiting=True)
    assert parsed.kind == 'unknown'


def test_asks_again_only_for_something_not_understood_while_listening():
    """Noise or unknown words keep the interaction open; the rest do not."""
    assert task_parser.should_ask_again('unknown', 'LISTENING')
    assert not task_parser.should_ask_again('task', 'LISTENING')
    assert not task_parser.should_ask_again('stop', 'LISTENING')
    # The Task Manager has stopped listening, or is in a hand-over.
    for state in ('IDLE', 'WAIT_LOAD', 'WAIT_TAKE', 'NAVIGATING', ''):
        assert not task_parser.should_ask_again('unknown', state)


def test_trace_records_the_llm_answer_and_its_failure():
    trace = {}
    answer = '{"understood": true, "task_type": "TURN_OFF_LIGHT"}'
    task_parser.parse('turn off the light', lambda text: answer, trace=trace)
    assert trace['llm_raw'] == answer
    assert 'llm_seconds' in trace and 'llm_error' not in trace

    def broken(text):
        raise RuntimeError('no network')

    trace = {}
    parsed = task_parser.parse('turn off the light', broken, trace=trace)
    assert parsed.source == 'rules'
    assert trace['llm_error'] == 'no network'

    trace = {}
    task_parser.parse('stop', broken, trace=trace)
    assert trace == {}


# ---- a task chosen by hand -------------------------------------------

def test_preset_is_the_task_whatever_was_said():
    """Neither the words nor the LLM are asked."""
    asked = []
    preset = task_parser.preset_task('THROW_TRASH')
    for text in ('turn off the light', ''):
        parsed = task_parser.parse(text, asked.append, preset=preset)
        assert (parsed.kind, parsed.task_type, parsed.source) == (
            'task', 'THROW_TRASH', 'manual')
    assert asked == []


def test_preset_still_obeys_stop_and_the_hand_over():
    preset = task_parser.preset_task('THROW_TRASH')
    assert task_parser.parse('stop now', preset=preset).kind == 'stop'
    parsed = task_parser.parse('done', waiting=True, preset=preset)
    assert parsed.kind == 'confirm'


def test_preset_fetch_always_has_something_to_fetch():
    """The Task Manager refuses a fetch with no object and no description."""
    named = task_parser.preset_task('FETCH_BOX', ' cup ')
    assert (named.object_name, named.description) == ('cup', '')
    unnamed = task_parser.preset_task('FETCH_TABLE')
    assert unnamed.object_name == '' and unnamed.description
    # Only a fetch has an object.
    assert task_parser.preset_task('TURN_OFF_LIGHT', 'cup').object_name == ''
    assert task_parser.preset_task('DANCE') is None
