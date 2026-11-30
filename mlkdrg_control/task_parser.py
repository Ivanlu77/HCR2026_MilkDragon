"""
Turn a transcribed voice command into a task for the Task Manager.

The result is one of the task types in the interface spec
(``FETCH_BOX``, ``FETCH_TABLE``, ``TURN_OFF_LIGHT``, ``THROW_TRASH``), a
stop request, or "not understood". No ROS imports.

"Stop" must work at once and without a network, so it never goes to the
LLM. Everything else goes to the LLM when one is available, because the
text comes from speech recognition and may contain mis-heard words; if
there is no LLM or it fails, simple keyword rules are used instead.
"""

from dataclasses import dataclass
import json
import os
import re
import time

TASK_TYPES = ('FETCH_BOX', 'FETCH_TABLE', 'TURN_OFF_LIGHT', 'THROW_TRASH')
STOP_WORDS = re.compile(
    r'\b(stop|halt|freeze|emergency|cancel)\b', re.IGNORECASE
)
LIGHT = re.compile(r'\b(lights?|lamps?)\b', re.IGNORECASE)
TRASH = re.compile(
    r'\b(trash|rubbish|garbage|waste|litter)\b', re.IGNORECASE
)
# Said after loading or emptying the tray, to send the robot on its way.
CONFIRM_WORDS = re.compile(
    r'\b(done|finished|ready|go|okay|ok|taken|took|got it|thanks|thank you'
    r'|finish|loaded|all set|continue)\b', re.IGNORECASE
)
BOX = re.compile(r'\bbox\b', re.IGNORECASE)
TABLE = re.compile(r'\b(table|desk)\b', re.IGNORECASE)

SYSTEM_PROMPT = """You turn one spoken command for a home robot into one task.

The robot can do exactly four tasks:
- FETCH_BOX: take an object out of the box and bring it to the user
- FETCH_TABLE: take an object from the table and bring it to the user
- TURN_OFF_LIGHT: go to the light switch and turn the light off
- THROW_TRASH: carry the rubbish on its tray to the bin

The command text comes from speech recognition and can contain mis-heard
words. Read it as what the user most likely said in this setting (for
example "throne" is probably "phone", "turn of the lied" is probably
"turn off the light").

For the two fetch tasks set object_name to the object in snake_case (for
example "medicine_bottle") and description to any features the user gave
(colour, label, size), or "". For the other tasks both are "".

If the user wants something fetched but does not say whether it is in the
box or on the table, or the command is not one of the four tasks, set
understood to false and task_type to "NONE", and use reply to ask a short
question. The robot cannot turn a light on. Otherwise reply is a short
confirmation the robot can say out loud.

Answer with JSON only, in this shape:
{"understood": true, "task_type": "FETCH_TABLE", "object_name": "pen",
 "description": "red", "reply": "..."}"""

TASK_SCHEMA = {
    'type': 'object',
    'properties': {
        'understood': {'type': 'boolean'},
        'task_type': {'type': 'string', 'enum': list(TASK_TYPES) + ['NONE']},
        'object_name': {'type': 'string'},
        'description': {'type': 'string'},
        'reply': {'type': 'string'},
    },
    'required': ['understood', 'task_type', 'object_name', 'description',
                 'reply'],
    'additionalProperties': False,
}


@dataclass
class Parsed:
    """What a command asks for."""

    kind: str               # 'task', 'stop', 'confirm' or 'unknown'
    task_type: str = ''
    object_name: str = ''
    description: str = ''
    reply: str = ''
    source: str = 'rules'   # 'rules', 'llm' or 'manual'


def preset_task(task_type, object_name=''):
    """
    Return the task somebody chose by hand, or None if it is not a task.

    Used instead of understanding what was said: see ``preset`` in
    :func:`parse`.
    """
    if task_type not in TASK_TYPES:
        return None
    fetch = task_type.startswith('FETCH')
    object_name = object_name.strip() if fetch else ''
    return Parsed(
        'task', task_type, object_name,
        # A fetch needs an object or a description.
        description='' if object_name or not fetch else 'chosen by hand',
        source='manual',
    )


def parse_rules(text):
    """Return a task chosen by keywords, without an LLM."""
    if LIGHT.search(text) and not re.search(r'\bon\b', text, re.IGNORECASE):
        return Parsed('task', 'TURN_OFF_LIGHT', reply='Turning off the light.')
    if TRASH.search(text):
        return Parsed('task', 'THROW_TRASH', reply='Taking out the rubbish.')
    # Keywords cannot pick out the object, so the whole sentence is passed
    # on as the description.
    if BOX.search(text):
        return Parsed('task', 'FETCH_BOX', description=text,
                      reply='Fetching it from the box.')
    if TABLE.search(text):
        return Parsed('task', 'FETCH_TABLE', description=text,
                      reply='Fetching it from the table.')
    return Parsed('unknown', reply='Sorry, I did not understand.')


def from_llm_json(content):
    """
    Validate the LLM's JSON answer and return a :class:`Parsed`.

    :raises ValueError: if the answer does not fit the schema.
    """
    try:
        data = json.loads(content)
    except (TypeError, json.JSONDecodeError) as problem:
        raise ValueError(f'LLM answer is not JSON: {problem}') from problem
    if not isinstance(data, dict):
        raise ValueError('LLM answer is not a JSON object')
    task_type = data.get('task_type')
    reply = str(data.get('reply') or '')
    if not data.get('understood') or task_type == 'NONE':
        return Parsed('unknown', reply=reply, source='llm')
    if task_type not in TASK_TYPES:
        raise ValueError(f'LLM gave an unknown task type: {task_type!r}')
    object_name = str(data.get('object_name') or '')
    description = str(data.get('description') or '')
    # task_fsm needs an object or a description ("the red one").
    if task_type.startswith('FETCH') and not object_name and not description:
        return Parsed('unknown', reply=reply or 'What should I fetch?',
                      source='llm')
    if not task_type.startswith('FETCH'):
        object_name = description = ''
    return Parsed('task', task_type, object_name, description, reply, 'llm')


def should_ask_again(kind, state):
    """
    Return whether the robot should ask the user to repeat.

    True for something heard that is not a command (noise, or words
    that were not understood) while the Task Manager is still LISTENING.
    The Task Manager's own listening timeout ends the asking.
    """
    return kind == 'unknown' and state == 'LISTENING'


def parse(text, ask=None, waiting=False, trace=None, preset=None):
    """
    Return what a transcribed command asks for.

    ``ask(text)`` sends the text to an LLM and returns its JSON answer;
    see :func:`make_asker`. Without it, or if it fails, keywords decide.

    ``waiting`` is true while the robot waits for the user to load or
    empty its tray. Then the only things to understand are "stop" and a
    confirmation, and neither needs the LLM.

    ``trace``, if given, is a dict that receives what happened with the
    LLM: ``llm_raw`` (its answer as sent), ``llm_seconds`` and, when the
    call or its answer was no good, ``llm_error``. It stays empty when
    the LLM was not asked.

    ``preset`` (see :func:`preset_task`) is the task to return whatever
    was said, without asking the LLM. "Stop" and, while ``waiting``, the
    confirmation are still understood from the words.
    """
    if trace is None:
        trace = {}
    if STOP_WORDS.search(text):
        return Parsed('stop', reply='Stopping.')
    if waiting:
        if CONFIRM_WORDS.search(text):
            return Parsed('confirm', reply='Okay.')
        return Parsed('unknown', reply='Say "done" when you are ready.')
    if preset is not None:
        return preset
    if ask is not None:
        started = time.monotonic()
        try:
            trace['llm_raw'] = ask(text)
            trace['llm_seconds'] = round(time.monotonic() - started, 2)
            return from_llm_json(trace['llm_raw'])
        except Exception as problem:  # noqa: B902
            trace.setdefault(
                'llm_seconds', round(time.monotonic() - started, 2))
            trace['llm_error'] = str(problem)
            print(f'  LLM unavailable ({problem}); using keyword rules')
    return parse_rules(text)


def make_asker(provider):
    """
    Return ``ask(text)`` for an OpenAI-compatible provider.

    ``provider`` is one entry of ``voice/command_parser.PROVIDERS``:
    ``base_url``, ``key_env`` and ``model``. Returns None, with a printed
    reason, if the API key is not set.
    """
    key = os.environ.get(provider['key_env'])
    if not key:
        print(f'  {provider["key_env"]} is not set: commands are '
              'understood by keyword rules only')
        return None
    import openai
    client = openai.OpenAI(api_key=key, base_url=provider['base_url'],
                           timeout=6, max_retries=2)
    # DeepSeek only guarantees valid JSON, not the schema; from_llm_json
    # checks the answer either way.
    if 'deepseek' in (provider['base_url'] or ''):
        response_format = {'type': 'json_object'}
    else:
        response_format = {
            'type': 'json_schema',
            'json_schema': {'name': 'task', 'strict': True,
                            'schema': TASK_SCHEMA},
        }

    def ask(text):
        response = client.chat.completions.create(
            model=os.environ.get('LLM_MODEL', provider['model']),
            messages=[{'role': 'system', 'content': SYSTEM_PROMPT},
                      {'role': 'user', 'content': text}],
            response_format=response_format,
        )
        return response.choices[0].message.content

    return ask
