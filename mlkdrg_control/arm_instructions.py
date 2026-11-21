"""
The arm operations and the sentence each one gives the arm's policy.

The arm runs on its own Jetson (docs/ARM_JETSON.md). The Task Manager
sends it an ``ArmTask`` goal with the operation and, in ``instruction``,
the sentence a language-conditioned policy (SmolVLA) is given. The
sentences are kept in ``config/arm_instructions.yaml`` so that they can
match the task text of the training data. No ROS imports.
"""

from pathlib import Path

import yaml

OPERATIONS = ('PICK_TO_TRAY', 'TURN_OFF_LIGHT', 'DROP_TRASH')


def load(path):
    """
    Return ``{operation: template}`` from the file at ``path``.

    A missing file gives no templates. Unknown operations and empty
    templates are an error, so a typo does not go unnoticed.
    """
    path = Path(path)
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    if not isinstance(data, dict):
        raise ValueError(f'{path}: expected "OPERATION: sentence" lines')
    table = {}
    for operation, template in data.items():
        if operation not in OPERATIONS:
            raise ValueError(f'{path}: unknown operation {operation!r}')
        if not isinstance(template, str) or not template.strip():
            raise ValueError(f'{path}: {operation} has no sentence')
        table[operation] = template.strip()
    return table


def instruction(table, operation, object_name='', place=''):
    """
    Return the sentence for one operation, or '' if there is none.

    ``{object}`` and ``{place}`` in the template are filled in; other
    braces are kept as they are.
    """
    template = table.get(operation, '')
    if not template:
        return ''
    values = {
        'object': (object_name or 'object').strip(),
        'place': (place or '').replace('_', ' ').strip(),
    }
    for key, value in values.items():
        template = template.replace('{' + key + '}', value)
    return template
