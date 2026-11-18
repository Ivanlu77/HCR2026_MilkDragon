"""
Object slots for the fine positioning after a drive, with no ROS imports.

``config/align_slots.yaml`` names one YOLO model and one slot per waypoint
where the arm works. A slot's ``target`` is the class of the model to
position on at that waypoint. A slot is *ready* once the model file
exists in one of the model folders and has that class; a model trained
on only some of the objects fills only their slots. Each slot also has
its own reference file: the depth the base holds to the object there (see
``object_approach``).
"""

from pathlib import Path

REFERENCE_PREFIX = 'mlkdrg_object_reference'


def load_slots(path):
    """
    Return ``{slot: {'model': str, 'target': str}}`` from a slots file.

    The order of the file is kept. A slot uses the file's ``model``
    unless it names its own.
    """
    import yaml
    data = yaml.safe_load(Path(path).read_text()) or {}
    shared = str(data.get('model') or '').strip()
    slots = {}
    for name, entry in (data.get('slots') or {}).items():
        entry = entry or {}
        slots[str(name)] = {
            'model': str(entry.get('model') or '').strip() or shared,
            'target': str(entry.get('target') or '').strip(),
        }
    return slots


def find_model(model, folders):
    """Return the model's path in the first folder that has it, or None."""
    path = Path(model).expanduser()
    if path.is_absolute():
        return path if path.is_file() else None
    for folder in folders:
        candidate = Path(folder).expanduser() / path
        if candidate.is_file():
            return candidate
    return None


def has_class(model, target):
    """
    Return whether a YOLO ``.pt`` file names the class ``target``.

    Read without PyTorch, which the launch files do not have: a ``.pt``
    is a zip whose pickle holds the class names as plain text. A file
    that is not such a zip cannot be checked and counts as having it;
    ``object_depth`` checks again when it loads the model.
    """
    import zipfile
    try:
        with zipfile.ZipFile(model) as archive:
            pickles = [name for name in archive.namelist()
                       if name.endswith('data.pkl')]
            if not pickles:
                return True
            return target.encode() in archive.read(pickles[0])
    except (zipfile.BadZipFile, OSError):
        return True


def slot_states(slots, folders):
    """
    Return ``{slot: (model path or None, why it is not ready or '')}``.

    The reasons are 'no target', 'no model file' and 'not in the model'.
    """
    states = {}
    for name, entry in slots.items():
        path = find_model(entry['model'], folders) if entry['model'] else None
        if not entry['target']:
            states[name] = (None, 'no target')
        elif path is None:
            states[name] = (None, 'no model file')
        elif not has_class(path, entry['target']):
            states[name] = (None, 'not in the model')
        else:
            states[name] = (path, '')
    return states


def ready_slots(slots, folders):
    """Return ``{slot: model path}`` for the slots that can be used."""
    return {name: path
            for name, (path, _why) in slot_states(slots, folders).items()
            if path is not None}


def describe(slots, folders):
    """Return one line saying which slots are ready and why not the rest."""
    states = slot_states(slots, folders)
    ready = [name for name, (path, _why) in states.items() if path]
    text = ('Fine positioning after Nav2 at: '
            + (', '.join(ready) or 'nowhere (every slot is empty)'))
    waiting = [f"{name} ('{slots[name]['target']}': {why})"
               for name, (path, why) in states.items() if not path]
    if ready and waiting:
        text += '. Not yet at: ' + ', '.join(waiting)
    return text


def model_folders(share, workspace):
    """
    Return where model files are looked for, first match wins.

    ``workspace/models`` is this computer's own folder;
    ``share/models`` holds the ones committed in the repository
    (``identification/models/*.pt``, installed by ``setup.py``).
    """
    return [str(Path(workspace) / 'models'), str(Path(share) / 'models')]


def reference_file(folder, slot):
    """Return where a slot's reference depth is kept."""
    return Path(folder).expanduser() / f'{REFERENCE_PREFIX}_{slot}.yaml'


def pick_classes(names, target):
    """
    Return ``(class ids, label)`` of ``target`` in a model.

    ``names`` is the model's ``{id: class name}``; the case of ``target``
    does not matter.
    """
    wanted = target.strip().lower()
    ids = [i for i, name in names.items() if name.lower() == wanted]
    if not ids:
        raise ValueError(
            f'target {target!r} is not a class of this model: '
            f'{sorted(names.values())}')
    return ids, names[ids[0]]
