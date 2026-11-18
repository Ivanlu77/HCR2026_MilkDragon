"""
Object slots for the fine positioning after a drive, with no ROS imports.

``config/align_slots.yaml`` names one YOLO model and one slot per waypoint
where the arm works. A slot's ``target`` is the class of the model to
position on at that waypoint. A slot is *ready* once it has a target and
the model file exists in one of the model folders. Each slot also has its
own reference file: the depth the base holds to the object there (see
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


def ready_slots(slots, folders):
    """Return ``{slot: model path}`` for slots with a target and a model."""
    ready = {}
    for name, entry in slots.items():
        if not (entry['target'] and entry['model']):
            continue
        path = find_model(entry['model'], folders)
        if path is not None:
            ready[name] = path
    return ready


def missing_targets(slots, folders):
    """Return the slots whose model exists but that have no target yet."""
    return [name for name, entry in slots.items()
            if not entry['target'] and entry['model']
            and find_model(entry['model'], folders) is not None]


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
