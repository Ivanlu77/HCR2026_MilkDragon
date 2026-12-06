"""
What the tasks need beyond running modules, for the console. No ROS.

A task can have every module up and every waypoint marked and still fail
half-way: the arm Jetson has no policy for the operation, the detector
does not know the object, or no target distance was saved for the place.
The arm's part comes from the arm Jetson's status (console_arm); this
module reads the other two from the files the robot itself uses, so that
the console can say so before the run instead of after.
"""

from pathlib import Path

from mlkdrg_control import align_slots


def reference_depth(path):
    """Return the depth saved in a reference file, or None."""
    try:
        for line in Path(path).read_text(encoding='utf-8').splitlines():
            key, _, value = line.split('#', 1)[0].partition(':')
            if key.strip() == 'depth_m':
                return float(value)
    except (OSError, ValueError):
        pass
    return None


def align_state(slots_file, folders, reference_dir):
    """
    Return one entry per slot of ``config/align_slots.yaml``.

    ``{'slot', 'target', 'ready', 'why', 'depth_m'}``: ``ready`` is
    whether the detector can find the slot's object (``why`` says why
    not), ``depth_m`` the saved distance to hold to it, or None.
    An unreadable slots file gives no entries.
    """
    try:
        slots = align_slots.load_slots(slots_file)
    except Exception:  # noqa: B902  any unreadable file: no slots
        return []
    states = align_slots.slot_states(slots, folders)
    return [
        {
            'slot': name,
            'target': entry['target'],
            'ready': states[name][0] is not None,
            'why': states[name][1],
            'depth_m': reference_depth(
                align_slots.reference_file(reference_dir, name)),
        }
        for name, entry in slots.items()
    ]


def task_gaps(steps, arm, slots):
    """
    Return what one task's steps lack, as ``[(kind, name), ...]``.

    ``steps`` are ``(kind, target, name)`` as in ``task_fsm.TASK_FLOWS``.
    ``arm`` is ``console_arm.prerequisites``.
    Kinds: ``'stow'`` (no stow pose: the base will not move),
    ``'motion'`` (arm operation with no policy), ``'no_model'`` (instead
    of those when no arm model is loaded: tasks use the loaded one),
    ``'reference'``
    (a place whose object the detector knows but with no saved
    distance: the run would fail there with NO_REFERENCE).
    A place whose object the detector does not know is not a gap: the
    arm simply starts without the fine positioning.
    """
    gaps = []
    by_slot = {entry['slot']: entry for entry in slots}
    uses_arm = False
    for kind, target, _name in steps:
        if kind == 'MANIPULATE':
            uses_arm = True
            if not arm['operations'].get(str(target)):
                gaps.append(('motion', str(target)))
        elif kind == 'NAVIGATE':
            slot = by_slot.get(str(target))
            if slot and slot['ready'] and slot['depth_m'] is None:
                gaps.append(('reference', str(target)))
    if (arm.get('loaded') is False
            and any(kind == 'motion' for kind, _ in gaps)):
        gaps = [gap for gap in gaps if gap[0] != 'motion']
        gaps.append(('no_model', ''))
    if uses_arm and not arm['stow']:
        gaps.insert(0, ('stow', ''))
    return gaps
