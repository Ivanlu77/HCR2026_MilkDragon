"""
Which region the user looked at while speaking, and what it adds.

No ROS imports. ``gaze_node`` collects one sample per frame of the gaze
program (``gaze/gaze.py``) while the robot listens; :func:`decide` turns
the samples of the time the user spoke into one answer. ``voice_node``
then joins that answer with what was said (:func:`fuse`). The regions
are the ``tables`` of ``gaze/field.json``: ``left`` (light switch),
``table`` (pick-from table), ``box`` (pick-from box) and ``right``
(rubbish bin). Gaze chooses a task, never a place:

* Words win: a spoken ``FETCH_TABLE`` or ``FETCH_BOX`` stays as said,
  whatever the eyes did.
* A fetch that does not say where ("bring me that cup") becomes
  ``FETCH_TABLE`` while looking at ``table`` and ``FETCH_BOX`` while
  looking at ``box``. Without such a look it stays not understood, and
  the robot asks.
* A look at ``left`` or ``right`` never changes a spoken command.

Each sample is a dict with ``time`` (unix seconds), ``table`` (the gaze
program's steady answer: a region id from ``gaze/field.json``, or None)
and ``via_robot`` (the ray crossed the robot on its way: looking at the
robot and at the region behind it look the same).
"""

from collections import Counter
from dataclasses import replace
import re

# The regions a fetch is picked from, the task each one stands for, and
# the reply when the look chose it.
FETCH_REGIONS = {'table': 'FETCH_TABLE', 'box': 'FETCH_BOX'}
FETCH_REPLIES = {'table': 'Fetching it from the table.',
                 'box': 'Fetching it from the box.'}
FETCH_VERBS = re.compile(
    r'\b(bring|get|fetch|grab|pass|hand|give|pick up|take)\b', re.IGNORECASE)

# Below this share of the frames, the eyes went between regions too much
# to say which one was meant.
MIN_SHARE = 0.4
MIN_FRAMES = 3


def decide(samples, start=None, end=None, min_share=MIN_SHARE,
           min_frames=MIN_FRAMES):
    """
    Return the region looked at most between ``start`` and ``end``.

    Returns a dict: ``found``, ``table`` ('' if not found), ``share`` (of
    the frames in the window, with or without an answer), ``frames``,
    ``via_robot`` (most frames on that table crossed the robot) and
    ``error`` ('' / ``NO_FRAMES`` / ``NO_TABLE`` / ``UNSURE``).
    """
    window = [s for s in samples
              if (start is None or s['time'] >= start)
              and (end is None or s['time'] <= end)]
    result = {'found': False, 'table': '', 'share': 0.0,
              'frames': len(window), 'via_robot': False, 'error': ''}
    if not window:
        result['error'] = 'NO_FRAMES'
        return result
    counts = Counter(s['table'] for s in window if s.get('table'))
    if not counts:
        result['error'] = 'NO_TABLE'
        return result
    table, count = counts.most_common(1)[0]
    share = count / len(window)
    on_table = [s for s in window if s.get('table') == table]
    result.update(
        table=table, share=round(share, 3),
        via_robot=sum(bool(s.get('via_robot')) for s in on_table)
        > len(on_table) / 2,
    )
    if share < min_share or count < min_frames:
        result['table'] = ''
        result['error'] = 'UNSURE'
        return result
    result['found'] = True
    return result


# A table looked at this long without a break picks a task by itself (see
# :func:`dwell`); frames with no answer (a blink, the face lost) shorter
# than DWELL_GAP_S do not break it. When the Jetson is busy gaze runs at
# 1-2 fps instead of 10, so the gap allowed is also at least
# DWELL_GAP_FRAMES of the frames' usual spacing: one frame is never a break.
DWELL_S = 2.0
DWELL_GAP_S = 0.5
DWELL_GAP_FRAMES = 2.5


def dwell(samples, tables, start=None, hold_s=DWELL_S, gap_s=DWELL_GAP_S):
    """
    Return the first table of ``tables`` looked at for ``hold_s`` without a break.

    Only samples from ``start`` on count. Looking at another table breaks
    the run at once; frames with no table break it only after ``gap_s``
    (or DWELL_GAP_FRAMES frame spacings, if longer: at a low frame rate).
    Returns ``(table, held_s)``, or ``(None, longest held_s)`` when no
    table of ``tables`` was held long enough.
    """
    frames = sorted((s for s in samples
                     if start is None or s['time'] >= start),
                    key=lambda s: s['time'])
    steps = sorted(b['time'] - a['time'] for a, b in zip(frames, frames[1:]))
    if steps:
        gap_s = max(gap_s, DWELL_GAP_FRAMES * steps[len(steps) // 2])
    run_table, run_start, last_seen, best = None, 0.0, 0.0, 0.0
    for sample in frames:
        when = sample['time']
        table = sample.get('table')
        if table is None:
            if run_table is not None and when - last_seen > gap_s:
                run_table = None
            continue
        if table != run_table or when - last_seen > gap_s:
            run_table, run_start = table, when
        last_seen = when
        if run_table in tables:
            held = when - run_start
            best = max(best, held)
            if held >= hold_s:
                return run_table, round(held, 2)
    return None, round(best, 2)


def region_of(task_type):
    """Return the fetch region of a task type ('table' / 'box'), or ''."""
    for region, task in FETCH_REGIONS.items():
        if task == task_type:
            return region
    return ''


def llm_hint(gaze):
    """Return text to add to the command for the LLM, or ''."""
    looked = gaze['table'] if gaze and gaze.get('found') else ''
    if looked not in FETCH_REGIONS:
        return ''
    place = 'pick-from table' if looked == 'table' else 'box'
    return (
        "\n\n[Not spoken; from the robot's camera: while speaking, the "
        f'user was looking at the {place}. If the command asks for '
        'something without saying where it is ("that", "this one", "over '
        f'there"), use {FETCH_REGIONS[looked]}.]'
    )


def fuse(parsed, text, gaze):
    """
    Join what was understood with the region the user looked at.

    ``parsed`` is a ``task_parser.Parsed``; ``gaze`` the dict from
    :func:`decide`, or None without gaze. Returns ``(parsed, by_gaze,
    note)``: the possibly changed command, whether the look chose its
    task, and a short note for the log ('' if gaze added nothing).
    """
    looked = gaze['table'] if gaze and gaze.get('found') else ''
    if parsed.kind == 'task' and parsed.task_type in FETCH_REGIONS.values():
        said = region_of(parsed.task_type)
        if looked in FETCH_REGIONS and looked != said:
            return parsed, False, f'words chose {said}, eyes on {looked}'
        return parsed, False, ''
    if (parsed.kind == 'unknown' and looked in FETCH_REGIONS and text
            and FETCH_VERBS.search(text)):
        changed = replace(
            parsed, kind='task', task_type=FETCH_REGIONS[looked],
            description=parsed.description or text,
            reply=FETCH_REPLIES[looked],
        )
        return changed, True, f'a fetch without a place: looked at {looked}'
    return parsed, False, ''


def facing_from_yaw(yaw_deg, home_yaw_deg, home_facing_deg):
    """
    Return the robot's facing in the gaze field frame.

    ``yaw_deg`` is the robot's yaw in a ROS frame (counter-clockwise
    positive, REP 103) and ``home_yaw_deg`` its yaw at the home heading,
    where ``gaze/field.json``'s ``camera.facing_deg`` (``home_facing_deg``,
    clockwise from 12 o'clock) was measured.
    """
    turned = (yaw_deg - home_yaw_deg + 180.0) % 360.0 - 180.0
    return (home_facing_deg - turned) % 360.0


def look_expired(now, listening_since, watching_since, hold_s, max_s):
    """
    Whether the wait for a look is over.

    The ``hold_s`` to look count from when the gaze camera is watching
    (``watching_since``; None while it opens, which takes 3-9 s on a busy
    Jetson), and the whole wait from the beep never passes ``max_s``.
    """
    if now - listening_since >= max_s:
        return True
    return watching_since is not None and now - watching_since >= hold_s


def trusted_facing(yaw_deg, home_yaw_deg, home_facing_deg, turn_asked,
                   max_offset_deg):
    """
    Return ``(facing, turned_deg, trusted)`` for the gaze field.

    Wheel and mouse odometry drift (60-70 deg seen in minutes) until
    RTAB-Map relocalizes. When the robot was not asked to turn in this
    interaction it still stands at the home heading, so a heading more
    than ``max_offset_deg`` away from home is not believed and the home
    facing is used. After a turn toward the user TF is all there is.
    """
    turned = (yaw_deg - home_yaw_deg + 180.0) % 360.0 - 180.0
    if not turn_asked and abs(turned) > max_offset_deg:
        return home_facing_deg % 360.0, turned, False
    return facing_from_yaw(yaw_deg, home_yaw_deg, home_facing_deg), \
        turned, True


def session_summary(samples, start=None):
    """
    One log line on what gaze saw in a session (from ``start`` on).

    Tables per frame (``none``: no table, ``lost``: no face), the source
    (eyes or head), the head-to-camera yaw (deg, + to the person's left)
    and where the person stood (field cm). Samples are cleared when the
    next session opens, so this line is the record of the session.
    """
    frames = [s for s in samples if start is None or s['time'] >= start]
    if not frames:
        return 'no frames'
    span = frames[-1]['time'] - frames[0]['time']
    counts = {}
    for s in frames:
        key = s.get('table') or ('none' if s.get('source') in
                                 ('gaze', 'head') else 'lost')
        counts[key] = counts.get(key, 0) + 1
    order = sorted(counts.items(), key=lambda kv: -kv[1])
    parts = [f'{len(frames)} frames in {span:.1f} s'
             + (f' ({(len(frames) - 1) / span:.1f} fps)' if span > 0 else ''),
             ', '.join(f'{k} {v}' for k, v in order)]
    sources = {}
    for s in frames:
        if s.get('source') in ('gaze', 'head'):
            sources[s['source']] = sources.get(s['source'], 0) + 1
    if sources:
        parts.append('from ' + ', '.join(
            f'{"eyes" if k == "gaze" else k} {v}'
            for k, v in sorted(sources.items())))

    def spread(values):
        values = sorted(values)

        def pick(q):
            return values[min(int(q * len(values)), len(values) - 1)]
        return f'{pick(0.5):+.0f} ({pick(0.1):+.0f}..{pick(0.9):+.0f})'

    yaws = [s['yaw'] for s in frames if s.get('yaw') is not None]
    if yaws:
        parts.append(f'yaw from camera {spread(yaws)} deg')
    xs = [s['person'][0] for s in frames if s.get('person')]
    ys = [s['person'][1] for s in frames if s.get('person')]
    if xs:
        parts.append(f'person at x {spread(xs)} y {spread(ys)} cm')
    return '; '.join(parts)
