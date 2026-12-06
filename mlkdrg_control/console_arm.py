"""
The arm Jetson, as the console shows it. No ROS imports.

The arm and its wrist cameras are on their own Jetson
(docs/ARM_JETSON.md), reached over an Ethernet cable. The console tells
apart what can go wrong on the way, from the cable to the policy:

1. the cable or the address: ``ping`` to ``arm_host`` fails;
2. ROS 2 over it (domain ID, firewall, DDS on the wrong interface): ping
   works but ``/arm_station/status`` does not arrive;
3. the arm Jetson's own devices (each arm's servo board, each wrist
   camera), the policy for each operation, the stow pose;
4. the head camera on the way there, from both ends;
5. the two clocks, from the status message's stamp.

With ``arm:=local`` arm_station runs on this Jetson instead
(config/arm_local.yaml): there is no cable and one clock, so 1 and 5 are
left out.
"""

import subprocess
import threading
import time

from mlkdrg_control.arm_instructions import OPERATIONS

STATION_STALE_S = 2.0       # /arm_station/status comes at 2 Hz
CLOCK_SKEW_WARN_S = 0.5     # the arm Jetson's clock this far off: say so
HEAD_MIN_HZ = 5.0           # fewer head pictures than this a second: warn


def station_summary(status, age_s, skew_s=None):
    """
    Return what the page needs from one ``ArmStationStatus``, or None.

    ``status`` is the message (any object with its fields) or None if
    none came; ``age_s`` how long ago it came; ``skew_s`` how far the arm
    Jetson's clock is ahead of this one's (None if unknown).
    """
    if status is None:
        return None
    ready = list(status.operations_ready)
    kinds = dict(zip(ready, status.policy_types))
    models, links = station_models(status)
    return {
        'fresh': age_s is not None and age_s <= STATION_STALE_S,
        'age_s': None if age_s is None else round(age_s, 1),
        'skew_s': None if skew_s is None else round(skew_s, 3),
        'state': status.state,
        'detail': status.detail,
        'operation': status.operation,
        'arms': {
            'left': {'connected': bool(status.left_arm_connected),
                     'responding': bool(status.left_arm_responding)},
            'right': {'connected': bool(status.right_arm_connected),
                      'responding': bool(status.right_arm_responding)},
        },
        'wrist': {'left': bool(status.left_wrist_camera_connected),
                  'right': bool(status.right_wrist_camera_connected)},
        'check_age_s': (None if status.check_age_s < 0
                        else round(float(status.check_age_s), 1)),
        'head_hz': round(float(status.head_image_hz), 1),
        'head_age_s': (None if status.head_image_age_s < 0
                       else round(float(status.head_image_age_s), 1)),
        # operation -> its policy type (act / smolvla), '' if none
        'operations': {
            op: (kinds.get(op) or 'ready') if op in ready else ''
            for op in OPERATIONS
        },
        # model name -> its policy type, '' if its checkpoint is missing;
        # operation -> the model a task's step uses.
        'models': models,
        'operation_models': links,
        'stow_pose_set': bool(status.stow_pose_set),
        'arms_stowed': (bool(status.arms_stowed)
                        if status.arms_stowed_valid else None),
        'estop_latched': bool(status.estop_latched),
        'main_link_ok': bool(status.main_link_ok),
        'last': {
            'operation': status.last_operation,
            'success': bool(status.last_success),
            'error': status.last_error,
        } if status.last_operation else None,
        'model': model_summary(status),
    }


def station_models(status):
    """
    Return ``({model: policy type or ''}, {operation: model})``.

    An arm station from before named models (no ``models`` field) loads
    by operation: each operation is then a model of its own name.
    """
    names = list(getattr(status, 'models', None) or [])
    if not names:
        ready = list(status.operations_ready)
        kinds = dict(zip(ready, status.policy_types))
        return ({op: kinds.get(op, 'ready') if op in ready else ''
                 for op in OPERATIONS}, {op: op for op in OPERATIONS})
    kinds = list(getattr(status, 'model_types', None) or [])
    kinds += [''] * (len(names) - len(kinds))
    links = dict(zip(getattr(status, 'model_operations', None) or [],
                     getattr(status, 'operation_models', None) or []))
    return dict(zip(names, kinds)), links


def model_summary(status):
    """
    Return the loaded policy's part of a status (load / run / unload).

    Fields missing (an older ArmStationStatus) read as no policy worker:
    ``state`` is then ''.
    """
    def get(name, default=0.0):
        return getattr(status, name, default)

    def number(name, digits=1):
        return round(float(get(name)), digits)

    elapsed = float(get('run_elapsed_s', -1.0))
    load_s = float(get('load_s', -1.0))
    return {
        # UNLOADED / LOADING / READY / RUNNING / RETURNING / UNLOADING /
        # FAILED ('' from an arm station without the policy worker).
        'state': get('model_state', ''),
        'model': get('loaded_model', '') or get('loaded_operation', ''),
        'operation': get('loaded_operation', ''),
        'policy_type': get('loaded_policy_type', ''),
        'load_s': None if load_s < 0 else round(load_s, 1),
        'gpu_mb': number('gpu_mem_mb', 0),
        'rss_mb': number('worker_rss_mb', 0),
        'cpu_percent': number('worker_cpu_percent', 0),
        'inference_ms': number('inference_ms'),
        'inference_hz': number('inference_hz', 2),
        'control_hz': number('control_hz'),
        'elapsed_s': None if elapsed < 0 else round(elapsed, 1),
        'duration_s': number('run_duration_s'),
        'instruction': get('instruction', ''),
        'load_blocker': get('load_blocker', ''),
        'start_blocker': get('start_blocker', ''),
        # preload_models: every model on the GPU, and those left out.
        'loaded_models': list(get('loaded_models', None) or []),
        'skipped': dict(zip(get('skipped_models', None) or [],
                            get('skipped_reasons', None) or [])),
    }


JETSON_STALE_S = 3.0        # /arm_jetson/system comes once a second


def jetson_summary(reading, now, wall_now):
    """
    Return the arm Jetson's system reading for the page.

    ``reading`` is ``(arrival, dict)`` from ``/arm_jetson/system`` or
    None; ``now`` the monotonic time, ``wall_now`` this machine's clock
    (the reading's own ``time`` against it is the clock difference).
    """
    if reading is None:
        return {'seen': False, 'fresh': False}
    at, data = reading
    stamp = data.get('time')
    return {
        'seen': True,
        'fresh': now - at <= JETSON_STALE_S,
        'age_s': round(now - at, 1),
        'skew_s': None if not stamp else round(stamp - wall_now, 3),
        **data,
    }


# Model states in which a model is (being) loaded.
LOADED_STATES = ('LOADING', 'READY', 'RUNNING', 'RETURNING')


def prerequisites(summary):
    """
    Return the arm's part of the console's task check.

    The same shape ``console_prereq.task_gaps`` takes: ``{'stow': bool,
    'operations': {name: count}, 'error': str, 'loaded': bool}``. An
    operation counts as taught when the arm Jetson can run it now (with
    follow_loaded_model: the loaded model has that task). ``loaded``:
    a model is loaded or loading; None from an arm station without the
    policy worker (not known).
    """
    if summary is None or not summary['fresh']:
        return {'stow': False, 'error': 'the arm Jetson is not reporting',
                'operations': {name: 0 for name in OPERATIONS}}
    model = summary.get('model') or {}
    return {
        'stow': summary['stow_pose_set'],
        'error': '',
        'operations': {name: 1 if summary['operations'][name] else 0
                       for name in OPERATIONS},
        'loaded': (model.get('state') in LOADED_STATES
                   if model.get('state') else None),
    }


def checks(summary, host, ping_ok, head_sent_hz, local=False,
           head_wanted=None):
    """
    Return the console's checks of the arm Jetson, in the order they fail.

    Each is an ``(id, name, status, detail, hint)`` tuple.

    ``ping_ok`` is True / False, or None before the first ping;
    ``head_sent_hz`` the rate this Jetson publishes the head camera at.
    ``local``: arm_station runs on this Jetson (arm:=local), so there is
    no network to ping and no second clock. ``head_wanted``: the arm
    station's /arm/head/enable (None before it is heard).
    """
    rows = []
    name = 'Arm Jetson network'
    if local:
        pass
    elif ping_ok is None:
        rows.append(('arm_net', name, 'off', f'{host}: checking', ''))
    elif ping_ok:
        rows.append(('arm_net', name, 'ok', f'{host} answers ping', ''))
    else:
        rows.append(('arm_net', name, 'error', f'{host}: no answer to ping',
                     'Check the Ethernet cable, that the arm Jetson is on, '
                     'and both static addresses (docs/ARM_JETSON.md)'))

    station_name = 'Arm station (this Jetson)' if local else (
        'Arm Jetson ROS link')
    if summary is None or not summary['fresh']:
        if summary is None:
            detail = 'no /arm_station/status'
        else:
            detail = f'silent for {summary["age_s"]:.0f} s'
        if local:
            hint = ('arm_station has not started here: see its output in '
                    'the launch terminal (config/arm_local.yaml, '
                    'python3-zmq)')
        elif ping_ok:
            hint = ('Ping works, so it is ROS: same ROS_DOMAIN_ID on both, '
                    'firewall, and arm_station running on the arm Jetson')
        else:
            hint = 'Start arm_station on the arm Jetson'
        rows.append(('arm_station', station_name, 'error', detail, hint))
        return rows

    state = summary['state']
    status = {'FAULT': 'error', 'HOLDING': 'error'}.get(state, 'ok')
    detail = state.lower() + (f': {summary["detail"]}'
                              if summary['detail'] else '')
    rows.append(('arm_station', station_name, status, detail,
                 'Emergency stop latched: release it here'
                 if summary['estop_latched'] else ''))
    skew = summary['skew_s']
    if not local and skew is not None and abs(skew) > CLOCK_SKEW_WARN_S:
        rows.append(('arm_clock', 'Arm Jetson clock', 'warn',
                     f'{skew:+.1f} s from this one',
                     'Sync the two clocks (chrony, docs/ARM_JETSON.md)'))
    if not summary['main_link_ok']:
        rows.append(('arm_back', 'Arm Jetson hears this one', 'error',
                     'no /robot/state there',
                     'Start with arm:=remote or arm:=local (robot_state), '
                     'or check DDS in that direction'))

    checked = summary['check_age_s']
    for side in ('left', 'right'):
        arm = summary['arms'][side]
        name = f'{side.capitalize()} arm (on the arm Jetson)'
        if not arm['connected']:
            rows.append((f'arm_{side}', name, 'error', 'not connected',
                         'Check its servo board USB cable and power'))
        elif checked is None:
            rows.append((f'arm_{side}', name, 'warn',
                         'connected, not checked yet', ''))
        elif not arm['responding']:
            rows.append((f'arm_{side}', name, 'error',
                         'connected, servos do not answer',
                         'Check the arm power supply'))
        else:
            rows.append((f'arm_{side}', name, 'ok',
                         f'servos answer (checked {checked:.0f} s ago)', ''))
    for side in ('left', 'right'):
        rows.append((
            f'wrist_{side}', f'{side.capitalize()} wrist camera',
            'ok' if summary['wrist'][side] else 'error',
            'connected' if summary['wrist'][side] else 'not connected',
            '' if summary['wrist'][side] else 'Check its USB cable'))

    received = summary['head_hz']
    if state == 'ASLEEP':
        rows.append(('arm_head', 'Head camera to the arm Jetson', 'off',
                     "off while the arm sleeps (on for a task's arm step)",
                     ''))
    elif head_wanted is False:
        # preload_models: READY with the models loaded, the pictures
        # paused until a task's arm step wakes the station.
        rows.append(('arm_head', 'Head camera to the arm Jetson', 'off',
                     "paused while the arm is idle (on for a task's arm step)",
                     ''))
    elif head_sent_hz <= 0:
        rows.append(('arm_head', 'Head camera to the arm Jetson', 'error',
                     'not sent from here',
                     'arm_head_camera needs the OAK-D driver running'))
    elif received < HEAD_MIN_HZ:
        rows.append(('arm_head', 'Head camera to the arm Jetson', 'warn',
                     f'sent {head_sent_hz:.0f} Hz, arrives {received:.0f} Hz',
                     'Pictures are lost on the way: check the link speed'))
    else:
        rows.append(('arm_head', 'Head camera to the arm Jetson', 'ok',
                     f'sent {head_sent_hz:.0f} Hz, arrives {received:.0f} Hz',
                     ''))

    ready = [op for op, kind in summary['operations'].items() if kind]
    rows.append((
        'arm_policy', 'Arm policies', 'ok' if ready else 'error',
        ', '.join(f'{op} ({summary["operations"][op]})' for op in ready)
        or 'none configured',
        '' if ready else (
            'Set the checkpoints in config/arm_local.yaml' if local else
            "Set the checkpoints in the arm Jetson's "
            'config/arm_station.yaml')))
    if not summary['stow_pose_set']:
        rows.append(('arm_stow', 'Arm stow pose', 'warn', 'not taught',
                     ('' if local else 'On the arm Jetson: ')
                     + 'ros2 run arm_station teach_stow'))
    return rows


class Pinger:
    """Ping one host every few seconds in the background."""

    def __init__(self, host, period_s=3.0, run=subprocess.run):
        self.host = host
        self.period = period_s
        self.run = run
        self.ok = None
        self.stopped = threading.Event()
        self.thread = None

    def once(self):
        """Ping once; return whether it answered."""
        if not self.host:
            return False
        try:
            done = self.run(['ping', '-c', '1', '-W', '1', self.host],
                            capture_output=True, timeout=3)
        except (OSError, subprocess.SubprocessError):
            return False
        return done.returncode == 0

    def start(self):
        """Start pinging in a daemon thread."""
        def loop():
            while not self.stopped.is_set():
                self.ok = self.once()
                self.stopped.wait(self.period)
        self.thread = threading.Thread(target=loop, daemon=True)
        self.thread.start()

    def stop(self):
        """Stop the thread."""
        self.stopped.set()


def clock_skew(stamp_s, received_s):
    """Return how far a sender's stamp is ahead of our clock, or None."""
    if not stamp_s:
        return None
    return stamp_s - received_s


def now_s():
    """Return this machine's wall clock in seconds (what ROS stamps use)."""
    return time.time()


# A head picture is about 50-80 kB: DDS sends it as many UDP fragments,
# and Linux's default socket buffers (about 200 kB) drop whole pictures
# when a few arrive together. docs/ARM_JETSON.md, "Socket buffers".
BUFFER_ADVICE_BYTES = 8 * 1024 * 1024
# Fast DDS uses the default size unless told otherwise: both matter.
BUFFER_SETTINGS = ('net.core.rmem_default', 'net.core.wmem_default',
                   'net.core.rmem_max', 'net.core.wmem_max')


def socket_buffers(root='/proc/sys'):
    """
    Return this Jetson's largest socket buffers and whether they suffice.

    ``{'values': {name: bytes or None}, 'ok': bool or None}``; None when
    they cannot be read.
    """
    values = {}
    for name in BUFFER_SETTINGS:
        try:
            with open(f'{root}/{name.replace(".", "/")}',
                      encoding='ascii') as handle:
                values[name] = int(handle.read().split()[0])
        except (OSError, ValueError, IndexError):
            values[name] = None
    known = [v for v in values.values() if v is not None]
    ok = None if len(known) < len(values) else all(
        v >= BUFFER_ADVICE_BYTES for v in known)
    return {'values': values, 'ok': ok, 'advice': BUFFER_ADVICE_BYTES}
