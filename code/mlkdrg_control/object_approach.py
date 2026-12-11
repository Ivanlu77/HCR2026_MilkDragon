"""
Centre a detected object in the image, then hold a saved depth to it.

While enabled, this node drives the (holonomic) base slowly using the
detections from ``object_depth``, in two steps:

1. **Centre**: strafe left / right until the object's sideways offset
   from the camera's optical axis (``position.y``, + = left) equals the
   offset saved with the reference (0 for an object straight ahead; not
   0 where the robot stands at an angle to it, as at home). The heading
   does not change: the drive before turned the base to the waypoint's
   heading, and depth plus offset at that heading fix the position.
2. **Depth**: once centred, drive forward / back until the object's
   forward depth equals the saved reference depth. Small strafe
   corrections continue meanwhile.

Detections are not trusted one frame at a time. ``ObjectTracker`` keeps
the recent ones and the controller acts on their median:

* frames without the object, or with a low-confidence box, are skipped;
* a detection far from the current estimate (a wrong box, a depth
  spike) is rejected, unless several in a row agree, in which case the
  object really moved and the tracker re-locks onto it;
* with fewer than ``min_samples`` recent detections the base holds still
  and waits; after ``lost_warn_s`` without one it reports the object
  lost. It never searches on its own.

Each axis stops inside a tight band and only restarts beyond a wider one
(hysteresis), so the base settles instead of hunting around the target.

The Task Manager runs it as an action, ``/object_approach/align``
(``xlerobot_interfaces/ApproachObject``), right after Nav2 has arrived:
the goal switches the controller on, succeeds once the base has stayed
at the target for ``settle_s``, and switches it off again whatever the
outcome, so that Nav2 can drive afterwards (while on, this node's
commands, zero ones included, outrank Nav2's in twist_mux). It fails
with ``OBJECT_LOST`` when the object is not seen for ``lost_fail_s``,
``TIMEOUT``, ``NO_REFERENCE``, or ``DISABLED`` when somebody switched the
controller off meanwhile.

With ``slots_file`` set (``config/align_slots.yaml``, as the task launch
does) there is one object per task: a slot for each waypoint where the
arm works, with its own class of the model and reference depth
(``~/.ros/mlkdrg_object_reference_<slot>.yaml``). A goal's ``waypoint``
picks the slot and tells ``object_depth`` to report that slot's class
(``/object_depth/select``); an empty slot fails with
``NO_MODEL``. By hand, publish the slot name on ``/object_depth/select``
before capturing its reference or enabling the controller.

Without slots the reference depth is read from
``~/.ros/mlkdrg_object_reference.yaml`` (written by
``~/capture_reference``). It is switched on and off with
``/object_approach/enable`` (``std_msgs/Bool``); the keyboard teleop sends
it on ``c`` / ``v``. The commands go to ``/cmd_vel_object``, a twist_mux
input below the keyboard, so any drive key still overrides it. It never
drives closer than ``min_depth_m``.
"""

import collections
import datetime
import math
from pathlib import Path
import statistics
import time

from mlkdrg_control import align_slots


DEFAULT_REFERENCE = Path.home() / '.ros' / 'mlkdrg_object_reference.yaml'


class ObjectTracker:
    """Median of recent detections, with an outlier gate and re-locking."""

    def __init__(self, window_s=1.0, max_samples=7, min_samples=3,
                 gate_depth_m=0.15, gate_lateral_m=0.10, relock_count=3):
        self.window = window_s
        self.min_samples = min_samples
        self.gate_depth = gate_depth_m
        self.gate_lateral = gate_lateral_m
        self.relock_count = relock_count
        self.samples = collections.deque(maxlen=max_samples)
        self.candidates = collections.deque(maxlen=relock_count)
        self.last_time = None

    def _prune(self, now):
        while self.samples and now - self.samples[0][0] > self.window:
            self.samples.popleft()
        while self.candidates and now - self.candidates[0][0] > self.window:
            self.candidates.popleft()

    def _close(self, a, b):
        return (abs(a[1] - b[1]) <= self.gate_depth
                and abs(a[2] - b[2]) <= self.gate_lateral)

    def update(self, now, depth, lateral):
        """Offer one detection; return 'accepted', 'rejected' or 'relocked'."""
        self._prune(now)
        sample = (now, depth, lateral)
        estimate = self.estimate(now)
        if estimate is None or self._close(sample, (now,) + estimate[:2]):
            self.samples.append(sample)
            self.candidates.clear()
            self.last_time = now
            return 'accepted'
        self.candidates.append(sample)
        if (len(self.candidates) >= self.relock_count and all(
                self._close(c, self.candidates[-1]) for c in self.candidates)):
            self.samples.clear()
            self.samples.extend(self.candidates)
            self.candidates.clear()
            self.last_time = now
            return 'relocked'
        return 'rejected'

    def estimate(self, now):
        """Return (depth, lateral, count) from recent samples, or None."""
        recent = [s for s in self.samples if now - s[0] <= self.window]
        if len(recent) < self.min_samples:
            return None
        return (statistics.median(s[1] for s in recent),
                statistics.median(s[2] for s in recent), len(recent))

    def recent_count(self, now):
        """Return how many accepted samples are inside the window."""
        return sum(1 for s in self.samples if now - s[0] <= self.window)

    def age(self, now):
        """Return seconds since the last accepted detection (inf if none)."""
        return math.inf if self.last_time is None else now - self.last_time


class Axis:
    """Proportional command with stop / restart hysteresis."""

    def __init__(self, gain, stop_band, start_band, min_cmd, max_cmd):
        self.gain = gain
        self.stop_band = stop_band
        self.start_band = start_band
        self.min_cmd = min_cmd
        self.max_cmd = max_cmd
        self.settled = False

    def reset(self):
        """Forget being settled (on enable)."""
        self.settled = False

    def command(self, error):
        """Return the command for ``error``; zero while settled."""
        if self.settled and abs(error) <= self.start_band:
            return 0.0
        self.settled = abs(error) <= self.stop_band
        if self.settled:
            return 0.0
        magnitude = min(max(abs(self.gain * error), self.min_cmd),
                        self.max_cmd)
        return math.copysign(magnitude, error)


def control(depth, lateral, ref_depth, strafe, drive, p, ref_lateral=0.0):
    """
    Return (vx, vy, phase) for one smoothed object estimate.

    ``lateral`` is the object's sideways offset from the optical axis in
    metres (+ = left); its target is ``ref_lateral``, the offset saved
    with the reference.
    ``strafe`` and ``drive`` are the two ``Axis`` controllers. While the
    offset exceeds ``centre_first_m`` only the strafe acts ("centring");
    after that the depth is driven to ``ref_depth`` too ("depth"). It
    never drives closer than ``min_depth_m``.
    """
    vy = strafe.command(lateral - ref_lateral)
    if abs(lateral - ref_lateral) > p['centre_first_m']:
        return 0.0, vy, 'centring'
    vx = drive.command(depth - ref_depth)
    if vx > 0.0 and depth <= p['min_depth_m']:
        vx = 0.0   # never closer; backing away is still allowed
    if vx == 0.0 and vy == 0.0:
        return 0.0, 0.0, 'at target'
    return vx, vy, 'depth'


class ApproachGoal:
    """Decides when one ``/object_approach/align`` goal has ended."""

    def __init__(self, now, timeout_s, settle_s, lost_fail_s):
        self.start = now
        self.deadline = now + timeout_s
        self.settle = settle_s
        self.lost_fail = lost_fail_s
        self.at_target_since = None

    def update(self, now, phase, unseen_s):
        """
        Return '' while running, else 'DONE', 'OBJECT_LOST' or 'TIMEOUT'.

        ``phase`` is the controller's phase, or None while it has no
        estimate of the object. ``unseen_s`` is the time since the last
        accepted detection (inf if there never was one); a detection
        from before the goal does not shorten the time allowed to find
        the object.
        """
        if phase == 'at target':
            if self.at_target_since is None:
                self.at_target_since = now
            if now - self.at_target_since >= self.settle:
                return 'DONE'
        else:
            self.at_target_since = None
        if phase is None and (
                min(unseen_s, now - self.start) >= self.lost_fail):
            return 'OBJECT_LOST'
        if now >= self.deadline:
            return 'TIMEOUT'
        return ''


def load_reference(path):
    """Read label, depth_m and lateral_m (0 if absent) from a reference."""
    values = {}
    for line in Path(path).read_text().splitlines():
        line = line.split('#', 1)[0].strip()
        if ':' in line:
            key, value = line.split(':', 1)
            values[key.strip()] = value.strip()
    return (values.get('label', ''), float(values['depth_m']),
            float(values.get('lateral_m', 0.0)))


def save_reference(path, label, depth, lateral, box, samples):
    """Write a reference file (same format the capture tool writes)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        '# Reference for object_approach: the depth and sideways offset to\n'
        '# hold to the object\n'
        f'# (captured {datetime.datetime.now().isoformat(timespec="seconds")}'
        f' from {samples} detections, medians).\n'
        f'label: {label}\n'
        f'depth_m: {depth:.4f}           # forward distance from the camera\n'
        f'lateral_m: {lateral:.4f}       # sideways offset, + = left\n'
        f'box_px: {list(box)}  # x_min, y_min, x_max, y_max (info only)\n')


def main(args=None):
    from geometry_msgs.msg import Twist
    from mlkdrg_control.async_util import sleep
    from object_locator_interfaces.msg import DetectedObjectArray
    import rclpy
    from rclpy.action import ActionServer, CancelResponse, GoalResponse
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.node import Node
    from std_msgs.msg import Bool, String
    from std_srvs.srv import Trigger
    from xlerobot_interfaces.action import ApproachObject

    class ObjectApproach(Node):
        """Strafe to centre the object, then hold the saved depth."""

        def __init__(self):
            super().__init__('object_approach')
            self.declare_parameter('reference_file', str(DEFAULT_REFERENCE))
            self.declare_parameter('target', '')   # '' = label in the file
            # One object per task: see align_slots. Empty: one object.
            self.declare_parameter('slots_file', '')
            self.declare_parameter('model_dirs', [''])
            self.declare_parameter(
                'reference_dir', str(DEFAULT_REFERENCE.parent))
            self.declare_parameter('detections_topic',
                                   '/object_depth/detections')
            self.declare_parameter('cmd_topic', '/cmd_vel_object')
            self.declare_parameter('rate_hz', 10.0)
            settings = {
                # Motion (slow on purpose).
                'k_strafe': 0.5,            # (m/s) per m of sideways offset
                'k_drive': 0.5,             # (m/s) per m of depth error
                'max_speed': 0.04,          # m/s, both axes
                'min_speed': 0.012,         # m/s, enough to move the base
                'stop_band_m': 0.01,        # settled inside +-1 cm
                'start_band_m': 0.02,       # moves again beyond +-2 cm
                'centre_first_m': 0.05,     # centre before driving in depth
                'min_depth_m': 0.30,
                # Detection handling.
                'min_confidence': 0.5,
                'window_s': 1.0,            # recent detections used
                'min_samples': 3,           # needed before moving
                'gate_depth_m': 0.15,       # reject jumps bigger than this
                'gate_lateral_m': 0.10,
                'lost_warn_s': 3.0,
                # Action goals (/object_approach/align).
                'settle_s': 1.0,            # at the target this long: done
                'lost_fail_s': 5.0,         # object unseen this long: fail
                'goal_timeout_s': 60.0,     # for goals that give none
            }
            for name, value in settings.items():
                self.declare_parameter(name, value)
            p = {k: self.get_parameter(k).value for k in settings}
            self.p = p

            # slot -> where the base stands relative to which object.
            # Without a slots file there is one, named ''.
            self.sites = {}
            slots_file = str(self.get_parameter('slots_file').value)
            if slots_file:
                slots = align_slots.load_slots(slots_file)
                folders = [d for d in
                           self.get_parameter('model_dirs').value if d]
                folder = str(self.get_parameter('reference_dir').value)
                for name in align_slots.ready_slots(slots, folders):
                    self.sites[name] = self.read_site(
                        align_slots.reference_file(folder, name),
                        slots[name]['target'])
            else:
                self.sites[''] = self.read_site(
                    str(self.get_parameter('reference_file').value),
                    str(self.get_parameter('target').value), single=True)
            self.slot = next(iter(self.sites), None)

            self.tracker = ObjectTracker(
                window_s=p['window_s'], min_samples=int(p['min_samples']),
                gate_depth_m=p['gate_depth_m'],
                gate_lateral_m=p['gate_lateral_m'])
            self.strafe = Axis(p['k_strafe'], p['stop_band_m'],
                               p['start_band_m'], p['min_speed'],
                               p['max_speed'])
            self.drive = Axis(p['k_drive'], p['stop_band_m'],
                              p['start_band_m'], p['min_speed'],
                              p['max_speed'])
            self.counts = collections.Counter()
            self.recent_boxes = collections.deque(maxlen=15)
            self.enabled = False
            self.lost_reported = False
            self.last_log = 0.0
            self.busy = False       # an action goal is running
            self.phase = None       # control phase; None: no estimate
            self.estimate = None    # last (depth, lateral) acted on
            self.cmd = self.create_publisher(
                Twist, self.get_parameter('cmd_topic').value, 10)
            self.create_subscription(
                DetectedObjectArray,
                self.get_parameter('detections_topic').value,
                self.on_detections, 10)
            self.create_subscription(Bool, '/object_approach/enable',
                                     self.on_enable, 10)
            self.select_pub = self.create_publisher(
                String, '/object_depth/select', 10)
            # object_depth sleeps between positionings: wake it for one.
            self.detector_pub = self.create_publisher(
                Bool, '/object_depth/enable', 10)
            self.create_subscription(String, '/object_depth/select',
                                     self.on_select, 10)
            self.create_service(Trigger, '~/capture_reference',
                                self.on_capture)
            self.create_timer(
                1.0 / float(self.get_parameter('rate_hz').value), self.tick)
            # Reentrant: the goal's coroutine waits while the timer and
            # the detections keep running.
            self.group = ReentrantCallbackGroup()
            self.server = ActionServer(
                self, ApproachObject, '/object_approach/align',
                execute_callback=self.execute,
                goal_callback=self.on_goal,
                cancel_callback=lambda _goal: CancelResponse.ACCEPT,
                callback_group=self.group)
            for name, site in self.sites.items():
                ref = ('NOT SAVED' if site['depth'] is None
                       else f"{site['depth']:.3f} m")
                where = f"Slot '{name}'" if name else 'Target'
                self.get_logger().info(
                    f"{where}: looking for '{site['label']}', "
                    f'reference depth {ref}')
            if not self.sites:
                self.get_logger().warn(
                    'Every slot is empty: every goal fails with NO_MODEL')
            self.get_logger().info(
                "Ready (disabled). Enable with 'c' in the keyboard window, "
                "disable with 'v'.")

        def read_site(self, ref_file, target, single=False):
            """Return one site: its label, reference file, depth, offset."""
            label, depth, lateral = '', None, 0.0
            try:
                label, depth, lateral = load_reference(ref_file)
            except (OSError, KeyError, ValueError):
                pass    # reported at start and when it is needed
            if single:
                target = target or label or 'bottle'
            return {'label': target, 'file': str(ref_file), 'depth': depth,
                    'lateral': lateral}

        @property
        def site(self):
            return self.sites.get(self.slot)

        @property
        def ref_depth(self):
            return self.site['depth'] if self.site else None

        @property
        def ref_lateral(self):
            return self.site['lateral'] if self.site else 0.0

        @property
        def label(self):
            return self.site['label'] if self.site else ''

        def on_select(self, msg):
            self.select(msg.data, announce=False)

        def select(self, slot, announce=True):
            """Make ``slot`` the object worked on; False if it has none."""
            if announce:
                self.select_pub.publish(String(data=slot))
            if slot not in self.sites:
                slot = None
            if slot != self.slot:
                self.set_enabled(False)
                self.slot = slot
                self.tracker.samples.clear()
                self.tracker.candidates.clear()
                self.tracker.last_time = None
                self.recent_boxes.clear()
                self.estimate = None
                self.get_logger().info(
                    f"Working on slot '{slot}'" if slot is not None
                    else 'No slot selected')
            return slot is not None

        def on_detections(self, msg):
            now = time.monotonic()
            objects = [o for o in msg.objects
                       if o.label.lower() == self.label.lower()
                       and o.confidence >= self.p['min_confidence']]
            if not objects:
                self.counts['missed'] += 1
                return
            estimate = self.tracker.estimate(now)
            if estimate is not None:
                # The one closest to what is being tracked.
                obj = min(objects, key=lambda o: (
                    abs(o.position.x - estimate[0])
                    + abs(o.position.y - estimate[1])))
            else:
                obj = min(objects, key=lambda o: abs(o.position.y))
            result = self.tracker.update(now, obj.position.x, obj.position.y)
            self.counts[result] += 1
            if result != 'rejected':
                self.recent_boxes.append(
                    (obj.position.x, obj.position.y,
                     (obj.x_min, obj.y_min, obj.x_max, obj.y_max)))
            if result == 'relocked':
                self.get_logger().info('Object moved: re-locked onto it.')

        def on_enable(self, msg):
            self.set_enabled(bool(msg.data))

        def set_enabled(self, on):
            if on == self.enabled:
                return
            if on and self.ref_depth is None:
                self.get_logger().warn('No reference saved; not enabling.')
                return
            self.enabled = on
            if on:
                self.detector_pub.publish(Bool(data=True))
            self.strafe.reset()
            self.drive.reset()
            self.counts.clear()
            self.phase = None
            if not self.enabled:
                self.cmd.publish(Twist())
            self.get_logger().info(
                'Controller ENABLED' if self.enabled
                else 'Controller disabled')

        def on_goal(self, _request):
            if self.busy:
                self.get_logger().warn('Rejecting a goal: one is running')
                return GoalResponse.REJECT
            self.busy = True
            return GoalResponse.ACCEPT

        async def execute(self, handle):
            """Run one goal: centre the object and hold the depth."""
            goal = handle.request
            result = ApproachObject.Result()
            label = f"approach at '{goal.waypoint}' [{goal.command_id}]"
            timeout = (goal.timeout_s if goal.timeout_s > 0
                       else self.p['goal_timeout_s'])
            error = ''
            self.detector_pub.publish(Bool(data=True))
            try:
                if '' not in self.sites and not self.select(goal.waypoint):
                    error = 'NO_MODEL'
                elif self.ref_depth is None:
                    error = 'NO_REFERENCE'
                else:
                    # From a clean start, also if a key had it on already.
                    self.set_enabled(False)
                    self.set_enabled(True)
                    self.estimate = None
                    watch = ApproachGoal(
                        time.monotonic(), timeout, self.p['settle_s'],
                        self.p['lost_fail_s'])
                    self.get_logger().info(f'{label} started')
                while not error:
                    await sleep(self, 0.1, self.group)
                    if handle.is_cancel_requested:
                        error = 'CANCELED'
                    elif not self.enabled:
                        error = 'DISABLED'   # keyboard 'v' meanwhile
                    else:
                        now = time.monotonic()
                        outcome = watch.update(
                            now, self.phase, self.tracker.age(now))
                        feedback = ApproachObject.Feedback()
                        feedback.phase = self.phase or 'waiting'
                        if self.phase is not None:
                            depth, lateral = self.estimate
                            feedback.depth_error_m = depth - self.ref_depth
                            feedback.lateral_m = lateral
                        handle.publish_feedback(feedback)
                        if outcome == 'DONE':
                            break
                        error = outcome
            except Exception as failure:  # noqa: B902
                self.get_logger().error(f'{label} crashed: {failure!r}')
                error = 'INTERNAL_ERROR'
            finally:
                # Always off afterwards, or Nav2 could not drive.
                self.set_enabled(False)
                self.detector_pub.publish(Bool(data=False))
                self.busy = False

            if self.estimate is not None:
                result.depth_m, result.lateral_m = self.estimate
            result.success = not error
            result.error = error
            if result.success:
                self.get_logger().info(
                    f'{label} succeeded: depth {result.depth_m:.3f} m, '
                    f'offset {result.lateral_m * 100:+.1f} cm')
                handle.succeed()
            elif error == 'CANCELED':
                self.get_logger().warn(f'{label} canceled')
                handle.canceled()
            else:
                self.get_logger().error(f'{label} failed: {error}')
                handle.abort()
            return result

        def on_capture(self, _request, response):
            if self.site is None:
                response.success = False
                response.message = (
                    'No slot selected: publish its name on '
                    '/object_depth/select (ready slots: '
                    f"{', '.join(self.sites) or 'none'})")
                return response
            if len(self.recent_boxes) < 3:
                response.success = False
                response.message = 'Fewer than 3 recent detections'
                return response
            depth = statistics.median(r[0] for r in self.recent_boxes)
            lateral = statistics.median(r[1] for r in self.recent_boxes)
            box = [int(statistics.median(r[2][i] for r in self.recent_boxes))
                   for i in range(4)]
            save_reference(self.site['file'], self.label, depth, lateral,
                           box, len(self.recent_boxes))
            self.site['depth'], self.site['lateral'] = depth, lateral
            response.success = True
            response.message = (f'Saved depth {depth:.3f} m, offset '
                                f'{lateral * 100:+.1f} cm in '
                                f"{self.site['file']}")
            self.get_logger().info(response.message)
            return response

        def tick(self):
            if not self.enabled:
                return
            now = time.monotonic()
            msg = Twist()
            estimate = self.tracker.estimate(now)
            if estimate is None:
                self.phase = None
                age = self.tracker.age(now)
                status = (f"waiting for '{self.label}': "
                          f'{self.tracker.recent_count(now)} recent '
                          f"detection(s), need {int(self.p['min_samples'])}"
                          ' - holding still')
                if age > self.p['lost_warn_s'] and not self.lost_reported:
                    self.lost_reported = True
                    self.get_logger().warn(
                        f"'{self.label}' lost for {age:.1f} s; holding "
                        'still until it is seen again.')
            else:
                self.lost_reported = False
                depth, lateral, n = estimate
                vx, vy, phase = control(depth, lateral, self.ref_depth,
                                        self.strafe, self.drive, self.p,
                                        self.ref_lateral)
                msg.linear.x, msg.linear.y = vx, vy
                self.phase, self.estimate = phase, (depth, lateral)
                status = (
                    f'[{phase}] offset {lateral * 100:+.1f} cm '
                    f'(target {self.ref_lateral * 100:+.1f}), '
                    f'depth {depth:.3f} m (target {self.ref_depth:.3f}, '
                    f'error {(depth - self.ref_depth) * 100:+.1f} cm) -> '
                    f'vx {vx:+.3f}, vy {vy:+.3f} m/s | median of {n}')
            self.cmd.publish(msg)
            if now - self.last_log >= 1.0:
                self.last_log = now
                c = self.counts
                self.get_logger().info(
                    f"{status} | frames: {c['accepted']} used, "
                    f"{c['rejected']} rejected, {c['missed']} without it")
                self.counts.clear()

    rclpy.init(args=args)
    node = ObjectApproach()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.cmd.publish(Twist())
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
