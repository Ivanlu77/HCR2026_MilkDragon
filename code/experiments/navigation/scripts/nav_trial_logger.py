#!/usr/bin/env python3
"""
Passive logger for navigation trials (experiments N1 and N2).

Every goal sent to /navigation/move_to (console "Go", Task Manager, nav
scripts) becomes one trial. Nothing is commanded; the node only listens.

Per trial it records:
  * the goal (end of Nav2's global plan) and the nearest named waypoint;
  * the MoveTo outcome and error (from move_to_server's log), duration;
  * the pose when MoveTo ended and, if the console's fine positioning
    (/object_approach/align) follows, the pose when that ended;
  * the travelled and the first planned path length;
  * collision monitor stop / slowdown events and time spent stopped;
  * the minimum clearance between the footprint and /obstacles;
  * the most recoveries reported.

Files, in ``out_dir`` (default: experiments/navigation/data):
  trials.csv              one row per trial, appended
  traces/trial_NNN.csv    10 Hz pose, speed, monitor state, clearance

The experimental condition is a label stored in each row; change it with
  ros2 topic pub --once /experiment/condition std_msgs/msg/String "data: B_static"
"""

import csv
import math
import os
import re
import time
from pathlib import Path

import numpy as np
import rclpy
import yaml
from action_msgs.msg import GoalStatus, GoalStatusArray
from nav2_msgs.msg import CollisionMonitorState
from nav_msgs.msg import Odometry, Path as NavPath
from rcl_interfaces.msg import Log
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import String
from xlerobot_interfaces.action import MoveTo
import tf2_ros

TERMINAL = {GoalStatus.STATUS_SUCCEEDED: 'SUCCEEDED',
            GoalStatus.STATUS_CANCELED: 'CANCELED',
            GoalStatus.STATUS_ABORTED: 'ABORTED'}
HALF_X = 0.15   # footprint half length / width (config/nav2.yaml)
HALF_Y = 0.15
ALIGN_WAIT_S = 4.0  # how long after MoveTo success to wait for an align goal

TRIAL_FIELDS = [
    'trial', 'condition', 'wall_time', 'waypoint', 'goal_x', 'goal_y',
    'goal_yaw_deg', 'start_x', 'start_y', 'start_yaw_deg',
    'nav_status', 'nav_error', 'nav_duration_s',
    'nav_end_x', 'nav_end_y', 'nav_end_yaw_deg',
    'nav_err_along_m', 'nav_err_lateral_m', 'nav_err_dist_m', 'nav_err_yaw_deg',
    'align_status', 'align_duration_s',
    'final_x', 'final_y', 'final_yaw_deg',
    'final_err_dist_m', 'final_err_yaw_deg',
    'total_duration_s', 'path_length_m', 'planned_length_m', 'path_ratio',
    'max_recoveries', 'stop_events', 'stop_time_s', 'slowdown_time_s',
    'min_clearance_m', 'notes',
]
TRACE_FIELDS = ['t', 'x', 'y', 'yaw_deg', 'v', 'stage', 'monitor',
                'clearance_m']


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y),
                      1 - 2 * (q.y * q.y + q.z * q.z))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def quat_matrix(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def gid(goal_info):
    return bytes(goal_info.goal_id.uuid).hex()


class TrialLogger(Node):

    def __init__(self):
        super().__init__('nav_trial_logger')
        default_out = Path(__file__).resolve().parents[4] / 'experiments/navigation/data'
        self.out = Path(self.declare_parameter(
            'out_dir', str(default_out)).value)
        self.waypoint_file = Path(os.path.expanduser(self.declare_parameter(
            'waypoints', '').value or self._active_waypoints()))
        self.condition = self.declare_parameter('condition', 'A_clear').value
        (self.out / 'traces').mkdir(parents=True, exist_ok=True)
        self.trials_csv = self.out / 'trials.csv'
        if not self.trials_csv.exists():
            with open(self.trials_csv, 'w', newline='') as f:
                csv.DictWriter(f, TRIAL_FIELDS).writeheader()
        self.count = self._last_trial()

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        latched = QoSProfile(depth=10,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        best = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(
            GoalStatusArray, '/navigation/move_to/_action/status',
            self.on_nav_status, latched)
        self.create_subscription(
            GoalStatusArray, '/object_approach/align/_action/status',
            self.on_align_status, latched)
        self.create_subscription(
            MoveTo.Impl.FeedbackMessage, '/navigation/move_to/_action/feedback',
            self.on_nav_feedback, 10)
        self.create_subscription(NavPath, '/plan', self.on_plan, 10)
        self.create_subscription(Log, '/rosout', self.on_log, 100)
        self.create_subscription(Odometry, '/odometry/filtered',
                                 self.on_odom, 20)
        self.create_subscription(CollisionMonitorState,
                                 '/collision_monitor_state',
                                 self.on_monitor, 10)
        self.create_subscription(PointCloud2, '/obstacles',
                                 self.on_obstacles, best)
        self.create_subscription(String, '/experiment/condition',
                                 self.on_condition, 10)
        self.create_subscription(String, '/experiment/note',
                                 self.on_note, 10)

        self.trial = None          # the trial being recorded
        self.done_goals = set()    # nav goal ids already logged
        self.done_align = set()
        self.speed = 0.0
        self.monitor = 0
        self.clearance = float('nan')
        self.pending_note = ''
        self.create_timer(0.1, self.tick)
        self.get_logger().info(
            f'Logging trials to {self.trials_csv} (condition '
            f'{self.condition!r}, waypoints {self.waypoint_file})')

    # ---- setup helpers ------------------------------------------------

    @staticmethod
    def _active_waypoints():
        root = Path.home() / 'HCR_ws' / 'map_sets'
        active = (root / 'active').read_text().strip() \
            if (root / 'active').exists() else '1'
        return str(root / active / 'waypoints.yaml')

    def _waypoints(self):
        try:
            data = yaml.safe_load(self.waypoint_file.read_text()) or {}
            return data.get('waypoints', {}) or {}
        except OSError:
            return {}

    def _last_trial(self):
        with open(self.trials_csv) as f:
            rows = list(csv.DictReader(f))
        return max((int(r['trial']) for r in rows if r['trial']), default=0)

    def pose(self):
        try:
            t = self.tf_buffer.lookup_transform('map', 'base_link', Time())
        except tf2_ros.TransformException:
            return None
        tr = t.transform.translation
        return (tr.x, tr.y, yaw_of(t.transform.rotation))

    # ---- inputs -------------------------------------------------------

    def on_condition(self, msg):
        self.condition = msg.data.strip() or self.condition
        self.get_logger().info(f'Condition is now {self.condition!r}')

    def on_note(self, msg):
        if self.trial:
            self.trial['notes'].append(msg.data)
        else:
            self.pending_note = msg.data
        self.get_logger().info(f'Note: {msg.data}')

    def on_nav_feedback(self, msg):
        if self.trial and bytes(msg.goal_id.uuid).hex() == self.trial['nav_id']:
            self.trial['recoveries'] = max(
                self.trial['recoveries'], msg.feedback.number_of_recoveries)

    def on_odom(self, msg):
        v = msg.twist.twist.linear
        self.speed = math.hypot(v.x, v.y)

    def on_monitor(self, msg):
        self.monitor = msg.action_type

    def on_obstacles(self, msg):
        if self.trial is None:
            return
        try:
            t = self.tf_buffer.lookup_transform(
                'base_link', msg.header.frame_id, Time())
        except tf2_ros.TransformException:
            return
        pts = point_cloud2.read_points_numpy(
            msg, field_names=('x', 'y', 'z'), skip_nans=True)
        if pts.size == 0:
            return
        r = quat_matrix(t.transform.rotation)
        tr = t.transform.translation
        p = pts @ r.T + np.array([tr.x, tr.y, tr.z])
        p = p[(p[:, 2] > -0.05) & (p[:, 2] < 1.6)]
        if p.size == 0:
            return
        dx = np.maximum(np.abs(p[:, 0]) - HALF_X, 0.0)
        dy = np.maximum(np.abs(p[:, 1]) - HALF_Y, 0.0)
        self.clearance = float(np.min(np.hypot(dx, dy)))
        tr_ = self.trial
        tr_['min_clearance'] = min(tr_['min_clearance'], self.clearance)

    def on_plan(self, msg):
        if self.trial is None or not msg.poses:
            return
        if self.trial['goal'] is None:
            end = msg.poses[-1].pose
            self.trial['goal'] = (end.position.x, end.position.y,
                                  yaw_of(end.orientation))
            xy = np.array([[p.pose.position.x, p.pose.position.y]
                           for p in msg.poses])
            self.trial['planned'] = float(
                np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1)))

    def on_log(self, msg):
        if self.trial is None or msg.name != 'move_to_server':
            return
        m = re.search(r'failed: (\S+)', msg.msg)
        if m:
            self.trial['nav_error'] = m.group(1)

    def on_nav_status(self, msg):
        for s in msg.status_list:
            key = gid(s.goal_info)
            if key in self.done_goals:
                continue
            if self.trial is None and s.status in (
                    GoalStatus.STATUS_ACCEPTED, GoalStatus.STATUS_EXECUTING):
                self.start_trial(key)
            if self.trial and self.trial['nav_id'] == key \
                    and s.status in TERMINAL and self.trial['nav_status'] is None:
                self.trial['nav_status'] = TERMINAL[s.status]
                self.trial['nav_end_t'] = time.monotonic()
                self.trial['nav_end_pose'] = self.pose()
                self.done_goals.add(key)

    def on_align_status(self, msg):
        if self.trial is None or self.trial['nav_status'] != 'SUCCEEDED':
            return
        for s in msg.status_list:
            key = gid(s.goal_info)
            if key in self.done_align:
                continue
            if self.trial['align_id'] is None and s.status in (
                    GoalStatus.STATUS_ACCEPTED, GoalStatus.STATUS_EXECUTING):
                self.trial['align_id'] = key
            if key == self.trial['align_id'] and s.status in TERMINAL:
                self.trial['align_status'] = TERMINAL[s.status]
                self.trial['align_end_t'] = time.monotonic()
                self.done_align.add(key)

    # ---- trial bookkeeping ---------------------------------------------

    def start_trial(self, key):
        self.count += 1
        now = time.monotonic()
        self.trial = {
            'n': self.count, 'nav_id': key, 't0': now,
            'wall': time.strftime('%Y-%m-%d %H:%M:%S'),
            'condition': self.condition, 'start': self.pose(),
            'goal': None, 'planned': float('nan'),
            'nav_status': None, 'nav_error': '', 'nav_end_t': None,
            'nav_end_pose': None, 'align_id': None, 'align_status': '',
            'align_end_t': None, 'recoveries': 0, 'stops': 0,
            'stop_time': 0.0, 'slow_time': 0.0, 'last_monitor': 0,
            'min_clearance': float('inf'), 'length': 0.0, 'last_xy': None,
            'trace': [], 'notes': [self.pending_note] if self.pending_note
            else [],
        }
        self.pending_note = ''
        self.get_logger().info(
            f'Trial {self.count} started ({self.condition})')

    def tick(self):
        tr = self.trial
        if tr is None:
            return
        now = time.monotonic()
        p = self.pose()
        if p is not None:
            if tr['last_xy'] is not None:
                step = math.dist(tr['last_xy'], p[:2])
                if step < 0.5:   # ignore localization jumps
                    tr['length'] += step
            tr['last_xy'] = p[:2]
            stage = 'NAV' if tr['nav_status'] is None else (
                'ALIGN' if tr['align_id'] and tr['align_end_t'] is None
                else 'WAIT')
            tr['trace'].append([
                round(now - tr['t0'], 2), round(p[0], 4), round(p[1], 4),
                round(math.degrees(p[2]), 2), round(self.speed, 3), stage,
                self.monitor, round(self.clearance, 3)
                if math.isfinite(self.clearance) else ''])
        if self.monitor == CollisionMonitorState.STOP:
            tr['stop_time'] += 0.1
            if tr['last_monitor'] != CollisionMonitorState.STOP:
                tr['stops'] += 1
        elif self.monitor == CollisionMonitorState.SLOWDOWN:
            tr['slow_time'] += 0.1
        tr['last_monitor'] = self.monitor

        if tr['nav_status'] is None:
            return
        if tr['nav_status'] != 'SUCCEEDED':
            self.finish()
        elif tr['align_id'] is None:
            if now - tr['nav_end_t'] > ALIGN_WAIT_S:
                self.finish()
        elif tr['align_end_t'] is not None:
            self.finish()

    def finish(self):
        tr, self.trial = self.trial, None
        wps = self._waypoints()
        goal = tr['goal']
        name = ''
        if goal is not None and wps:
            name, d = min(((k, math.dist((v['x'], v['y']), goal[:2]))
                           for k, v in wps.items()), key=lambda kv: kv[1])
            if d > 0.3:
                name = f'({goal[0]:.2f},{goal[1]:.2f})'
            else:   # the waypoint's own heading (Nav2's plan has none)
                goal = (wps[name]['x'], wps[name]['y'],
                        math.radians(wps[name].get('yaw_degrees', 0.0)))

        def errors(p):
            if p is None or goal is None:
                return [''] * 4
            dx, dy = p[0] - goal[0], p[1] - goal[1]
            c, s = math.cos(goal[2]), math.sin(goal[2])
            return [round(c * dx + s * dy, 4), round(-s * dx + c * dy, 4),
                    round(math.hypot(dx, dy), 4),
                    round(math.degrees(wrap(p[2] - goal[2])), 2)]

        def fmt(p):
            return ['', '', ''] if p is None else [
                round(p[0], 4), round(p[1], 4), round(math.degrees(p[2]), 2)]

        final = self.pose()
        end_t = tr['align_end_t'] or tr['nav_end_t']
        ne = errors(tr['nav_end_pose'])
        fe = errors(final)
        start = tr['start']
        straight = math.dist(start[:2], goal[:2]) if start and goal else 0
        row = dict(zip(TRIAL_FIELDS, [
            tr['n'], tr['condition'], tr['wall'], name,
            *fmt(goal), *fmt(start),
            tr['nav_status'], tr['nav_error'],
            round(tr['nav_end_t'] - tr['t0'], 2),
            *fmt(tr['nav_end_pose']), *ne,
            tr['align_status'],
            round(tr['align_end_t'] - tr['nav_end_t'], 2)
            if tr['align_end_t'] else '',
            *fmt(final), fe[2], fe[3],
            round(end_t - tr['t0'], 2), round(tr['length'], 3),
            round(tr['planned'], 3) if math.isfinite(tr['planned']) else '',
            round(tr['length'] / straight, 3) if straight > 0.05 else '',
            tr['recoveries'], tr['stops'], round(tr['stop_time'], 1),
            round(tr['slow_time'], 1),
            round(tr['min_clearance'], 3)
            if math.isfinite(tr['min_clearance']) else '',
            ' | '.join(tr['notes']),
        ]))
        with open(self.trials_csv, 'a', newline='') as f:
            csv.DictWriter(f, TRIAL_FIELDS).writerow(row)
        with open(self.out / 'traces' / f'trial_{tr["n"]:03d}.csv', 'w',
                  newline='') as f:
            w = csv.writer(f)
            w.writerow(TRACE_FIELDS)
            w.writerows(tr['trace'])
        self.get_logger().info(
            f'Trial {tr["n"]} -> {name}: {tr["nav_status"]} '
            f'{tr["nav_error"]} align={tr["align_status"] or "-"} '
            f'err={fe[2]} m, {row["total_duration_s"]} s')


def main():
    rclpy.init()
    node = TrialLogger()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node.trial is not None and node.trial['nav_status'] is not None:
            node.finish()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
