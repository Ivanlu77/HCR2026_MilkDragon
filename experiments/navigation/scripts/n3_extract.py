#!/usr/bin/env python3
"""Extract odometry estimates from an N3 (odometry drift) bag into one CSV.

    python3 n3_extract.py <bag_dir> [out.csv]

Every row (50 Hz, on the /wheel/odom clock) holds the pose of each
estimate, all starting from the first sample:

  wheel        /wheel/odom pose (wheel encoders only, omni_drive)
  ekf          /odometry/filtered pose (the live EKF, mode recorded in the bag)
  mouse_bno    /mouse/odom body velocity, rotated by the BNO08x yaw
  wheel_bno    /wheel/odom body velocity, rotated by the BNO08x yaw
  mouse_wheel  /mouse/odom body velocity, rotated by the wheel yaw
  map          map->odom (RTAB-Map, /tf) composed with the EKF pose:
               the localized pose Nav2 uses

plus the commanded speed, the wheel speed and RTAB-Map's match ids, used
to find the lap-end pauses. The integrated estimates (mouse_bno,
wheel_bno, mouse_wheel) are plain dead reckoning of the recorded sensors,
so every source is judged on the same physical motion.
"""

import bisect
import csv
import math
import sys

import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y),
                      1 - 2 * (q.y * q.y + q.z * q.z))


def stamp(h):
    return h.stamp.sec + h.stamp.nanosec * 1e-9


def read(bag):
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag, storage_id='mcap'),
                rosbag2_py.ConverterOptions('', ''))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    want = {'/wheel/odom', '/mouse/odom', '/odometry/filtered', '/bno/imu',
            '/tf', '/cmd_vel', '/info'}
    cls = {t: get_message(types[t]) for t in want if t in types}
    data = {t: [] for t in want}
    while reader.has_next():
        topic, raw, t_rec = reader.read_next()
        if topic not in cls:
            continue
        m = deserialize_message(raw, cls[topic])
        t = t_rec * 1e-9
        if topic in ('/wheel/odom', '/mouse/odom', '/odometry/filtered'):
            p, v = m.pose.pose, m.twist.twist
            data[topic].append((t, p.position.x, p.position.y,
                                yaw_of(p.orientation), v.linear.x,
                                v.linear.y, v.angular.z))
        elif topic == '/bno/imu':
            data[topic].append((t, yaw_of(m.orientation)))
        elif topic == '/tf':
            for tr in m.transforms:
                if tr.header.frame_id == 'map' and tr.child_frame_id == 'odom':
                    q = tr.transform
                    data['/tf'].append((t, q.translation.x, q.translation.y,
                                        yaw_of(q.rotation)))
        elif topic == '/cmd_vel':
            data[topic].append((t, math.hypot(m.linear.x, m.linear.y),
                                m.angular.z))
        elif topic == '/info':
            data[topic].append((t, m.proximity_detection_id,
                                m.loop_closure_id))
    return data


class Series:
    """Last value at or before a time."""

    def __init__(self, rows):
        self.t = [r[0] for r in rows]
        self.rows = rows

    def at(self, t):
        i = bisect.bisect_right(self.t, t) - 1
        return self.rows[i] if i >= 0 else None


def unwrap_step(a, b):
    return (b - a + math.pi) % (2 * math.pi) - math.pi


def main():
    bag = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else bag.rstrip('/') + '_poses.csv'
    d = read(bag)
    wheel = d['/wheel/odom']
    mouse, ekf, bno = (Series(d['/mouse/odom']), Series(d['/odometry/filtered']),
                       Series(d['/bno/imu']))
    tf, cmd, info = Series(d['/tf']), Series(d['/cmd_vel']), Series(d['/info'])
    print({k: len(v) for k, v in d.items()})

    # Dead-reckoned combinations, on the wheel clock (50 Hz).
    est = {k: [0.0, 0.0] for k in ('mouse_bno', 'wheel_bno', 'mouse_wheel')}
    t0 = wheel[0][0]
    w0 = wheel[0]
    b_first = bno.at(t0) or d['/bno/imu'][0]
    b_yaw0 = b_first[1]
    rows = []
    prev = None
    for w in wheel:
        t = w[0]
        b = bno.at(t)
        m = mouse.at(t)
        e = ekf.at(t)
        if b is None or m is None or e is None:
            continue
        yaw_bno = unwrap_step(b_yaw0, b[1])        # relative to the start
        yaw_wheel = unwrap_step(w0[3], w[3])
        if prev is not None:
            dt = t - prev[0]
            if 0 < dt < 0.5:
                for name, (vx, vy, yaw) in {
                    'mouse_bno': (m[4], m[5], (yaw_bno + prev[1]) / 2),
                    'wheel_bno': (w[4], w[5], (yaw_bno + prev[1]) / 2),
                    'mouse_wheel': (m[4], m[5], (yaw_wheel + prev[2]) / 2),
                }.items():
                    est[name][0] += (vx * math.cos(yaw) - vy * math.sin(yaw)) * dt
                    est[name][1] += (vx * math.sin(yaw) + vy * math.cos(yaw)) * dt
        # wheel pose relative to its start, rotated into the start frame
        c, s = math.cos(-w0[3]), math.sin(-w0[3])
        dxw, dyw = w[1] - w0[1], w[2] - w0[2]
        mo = tf.at(t)
        if mo is not None:
            cm, sm = math.cos(mo[3]), math.sin(mo[3])
            map_x = mo[1] + cm * e[1] - sm * e[2]
            map_y = mo[2] + sm * e[1] + cm * e[2]
            map_yaw = mo[3] + e[3]
        else:
            map_x = map_y = map_yaw = float('nan')
        cv = cmd.at(t)
        inf = info.at(t)
        rows.append([
            round(t - t0, 3),
            c * dxw - s * dyw, s * dxw + c * dyw, yaw_wheel,
            e[1], e[2], e[3],
            est['mouse_bno'][0], est['mouse_bno'][1], yaw_bno,
            est['wheel_bno'][0], est['wheel_bno'][1], yaw_bno,
            est['mouse_wheel'][0], est['mouse_wheel'][1], yaw_wheel,
            map_x, map_y, map_yaw,
            cv[1] if cv and t - cv[0] < 0.6 else 0.0,
            cv[2] if cv and t - cv[0] < 0.6 else 0.0,
            math.hypot(w[4], w[5]), w[6],
            inf[1] if inf else 0, inf[2] if inf else 0,
        ])
        prev = (t, yaw_bno, yaw_wheel)

    head = ['t',
            'wheel_x', 'wheel_y', 'wheel_yaw',
            'ekf_x', 'ekf_y', 'ekf_yaw',
            'mouse_bno_x', 'mouse_bno_y', 'mouse_bno_yaw',
            'wheel_bno_x', 'wheel_bno_y', 'wheel_bno_yaw',
            'mouse_wheel_x', 'mouse_wheel_y', 'mouse_wheel_yaw',
            'map_x', 'map_y', 'map_yaw',
            'cmd_v', 'cmd_w', 'wheel_v', 'wheel_w', 'proximity_id',
            'loop_id']
    with open(out, 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(head)
        for r in rows:
            wr.writerow([r[0]] + [round(v, 5) if isinstance(v, float) else v
                                  for v in r[1:]])
    print(f'{len(rows)} rows -> {out}')


if __name__ == '__main__':
    main()
