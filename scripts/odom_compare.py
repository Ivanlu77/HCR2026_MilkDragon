#!/usr/bin/env python3
"""
Compare the odometry sources in a rosbag after a tape-measured drive.

Record while driving (keyboard), then stop the recording:

    ros2 bag record -o ~/odom_test /wheel/odom /mouse/odom \
        /odometry/filtered /phone/imu /oak/imu/data_filtered

Analyse:

    python3 scripts/odom_compare.py ~/odom_test

For each translation source (wheels, mouse) the body-frame velocity is
integrated with the EKF heading, so the comparison isolates translation.
Heading sources are compared by their net yaw change. Compare the printed
end displacement against the tape measure.
"""

import math
import sys

import rclpy.serialization
import rosbag2_py
from rosidl_runtime_py.utilities import get_message


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y),
                      1 - 2 * (q.y * q.y + q.z * q.z))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def read(path):
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path),
                rosbag2_py.ConverterOptions('', ''))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    out = {name: [] for name in types}
    while reader.has_next():
        topic, data, stamp = reader.read_next()
        msg = rclpy.serialization.deserialize_message(
            data, get_message(types[topic]))
        out[topic].append((stamp * 1e-9, msg))
    return out


def heading_at(heading, t):
    """Most recent EKF yaw at time t (heading is a sorted list)."""
    lo, hi = 0, len(heading) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if heading[mid][0] <= t:
            lo = mid
        else:
            hi = mid - 1
    return heading[lo][1]


def integrate_twist(samples, heading):
    x = y = length = 0.0
    last = None
    for t, msg in samples:
        if last is not None:
            dt = min(t - last, 0.2)
            vx = msg.twist.twist.linear.x
            vy = msg.twist.twist.linear.y
            th = heading_at(heading, t)
            x += (vx * math.cos(th) - vy * math.sin(th)) * dt
            y += (vx * math.sin(th) + vy * math.cos(th)) * dt
            length += math.hypot(vx, vy) * dt
        last = t
    return x, y, length


def net_yaw(samples, getter):
    total, prev = 0.0, None
    for _, msg in samples:
        a = getter(msg)
        if prev is not None:
            total += wrap(a - prev)
        prev = a
    return math.degrees(total)


def main():
    bag = read(sys.argv[1])
    filt = bag.get('/odometry/filtered', [])
    if not filt:
        sys.exit('No /odometry/filtered in the bag')
    heading = [(t, yaw_of(m.pose.pose.orientation)) for t, m in filt]
    duration = filt[-1][0] - filt[0][0]
    print(f'Duration {duration:.1f} s\n')

    p0, p1 = filt[0][1].pose.pose.position, filt[-1][1].pose.pose.position
    ekf_len = sum(
        math.hypot(b.pose.pose.position.x - a.pose.pose.position.x,
                   b.pose.pose.position.y - a.pose.pose.position.y)
        for (_, a), (_, b) in zip(filt, filt[1:]))
    print('Translation (end displacement from start, path length)')
    print(f'  EKF    dx={p1.x - p0.x:+.3f} dy={p1.y - p0.y:+.3f} '
          f'|d|={math.hypot(p1.x - p0.x, p1.y - p0.y):.3f} m  '
          f'path {ekf_len:.3f} m')
    for name, topic in (('wheels', '/wheel/odom'), ('mouse', '/mouse/odom')):
        samples = bag.get(topic, [])
        if not samples:
            print(f'  {name:6s} no messages')
            continue
        x, y, length = integrate_twist(samples, heading)
        rate = len(samples) / duration if duration else 0
        print(f'  {name:6s} dx={x:+.3f} dy={y:+.3f} |d|={math.hypot(x, y):.3f} m'
              f'  path {length:.3f} m  ({rate:.0f} Hz)')

    print('\nHeading (net yaw change)')
    print(f'  EKF        {net_yaw(filt, lambda m: yaw_of(m.pose.pose.orientation)):+8.1f} deg')
    for name, topic in (('phone', '/phone/imu'),):
        samples = bag.get(topic, [])
        if samples:
            print(f'  {name:10s} {net_yaw(samples, lambda m: yaw_of(m.orientation)):+8.1f} deg')
    gyro = bag.get('/oak/imu/data_filtered', [])
    if gyro:
        total, last = 0.0, None
        for t, m in gyro:
            if last is not None:
                total += m.angular_velocity.z * min(t - last, 0.2)
            last = t
        print(f'  OAK gyro   {math.degrees(total):+8.1f} deg')
    wheel = bag.get('/wheel/odom', [])
    if wheel:
        total, last = 0.0, None
        for t, m in wheel:
            if last is not None:
                total += m.twist.twist.angular.z * min(t - last, 0.2)
            last = t
        print(f'  wheels     {math.degrees(total):+8.1f} deg')


if __name__ == '__main__':
    main()
