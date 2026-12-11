#!/usr/bin/env python3
"""Live heading display: BNO08x yaw (/bno/imu) and map heading (map -> base_link).

    source /opt/ros/jazzy/setup.bash && source ~/HCR_ws/set_ros_domain_10.bash
    python3 live_heading.py

Yaw is in degrees, counter-clockwise positive. The BNO08x origin is
arbitrary and resets when the ESP32 restarts; the map heading is only
meaningful once RTAB-Map has localized.
"""

import math

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Imu
import tf2_ros


def yaw_deg(q):
    return math.degrees(math.atan2(2 * (q.w * q.z + q.x * q.y),
                                   1 - 2 * (q.y * q.y + q.z * q.z)))


class LiveHeading(Node):

    def __init__(self):
        super().__init__('live_heading')
        self.imu = None
        self.create_subscription(Imu, '/bno/imu', self.on_imu, 20)
        self.buffer = tf2_ros.Buffer()
        self.listener = tf2_ros.TransformListener(self.buffer, self)
        self.create_timer(0.1, self.show)

    def on_imu(self, msg):
        self.imu = yaw_deg(msg.orientation)

    def show(self):
        imu = f'{self.imu:+8.2f}' if self.imu is not None else '    ----'
        try:
            t = self.buffer.lookup_transform('map', 'base_link', Time())
            m = f'{yaw_deg(t.transform.rotation):+8.2f}'
            xy = (f'x {t.transform.translation.x:+.3f}  '
                  f'y {t.transform.translation.y:+.3f}')
        except tf2_ros.TransformException:
            m, xy = '    ----', ''
        print(f'\rIMU yaw {imu} deg | map heading {m} deg | {xy}   ',
              end='', flush=True)


def main():
    rclpy.init()
    node = LiveHeading()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        print()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
