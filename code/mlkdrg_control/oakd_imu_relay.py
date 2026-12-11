"""Relabel raw IMU samples for the old OAK-D's measured sensor axes."""

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu


class OakdImuRelay(Node):
    """Feed unmodified gyro/acceleration into an orientation filter."""

    def __init__(self):
        super().__init__('oakd_imu_relay')
        self.declare_parameter('input_topic', '/oak/imu/data')
        self.declare_parameter('output_topic', '/oak/imu/corrected_raw')
        self.declare_parameter('output_frame', 'oak_imu_corrected')
        self.output_frame = self.get_parameter('output_frame').value
        self.publisher = self.create_publisher(
            Imu, self.get_parameter('output_topic').value,
            qos_profile_sensor_data,
        )
        self.subscription = self.create_subscription(
            Imu, self.get_parameter('input_topic').value,
            self.on_imu, qos_profile_sensor_data,
        )

    def on_imu(self, raw):
        message = Imu()
        message.header.stamp = raw.header.stamp
        message.header.frame_id = self.output_frame
        # The BNO086 rotation vector does not use the same world convention
        # as RTAB-Map. Madgwick reconstructs ENU orientation from gyro/accel.
        message.orientation.w = 1.0
        message.orientation_covariance[0] = -1.0
        message.angular_velocity = raw.angular_velocity
        message.angular_velocity_covariance = raw.angular_velocity_covariance
        message.linear_acceleration = raw.linear_acceleration
        message.linear_acceleration_covariance = raw.linear_acceleration_covariance
        self.publisher.publish(message)


def main(args=None):
    rclpy.init(args=args)
    node = OakdImuRelay()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
