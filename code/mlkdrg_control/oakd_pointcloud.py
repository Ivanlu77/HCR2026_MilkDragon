"""Publish an OAK-D stereo point cloud as a ROS 2 PointCloud2 message."""

import math

from geometry_msgs.msg import TransformStamped
from mlkdrg_control import oak_devices
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header
from tf2_ros import TransformBroadcaster


def gravity_transform(acceleration, world_frame, optical_frame):
    """Map camera optical axes into a camera-centred gravity frame."""
    up = np.asarray(acceleration, dtype=float)
    if up.shape != (3,) or not np.isfinite(up).all():
        raise ValueError('Acceleration must be a finite 3D vector')
    magnitude = np.linalg.norm(up)
    if magnitude < 1e-6:
        raise ValueError('Acceleration is too small to determine up')
    up /= magnitude

    optical_forward = np.array((0.0, 0.0, 1.0))
    forward = optical_forward - np.dot(optical_forward, up) * up
    magnitude = np.linalg.norm(forward)
    if magnitude < 1e-6:
        raise ValueError('Camera forward axis is vertical')
    forward /= magnitude
    left = np.cross(up, forward)
    matrix = np.stack((forward, left, up))

    # Convert the optical-to-world rotation matrix to a unit quaternion.
    trace = np.trace(matrix)
    if trace > 0:
        scale = math.sqrt(trace + 1) * 2
        quaternion = (
            (matrix[2, 1] - matrix[1, 2]) / scale,
            (matrix[0, 2] - matrix[2, 0]) / scale,
            (matrix[1, 0] - matrix[0, 1]) / scale,
            scale / 4,
        )
    else:
        index = int(np.argmax(np.diag(matrix)))
        if index == 0:
            scale = math.sqrt(1 + matrix[0, 0] - matrix[1, 1]
                              - matrix[2, 2]) * 2
            quaternion = (
                scale / 4,
                (matrix[0, 1] + matrix[1, 0]) / scale,
                (matrix[0, 2] + matrix[2, 0]) / scale,
                (matrix[2, 1] - matrix[1, 2]) / scale,
            )
        elif index == 1:
            scale = math.sqrt(1 + matrix[1, 1] - matrix[0, 0]
                              - matrix[2, 2]) * 2
            quaternion = (
                (matrix[0, 1] + matrix[1, 0]) / scale,
                scale / 4,
                (matrix[1, 2] + matrix[2, 1]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
            )
        else:
            scale = math.sqrt(1 + matrix[2, 2] - matrix[0, 0]
                              - matrix[1, 1]) * 2
            quaternion = (
                (matrix[0, 2] + matrix[2, 0]) / scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
                scale / 4,
                (matrix[1, 0] - matrix[0, 1]) / scale,
            )

    transform = TransformStamped()
    transform.header.frame_id = world_frame
    transform.child_frame_id = optical_frame
    rotation = transform.transform.rotation
    rotation.x, rotation.y, rotation.z, rotation.w = quaternion
    return transform


def update_gravity_acceleration(previous, raw, imu_rotation):
    """Rotate and smooth valid IMU acceleration in the optical frame."""
    measured = imu_rotation @ np.asarray(raw, dtype=float)
    if not np.isfinite(measured).all() or np.linalg.norm(measured) < 1e-6:
        return previous
    if previous is None:
        return measured
    return 0.9 * previous + 0.1 * measured


def fallback_imu_rotation(board_name, imu_type, camera_a_to_b):
    """Use Luxonis OAK-D design axes when IMU EEPROM extrinsics are absent."""
    if board_name != 'BW1098OBC' or imu_type != 'BNO086':
        raise ValueError('No known IMU rotation for this board and sensor')
    camera_a_to_b = np.asarray(camera_a_to_b, dtype=float)
    if camera_a_to_b.shape != (3, 3) or not np.isfinite(
        camera_a_to_b
    ).all():
        raise ValueError('Invalid camera-to-camera rotation')
    return camera_a_to_b @ np.diag((-1.0, -1.0, 1.0))


def points_to_cloud(points, header):
    """Pack valid XYZ points in metres into an unorganized ROS cloud."""
    xyz = np.asarray(points, dtype=np.float32)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError('Point cloud must have shape (N, 3)')

    valid = np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > 0)
    xyz = np.ascontiguousarray(xyz[valid], dtype='<f4')
    count = len(xyz)

    return PointCloud2(
        header=header,
        height=1,
        width=count,
        fields=[
            PointField(name='x', offset=0, datatype=PointField.FLOAT32,
                       count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32,
                       count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32,
                       count=1),
        ],
        is_bigendian=False,
        point_step=12,
        row_step=count * 12,
        data=xyz.tobytes(),
        is_dense=True,
    )


class OakdPointcloud(Node):
    """Own a DepthAI stereo pipeline and publish its point clouds."""

    def __init__(self):
        super().__init__('oakd_pointcloud')
        self.declare_parameter(
            'output_topic', '/mlkdrg_control/oakd/points'
        )
        self.declare_parameter(
            'frame_id', 'oak_left_camera_optical_frame'
        )
        self.declare_parameter('world_frame', 'oak_world')
        # The navigation OAK-D (oak_devices); '' = the first free one.
        self.declare_parameter('device', oak_devices.NAV_OAK)
        output_topic = self.get_parameter('output_topic').value
        self.frame_id = self.get_parameter('frame_id').value
        self.world_frame = self.get_parameter('world_frame').value
        if self.world_frame == self.frame_id:
            raise ValueError('world_frame and frame_id must differ')
        self.publisher = self.create_publisher(
            PointCloud2, output_topic, qos_profile_sensor_data
        )
        self.tf_broadcaster = TransformBroadcaster(self)
        self.acceleration = None

        try:
            import depthai as dai
        except ImportError as exc:
            raise RuntimeError(
                'DepthAI >= 3.6 is required; install it in the Python '
                'environment running this node'
            ) from exc

        self.pipeline = oak_devices.pipeline(
            dai, str(self.get_parameter('device').value))
        left = self.pipeline.create(dai.node.Camera).build(
            dai.CameraBoardSocket.CAM_B
        )
        right = self.pipeline.create(dai.node.Camera).build(
            dai.CameraBoardSocket.CAM_C
        )
        stereo = self.pipeline.create(dai.node.StereoDepth)
        left.requestOutput((640, 400)).link(stereo.left)
        right.requestOutput((640, 400)).link(stereo.right)

        pointcloud = self.pipeline.create(dai.node.PointCloud)
        pointcloud.initialConfig.setLengthUnit(dai.LengthUnit.METER)
        pointcloud.initialConfig.setTargetCoordinateSystem(
            dai.CameraBoardSocket.CAM_B
        )
        stereo.depth.link(pointcloud.inputDepth)
        self.queue = pointcloud.outputPointCloud.createOutputQueue(
            maxSize=1, blocking=False
        )

        imu = self.pipeline.create(dai.node.IMU)
        imu.enableIMUSensor(dai.IMUSensor.ACCELEROMETER_RAW, 100)
        imu.setBatchReportThreshold(1)
        imu.setMaxBatchReports(10)
        self.imu_queue = imu.out.createOutputQueue(
            maxSize=10, blocking=False
        )
        device = self.pipeline.getDefaultDevice()
        calibration = device.readCalibration()
        try:
            imu_to_camera = np.asarray(
                calibration.getImuToCameraExtrinsics(
                    dai.CameraBoardSocket.CAM_B
                ), dtype=float
            )
            if imu_to_camera.shape != (4, 4):
                raise RuntimeError('Invalid IMU-to-camera calibration')
            self.imu_rotation = imu_to_camera[:3, :3]
        except RuntimeError:
            board_name = calibration.eepromToJson().get('boardName')
            camera_a_to_b = np.asarray(
                calibration.getCameraExtrinsics(
                    dai.CameraBoardSocket.CAM_A,
                    dai.CameraBoardSocket.CAM_B
                ), dtype=float
            )[:3, :3]
            try:
                self.imu_rotation = fallback_imu_rotation(
                    board_name, str(device.getConnectedIMU()), camera_a_to_b
                )
            except ValueError as fallback_exc:
                raise RuntimeError(
                    'IMU-to-camera calibration is unavailable and this '
                    'device has no supported fallback'
                ) from fallback_exc
            self.get_logger().warn(
                'IMU EEPROM extrinsics unavailable; using OAK-D board '
                'design rotation'
            )

        self.pipeline.start()
        self.timer = self.create_timer(0.03, self.publish_ready_data)
        self.get_logger().info(f'Publishing OAK-D points on {output_topic}')

    def publish_ready_data(self):
        """Publish the latest gravity frame and cloud without blocking."""
        if not self.pipeline.isRunning():
            raise RuntimeError('OAK-D pipeline stopped')

        latest_packet = None
        for batch in self.imu_queue.tryGetAll():
            if batch.packets:
                latest_packet = batch.packets[-1]
        if latest_packet is not None:
            raw = latest_packet.acceleroMeter
            self.acceleration = update_gravity_acceleration(
                self.acceleration, (raw.x, raw.y, raw.z),
                self.imu_rotation
            )

        stamp = self.get_clock().now().to_msg()
        if self.acceleration is not None:
            try:
                transform = gravity_transform(
                    self.acceleration, self.world_frame, self.frame_id
                )
            except ValueError as exc:
                self.get_logger().warn(f'Ignoring invalid IMU sample: {exc}')
            else:
                transform.header.stamp = stamp
                self.tf_broadcaster.sendTransform(transform)

        frame = self.queue.tryGet()
        if frame is None:
            return

        header = Header()
        header.stamp = stamp
        header.frame_id = self.frame_id
        self.publisher.publish(points_to_cloud(frame.getPoints(), header))

    def close(self):
        """Release the OAK-D device."""
        if hasattr(self, 'pipeline'):
            self.pipeline.stop()


def main(args=None):
    """Run the OAK-D point cloud node."""
    rclpy.init(args=args)
    node = None
    try:
        node = OakdPointcloud()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
