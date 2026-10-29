import math
import struct

from mlkdrg_control.oakd_pointcloud import fallback_imu_rotation
from mlkdrg_control.oakd_pointcloud import gravity_transform
from mlkdrg_control.oakd_pointcloud import points_to_cloud
from mlkdrg_control.oakd_pointcloud import update_gravity_acceleration
import numpy as np
from std_msgs.msg import Header


def test_points_to_cloud_publishes_valid_xyz_in_metres():
    header = Header()
    header.frame_id = 'oak_depth_optical_frame'
    header.stamp.sec = 42
    points = np.array([
        [1.0, 2.0, 3.0],
        [float('nan'), 0.0, 1.0],
        [4.0, 5.0, 0.0],
        [-1.0, 0.5, 2.0],
    ], dtype=np.float32)

    cloud = points_to_cloud(points, header)

    assert cloud.header == header
    assert (cloud.width, cloud.height, cloud.point_step, cloud.row_step) == (
        2, 1, 12, 24
    )
    assert [(f.name, f.offset, f.datatype) for f in cloud.fields] == [
        ('x', 0, 7), ('y', 4, 7), ('z', 8, 7)
    ]
    assert cloud.is_dense
    assert not cloud.is_bigendian
    assert struct.unpack('<6f', cloud.data) == (1.0, 2.0, 3.0, -1.0, 0.5, 2.0)


def test_points_to_cloud_handles_no_valid_depth():
    cloud = points_to_cloud(
        np.array([[0.0, 0.0, 0.0]], dtype=np.float32), Header()
    )

    assert cloud.width == 0
    assert cloud.row_step == 0
    assert bytes(cloud.data) == b''


def test_gravity_transform_tilts_optical_forward_down_in_world_frame():
    angle = math.radians(20)
    transform = gravity_transform(
        (0.0, -math.cos(angle), -math.sin(angle)),
        'oak_world', 'oak_left_camera_optical_frame'
    )

    assert transform.header.frame_id == 'oak_world'
    assert transform.child_frame_id == 'oak_left_camera_optical_frame'
    translation = transform.transform.translation
    assert (translation.x, translation.y, translation.z) == (
        0.0, 0.0, 0.0
    )

    q = transform.transform.rotation
    optical_forward_in_base = (
        2 * (q.x * q.z + q.y * q.w),
        2 * (q.y * q.z - q.x * q.w),
        1 - 2 * (q.x * q.x + q.y * q.y),
    )
    expected = (math.cos(angle), 0.0, -math.sin(angle))
    assert all(math.isclose(actual, want, abs_tol=1e-6)
               for actual, want in zip(optical_forward_in_base, expected))


def test_gravity_transform_rejects_zero_acceleration():
    try:
        gravity_transform((0.0, 0.0, 0.0), 'oak_world', 'camera_optical')
    except ValueError:
        pass
    else:
        raise AssertionError('zero acceleration must not define gravity')


def test_imu_acceleration_is_rotated_into_camera_frame_and_recovers():
    imu_to_camera = np.array([
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ])

    first = update_gravity_acceleration(
        None, (1.0, 2.0, 3.0), imu_to_camera
    )
    after_bad_sample = update_gravity_acceleration(
        first, (float('nan'), 2.0, 3.0), imu_to_camera
    )
    recovered = update_gravity_acceleration(
        after_bad_sample, (1.0, 2.0, 4.0), imu_to_camera
    )

    np.testing.assert_allclose(first, (-2.0, 1.0, 3.0))
    np.testing.assert_allclose(after_bad_sample, first)
    np.testing.assert_allclose(recovered, (-2.0, 1.0, 3.1))


def test_oak_d_imu_fallback_rotates_sensor_axes_into_left_camera():
    camera_a_to_b = np.array([
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ])

    rotation = fallback_imu_rotation(
        'BW1098OBC', 'BNO086', camera_a_to_b
    )

    np.testing.assert_allclose(rotation @ (1.0, 2.0, 3.0), (2.0, -1.0, 3.0))


def test_oak_d_imu_fallback_rejects_other_boards():
    try:
        fallback_imu_rotation('OTHER', 'BNO086', np.eye(3))
    except ValueError:
        pass
    else:
        raise AssertionError('unknown board must not use OAK-D IMU rotation')
