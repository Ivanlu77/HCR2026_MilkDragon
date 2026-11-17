"""Tests for the object_depth helpers (no ROS, camera or GPU needed)."""

import math

from mlkdrg_control.object_depth import (
    centre_patch,
    image_to_array,
    patch_depth,
    scale_box,
)
import numpy as np
import pytest


class FakeImage:
    """Minimal stand-in for sensor_msgs/Image."""

    def __init__(self, array, encoding):
        self.height, self.width = array.shape[:2]
        self.encoding = encoding
        self.is_bigendian = False
        self.step = array.strides[0]
        self.data = array.tobytes()


def test_centre_patch_is_central_fraction():
    assert centre_patch(100, 200, 200, 400, 0.3) == (135, 270, 165, 330)


def test_centre_patch_never_empty():
    x0, y0, x1, y1 = centre_patch(10, 10, 10.2, 10.2, 0.1)
    assert x1 > x0 and y1 > y0


def test_centre_patch_rejects_bad_fraction():
    with pytest.raises(ValueError):
        centre_patch(0, 0, 10, 10, 0.0)


def test_patch_depth_is_median_of_valid_pixels():
    depth = np.zeros((10, 10), np.float32)
    depth[4:6, 4:6] = [[1.0, 1.2], [1.1, 0.0]]   # one hole
    z, n = patch_depth(depth, (4, 4, 6, 6), 0.1, 10.0)
    assert n == 3
    assert z == pytest.approx(1.1)


def test_patch_depth_ignores_out_of_range_and_nan():
    depth = np.full((4, 4), np.nan, np.float32)
    depth[0, 0] = 0.05          # closer than depth_min
    depth[0, 1] = 20.0          # further than depth_max
    z, n = patch_depth(depth, (0, 0, 4, 4), 0.1, 10.0)
    assert n == 0 and math.isnan(z)


def test_patch_depth_clamps_patch_to_image():
    depth = np.full((4, 4), 2.0, np.float32)
    z, n = patch_depth(depth, (-5, -5, 2, 2), 0.1, 10.0)
    assert n == 4 and z == pytest.approx(2.0)


def test_image_to_array_depth_millimetres_to_metres():
    mm = np.array([[1000, 2500], [0, 65535]], np.uint16)
    out = image_to_array(FakeImage(mm, '16UC1'))
    assert out.dtype == np.float32
    assert out[0, 0] == pytest.approx(1.0)
    assert out[0, 1] == pytest.approx(2.5)


def test_image_to_array_rgb_becomes_bgr():
    rgb = np.zeros((2, 2, 3), np.uint8)
    rgb[0, 0] = (255, 0, 0)     # red in RGB
    out = image_to_array(FakeImage(rgb, 'rgb8'))
    assert tuple(out[0, 0]) == (0, 0, 255)


def test_scale_box_to_depth_resolution():
    assert scale_box((100, 50, 200, 150), (1280, 720), (640, 360)) == \
        pytest.approx((50, 25, 100, 75))
