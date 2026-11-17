import math

import pytest

from object_locator.geometry import (
    bbox_pixels,
    body_from_optical,
    label_matches,
    optical_from_pixel,
    unit_scale,
)

# 640x400 image, fx = fy = 500, principal point at the centre.
K = [[500.0, 0.0, 320.0], [0.0, 500.0, 200.0], [0.0, 0.0, 1.0]]


def test_principal_point_is_straight_ahead():
    assert optical_from_pixel(320, 200, 2.0, K) == (0.0, 0.0, 2.0)
    assert body_from_optical(0.0, 0.0, 2.0) == (2.0, 0.0, 0.0)


def test_right_of_and_above_centre():
    # 100 px right and 50 px above centre, 1 m away.
    x, y, z = optical_from_pixel(420, 150, 1.0, K)
    assert (x, y, z) == pytest.approx((0.2, -0.1, 1.0))
    forward, left, up = body_from_optical(x, y, z)
    assert forward == pytest.approx(1.0)
    assert left == pytest.approx(-0.2)  # right of the camera
    assert up == pytest.approx(0.1)     # above the camera


def test_scales_with_depth():
    near = optical_from_pixel(500, 300, 1.0, K)
    far = optical_from_pixel(500, 300, 3.0, K)
    assert far == pytest.approx(tuple(3 * c for c in near))


@pytest.mark.parametrize('depth', [0.0, -1.0, math.nan, math.inf])
def test_rejects_invalid_depth(depth):
    with pytest.raises(ValueError):
        optical_from_pixel(320, 200, depth, K)


def test_rejects_bad_intrinsics():
    with pytest.raises(ValueError):
        optical_from_pixel(0, 0, 1.0, [[0, 0, 0], [0, 0, 0], [0, 0, 1]])


@pytest.mark.parametrize('unit, scale', [
    ('MILLIMETER', 1e-3), ('LengthUnit.CENTIMETER', 1e-2),
    ('METER', 1.0), ('INCH', 0.0254), ('FOOT', 0.3048),
])
def test_unit_scale(unit, scale):
    assert unit_scale(unit) == pytest.approx(scale)


def test_unit_scale_uses_enum_name():
    class Unit:
        name = 'MILLIMETER'
    assert unit_scale(Unit()) == pytest.approx(1e-3)


def test_unit_scale_unknown():
    with pytest.raises(ValueError):
        unit_scale('FURLONG')


def test_bbox_pixels_clamps():
    assert bbox_pixels(-0.1, 0.25, 0.5, 1.2, 640, 400) == (0, 100, 320, 400)


def test_label_matches():
    assert label_matches('bottle', '')
    assert label_matches('Bottle', ' bottle ')
    assert not label_matches('cup', 'bottle')
