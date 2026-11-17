"""Pixel and depth to 3D maths for object_locator, free of ROS and DepthAI.

Two camera conventions are used:

* optical: +x right, +y down, +z forward (out of the lens). This is how
  image pixels and camera intrinsics are defined.
* body (ROS REP 103): +x forward, +y left, +z up. This is what a robot
  usually wants: "0.8 m ahead, 0.1 m to the left".
"""

import math

# Checked in order: CENTIMETER and MILLIMETER both contain "METER".
_UNIT_SCALES = (
    ('MILLIMETER', 1e-3),
    ('CENTIMETER', 1e-2),
    ('METER', 1.0),
    ('INCH', 0.0254),
    ('FOOT', 0.3048),
)


def unit_scale(unit):
    """Return metres per unit for a DepthAI LengthUnit (or its name)."""
    name = str(getattr(unit, 'name', unit)).upper()
    for key, scale in _UNIT_SCALES:
        if key in name:
            return scale
    raise ValueError(f'Unknown length unit: {unit!r}')


def optical_from_pixel(u, v, depth, intrinsics):
    """Back-project pixel (u, v) at forward depth (metres) to optical XYZ.

    intrinsics is the 3x3 camera matrix [[fx, 0, cx], [0, fy, cy], ...]
    of the image the pixel coordinates belong to.
    """
    fx, cx = intrinsics[0][0], intrinsics[0][2]
    fy, cy = intrinsics[1][1], intrinsics[1][2]
    if fx <= 0 or fy <= 0:
        raise ValueError('Focal lengths must be positive')
    if not math.isfinite(depth) or depth <= 0:
        raise ValueError('Depth must be positive and finite')
    return (u - cx) * depth / fx, (v - cy) * depth / fy, depth


def body_from_optical(x, y, z):
    """Convert optical (right, down, forward) to body (forward, left, up)."""
    return z, -x, -y


def bbox_pixels(xmin, ymin, xmax, ymax, width, height):
    """Turn a normalised bounding box into clamped integer pixel corners."""
    def clamp(value, limit):
        return int(round(min(max(value, 0.0), 1.0) * limit))

    return (
        clamp(xmin, width), clamp(ymin, height),
        clamp(xmax, width), clamp(ymax, height),
    )


def label_matches(label, target):
    """Case-insensitive label match; an empty target matches everything."""
    target = target.strip().lower()
    return not target or label.strip().lower() == target
