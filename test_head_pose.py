"""Synthetic checks: project a known head pose onto a virtual camera and recover it. Run: python test_head_pose.py"""
from pathlib import Path

import cv2
import numpy as np

from head_pose import ORIGIN_ID, HeadPoseEstimator, intersect_plane, load_canonical_face, locate_in_depth

MODEL = Path(__file__).parent / "models" / "canonical_face_model.obj"
W, H = 640, 360
K = np.array([[500.0, 0, W / 2], [0, 500.0, H / 2], [0, 0, 1]])
DIST = np.zeros(5)
# Head axes in camera coordinates when upright and facing the camera: left ear = image right, up = image up,
# face direction = back toward the lens.
FACING_CAMERA = np.diag([1.0, -1.0, -1.0])


def rot(axis, deg):
    v = np.zeros(3)
    v["xyz".index(axis)] = np.radians(deg)
    return cv2.Rodrigues(v)[0]


def head_rotation(yaw, pitch, roll):
    # Turning left swings +Z toward +X (about +Y); looking up swings +Z toward +Y; tilting left swings +Y toward +X.
    return FACING_CAMERA @ rot("y", yaw) @ rot("x", -pitch) @ rot("z", -roll)


def render(R, origin, scale):
    face = load_canonical_face(MODEL)
    pts_cam = (face - face[ORIGIN_ID]) * scale @ R.T + origin
    px = cv2.projectPoints(pts_cam, np.zeros(3), np.zeros(3), K, DIST)[0].reshape(-1, 2)
    depth = np.zeros((H, W), np.uint16)
    for (u, v), z in zip(np.round(px).astype(int), pts_cam[:, 2]):
        if 0 <= u < W and 0 <= v < H:
            depth[v, u] = z * 1000
    return px, depth


def test_recovers_pose_and_true_distance():
    est = HeadPoseEstimator(MODEL, K, DIST)
    origin = np.array([0.05, -0.03, 0.80])
    for yaw, pitch, roll in [(0, 0, 0), (30, 0, 0), (-30, 0, 0), (0, 20, 0), (0, -20, 0), (0, 0, 15), (25, -15, 10)]:
        # A face 10% bigger than average: without depth PnP puts it too close; stereo should fix that.
        px, depth = render(head_rotation(yaw, pitch, roll), origin, scale=1.1)

        pose = est.estimate(px, depth)
        assert pose.depth_source == "stereo"
        assert np.linalg.norm(pose.position - origin) < 0.005, pose.position
        assert abs(pose.scale - 1.1) < 0.01, pose.scale
        got = pose.angles
        assert abs(got[0] - yaw) < 0.5 and abs(got[1] - pitch) < 0.5, (yaw, pitch, roll, got)
        if yaw == pitch == 0:
            assert abs(got[2] - roll) < 0.5, (roll, got)

        no_depth = est.estimate(px)
        assert no_depth.depth_source == "face-size"
        assert abs(no_depth.position[2] - origin[2] / 1.1) < 0.01, no_depth.position


def test_turning_left_points_to_image_right():
    pose_left = HeadPoseEstimator(MODEL, K, DIST).estimate(render(head_rotation(30, 0, 0), np.array([0, 0, 0.8]), 1)[0])
    assert pose_left.forward[0] > 0.4 and pose_left.forward[2] < 0


def test_intersect_plane():
    camera_plane = (np.zeros(3), np.array([0.0, 0, 1]))
    head = np.array([0.1, -0.05, 0.8])
    hit = intersect_plane(head, np.array([0.0, 0, -1]), *camera_plane)
    assert np.allclose(hit, [0.1, -0.05, 0])
    assert intersect_plane(head, np.array([0.0, 0, 1]), *camera_plane) is None  # facing away
    assert intersect_plane(head, np.array([1.0, 0, 0]), *camera_plane) is None  # parallel


def test_locate_in_depth():
    """A head 1.1 m away in a box of background 3 m away is found; an empty box says nobody; a box of holes
    says nothing either way."""
    K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    depth = np.full((480, 640), 3000, np.uint16)
    depth[100:200, 300:380] = 1100
    depth[140:150, 330:340] = 0  # a hole in the hair
    p, known = locate_in_depth(depth, (280, 80, 400, 220), 1.05, K)
    assert known and np.allclose(p, np.linalg.solve(K, [339.5, 149.5, 1]) * 1.1, atol=0.02), p
    p, known = locate_in_depth(np.full((480, 640), 3000, np.uint16), (280, 80, 400, 220), 1.05, K)
    assert p is None and known
    p, known = locate_in_depth(np.zeros((480, 640), np.uint16), (280, 80, 400, 220), 1.05, K)
    assert p is None and not known
    # A head turned away: dark hair gives holes, a sliver of neck, the background measured around it.
    turned = np.full((480, 640), 2500, np.uint16)
    turned[100:200, 300:380] = 0
    turned[195:200, 320:360] = 1150
    p, known = locate_in_depth(turned, (280, 80, 400, 220), 1.05, K)
    assert p is None and not known


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
