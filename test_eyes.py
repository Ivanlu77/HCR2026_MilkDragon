"""Synthetic checks for the eye model and iris refinement. Run: python test_eyes.py"""
from pathlib import Path

import cv2
import numpy as np

from eyes import EYE_RADIUS, EyeModel, IrisFusion, from_head_angles, refine_iris
from head_pose import HeadPose

MODEL = Path(__file__).parent / "models" / "canonical_face_model.obj"
K = np.array([[2975.0, 0, 2028], [0, 2975.0, 1520], [0, 0, 1]])
FACING_CAMERA = np.diag([1.0, -1.0, -1.0])


def synthetic_eye(center, iris_r=29.0, size=(400, 200), ss=8, noise=3.0, seed=0, half_height=24):
    """Skin, an almond-shaped eye opening, and an iris + pupil partly hidden by the lids, antialiased."""
    w, h = size
    yy, xx = (np.mgrid[0:h * ss, 0:w * ss] + 0.5) / ss - 0.5  # sample centres, with pixel i centred on i
    cx, cy, hw, hh = w / 2, h / 2, 80, half_height
    opening = np.abs(yy - cy) < hh * np.clip(1 - ((xx - cx) / hw) ** 2, 0, None)
    r = np.hypot(xx - center[0], yy - center[1])
    img = np.where(opening, np.where(r < iris_r, np.where(r < 0.35 * iris_r, 25, 75), 215), 140).astype(np.float32)
    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    img += np.random.default_rng(seed).normal(0, noise, img.shape)
    t = np.linspace(-1, 1, 12)
    contour = np.r_[np.c_[cx + hw * t, cy - hh * (1 - t**2)], np.c_[cx - hw * t, cy + hh * (1 - t**2)]]
    return np.clip(img, 0, 255).astype(np.uint8), contour


def test_refine_iris_subpixel_x():
    # Wide-open and narrow (looking down: only a band of iris between the lids) eyes; the radius guess 8% off.
    for half_height in (24, 12):
        for i, true in enumerate([(200.3, 101.7), (172.6, 98.2), (231.8, 103.4)]):
            gray, contour = synthetic_eye(true, seed=i, half_height=half_height)
            guess = np.add(true, (6, -3))
            got = refine_iris(gray, guess, 29.0 * 1.08, contour)
            assert got is not None
            assert abs(got[0][0] - true[0]) < 0.3, (half_height, true, got)
            assert got[0][1] == guess[1]  # height is left to the guess


def test_refine_iris_rejects_blank():
    gray = np.full((200, 400), 140, np.uint8)
    contour = np.array([[120, 100], [200, 76], [280, 100], [200, 124]], float)
    assert refine_iris(gray, (200, 100), 29.0, contour) is None


def test_optical_axis_and_calibration():
    model = EyeModel(MODEL, K)
    pose = HeadPose(FACING_CAMERA, np.array([0.02, -0.01, 0.6]), "stereo", 1.05)

    def iris_px(name, yaw, pitch):
        E = model.eyeball_center(pose, name)
        p = K @ (E + EYE_RADIUS * (pose.R @ from_head_angles(yaw, pitch)))
        return p[:2] / p[2]

    for yaw, pitch in [(0, 0), (15, 0), (-10, 8), (5, -12)]:
        got = model.raw_angles(pose, "left", iris_px("left", yaw, pitch))
        assert np.allclose(got, (yaw, pitch), atol=0.05), (yaw, pitch, got)

    # A person whose irises read 4 degrees right and 2 down of the truth: one look at the lens removes it.
    def looking_at_lens(name):
        E = model.eyeball_center(pose, name)
        true = np.degrees([np.arctan2(*(pose.R.T @ -E)[[0, 2]]), 0])
        true[1] = np.degrees(np.arcsin((pose.R.T @ -E / np.linalg.norm(E))[1]))
        return iris_px(name, true[0] - 4, true[1] - 2)

    irises = {name: looking_at_lens(name) for name in ("left", "right")}
    model.calibrate([model.calibration_error(pose, irises)])
    gaze = model.gaze(pose, irises)
    to_lens = -gaze.origin / np.linalg.norm(gaze.origin)
    assert np.degrees(np.arccos(np.clip(gaze.direction @ to_lens, -1, 1))) < 0.1


def test_iris_fusion_has_no_jumps_when_refinement_drops_out():
    """The landmark reads 6 deg off the refined iris. Refinement found in only some frames must not make the
    fused yaw jump by those 6 degrees, and a single wild landmark frame is removed by the median."""
    fusion = IrisFusion(median_frames=5)
    rng = np.random.default_rng(0)
    out = []
    for i in range(200):
        true = 10.0
        landmark = (true + 6.0 + rng.normal(0, 0.5), 2.0)
        if i == 120:
            landmark = (true + 40.0, 2.0)  # a misread
        refined = (true + rng.normal(0, 0.3), 2.0) if rng.random() < 0.4 else None
        fusion.update("left", landmark, refined)
        out.append(fusion.filtered()["left"][0])
    out = np.array(out[30:])  # after the correction has settled
    assert np.abs(out - 10.0).max() < 1.5, np.abs(out - 10.0).max()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
