"""Eye-in-head gaze from full-resolution eye crops.

Each eye is a sphere whose centre is fixed in the head frame. The iris centre seen in the image, back-projected
onto that sphere, gives the eye's optical axis. Subpixel iris centres come from the full-resolution crop, starting
from MediaPipe's own iris landmark. The optical axis sits ~5 degrees off the line of sight and the eyeball centre
varies between people, so absolute accuracy needs the one-point calibration (look at the lens).
"""
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from head_pose import ORIGIN_ID, load_canonical_face

EYE_RADIUS = 0.0105  # m, eyeball rotation centre to iris centre
IRIS_RADIUS = 0.00585  # m, the iris is ~11.7 mm across with little variation between adults
EYEBALL_DEPTH = 0.012  # m, eyeball centre behind the middle of the eye opening

# "right" and "left" are the person's own eyes. Contours go once around the eye opening; iris is the centre landmark.
EYES = {
    "right": dict(contour=[33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246], iris=468),
    "left": dict(contour=[263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466], iris=473),
}


def head_angles(v):
    """(yaw, pitch) in degrees of a head-frame direction: positive toward the person's left and up."""
    return np.degrees([np.arctan2(v[0], v[2]), np.arctan2(v[1], np.hypot(v[0], v[2]))])


def from_head_angles(yaw, pitch):
    y, p = np.radians(yaw), np.radians(pitch)
    return np.array([np.cos(p) * np.sin(y), np.sin(p), np.cos(p) * np.cos(y)])


@dataclass
class Gaze:
    origin: np.ndarray  # midpoint of the eyeball centres, camera frame (m)
    direction: np.ndarray  # unit line of sight, camera frame
    eyes: dict = field(default_factory=dict)  # name -> (yaw, pitch) of that eye relative to the head, degrees


class EyeModel:
    def __init__(self, canonical_path, K):
        face = load_canonical_face(canonical_path)
        self.centers = {
            name: face[eye["contour"]].mean(0) - face[ORIGIN_ID] - [0, 0, EYEBALL_DEPTH] for name, eye in EYES.items()
        }
        self.Kinv = np.linalg.inv(K)
        self.offsets = {name: np.zeros(2) for name in EYES}  # (yaw, pitch) bias per eye from calibration

    def eyeball_center(self, pose, name):
        return pose.to_camera(self.centers[name])

    def optical_axis(self, pose, name, iris_px):
        """Unit optical axis in the camera frame. iris_px: iris centre in the image that K describes."""
        E = self.eyeball_center(pose, name)
        d = self.Kinv @ [iris_px[0], iris_px[1], 1.0]
        d /= np.linalg.norm(d)
        # Nearer intersection of the camera ray with the eye sphere; a ray that just misses (noise near the
        # silhouette) is taken at its closest approach.
        b = d @ E
        s = b - np.sqrt(max(b * b - E @ E + EYE_RADIUS**2, 0.0))
        axis = s * d - E
        return axis / np.linalg.norm(axis)

    def raw_angles(self, pose, name, iris_px):
        return head_angles(pose.R.T @ self.optical_axis(pose, name, iris_px))

    def gaze(self, pose, irises, eye_pitch=None):
        """irises: {eye name: iris centre px}. Both eyes' calibrated directions are averaged."""
        return self.gaze_from_angles(pose, {name: self.raw_angles(pose, name, px) for name, px in irises.items()}, eye_pitch)

    def gaze_from_angles(self, pose, raw, eye_pitch=None):
        """raw: {eye name: uncalibrated (yaw, pitch) relative to the head}. eye_pitch, when given, replaces every
        eye's vertical angle: seen from below, the iris's height between the lids says little about where the eye
        points (it reads about the same for every target), so the head's pitch is the better guess."""
        dirs, origins, eyes = [], [], {}
        for name, angles in raw.items():
            yaw, pitch = np.asarray(angles, float) - self.offsets[name]
            if eye_pitch is not None:
                pitch = eye_pitch
            eyes[name] = (float(yaw), float(pitch))
            dirs.append(pose.R @ from_head_angles(yaw, pitch))
            origins.append(self.eyeball_center(pose, name))
        if not dirs:
            return None
        d = np.mean(dirs, axis=0)
        return Gaze(np.mean(origins, axis=0), d / np.linalg.norm(d), eyes)

    def lens_angles(self, pose, name):
        """True (yaw, pitch) relative to the head of an eye looking straight into the lens."""
        E = self.eyeball_center(pose, name)
        return head_angles(pose.R.T @ (-E / np.linalg.norm(E)))

    def calibration_error(self, pose, irises):
        """Per eye, measured minus true (yaw, pitch) while the person looks straight into the lens."""
        return {name: self.raw_angles(pose, name, px) - self.lens_angles(pose, name) for name, px in irises.items()}

    def calibrate(self, samples):
        """samples: list of calibration_error() results; the median per eye becomes that eye's offset."""
        for name in EYES:
            got = [s[name] for s in samples if name in s]
            if got:
                self.offsets[name] = np.median(got, axis=0)


class IrisFusion:
    """Per eye, one steady angle stream from two readings of the iris: the full-resolution refinement (precise, but
    found in only some frames) and MediaPipe's landmark (every frame, but read several degrees off from it).
    Switching between them frame by frame made the gaze jump, so the difference is tracked while both are there and
    a frame without a refined iris uses the landmark corrected by it. A median over the last few frames then drops
    single-frame misreads."""

    def __init__(self, median_frames=5, bias_alpha=0.1):
        self.alpha = bias_alpha
        self.bias = {name: None for name in EYES}  # refined minus landmark raw angles
        self.recent = {name: deque(maxlen=median_frames) for name in EYES}

    def update(self, name, landmark, refined=None):
        """Raw (yaw, pitch) from the landmark and, when found, from the refined iris. Returns this frame's fused
        reading (before the median)."""
        landmark = np.asarray(landmark, float)
        if refined is not None:
            fused = np.asarray(refined, float)
            diff = fused - landmark
            self.bias[name] = diff if self.bias[name] is None else (1 - self.alpha) * self.bias[name] + self.alpha * diff
        else:
            fused = landmark if self.bias[name] is None else landmark + self.bias[name]
        self.recent[name].append(fused)
        return fused

    def filtered(self):
        return {name: np.median(r, axis=0) for name, r in self.recent.items() if r}

    def reset(self):
        """Face lost: the next frames may be someone else, so start the median afresh (the bias is kept)."""
        for r in self.recent.values():
            r.clear()


class GazeSmoother:
    """Exponential smoothing of a Gaze ray: alpha near 1 follows quickly, near 0 is steadier but lags."""

    def __init__(self, alpha=0.35):
        self.alpha, self.state = alpha, None

    def __call__(self, gaze):
        if gaze is None or self.state is None:
            self.state = gaze
            return gaze
        a = self.alpha
        d = (1 - a) * self.state.direction + a * gaze.direction
        gaze.origin = (1 - a) * self.state.origin + a * gaze.origin
        gaze.direction = d / np.linalg.norm(d)
        self.state = gaze
        return gaze


def refine_iris(gray, guess, radius, contour, search=0.5, min_contrast=4.0):
    """Iris centre in a full-resolution eye crop with x refined to subpixel precision: (centre, radius, contrast),
    or None when no clear iris edge is found.

    Usually only a band through the middle of the iris shows between the eyelids. Its left and right edges, where
    the iris meets the white of the eye, pin down where the iris is from side to side, but the band looks almost
    the same wherever the centre sits vertically. So x is measured here and y is kept from the guess
    (MediaPipe's iris landmark, which reads the eyelid shape). guess and radius are the starting centre and expected
    iris radius in px; contour is the eye opening, used to ignore edges on the eyelids and skin.
    """
    h, w = gray.shape
    img = cv2.GaussianBlur(gray, (0, 0), max(0.8, 0.04 * radius)).astype(np.float32)
    opening = np.zeros((h, w), np.float32)
    cv2.fillPoly(opening, [np.round(contour).astype(np.int32)], 1.0)
    mask = cv2.dilate(opening, np.ones((3, 3), np.uint8), iterations=2)

    # Coarse: slide a circle sideways and score the dark-inside, bright-outside step on its near-horizontal arcs.
    reach = max(3, int(round(search * radius)))
    xs = guess[0] + np.arange(-reach, reach + 1, dtype=np.float32)
    radii = (radius * np.linspace(0.8, 1.25, 10)).astype(np.float32)
    theta = np.radians(np.r_[np.linspace(-30, 30, 7), np.linspace(150, 210, 7)]).astype(np.float32)
    step = max(1.5, 0.12 * radius)
    shape = (len(xs), len(radii), len(theta))

    def sample(src, r):
        mx = np.broadcast_to(xs[:, None, None] + r[None, :, None] * np.cos(theta), shape)
        my = np.broadcast_to(guess[1] + r[None, :, None] * np.sin(theta), shape)
        out = cv2.remap(src, mx.reshape(len(xs), -1).astype(np.float32), my.reshape(len(xs), -1).astype(np.float32),
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return out.reshape(shape)

    weight = sample(mask, radii + step) * sample(mask, radii - step)
    edge = sample(img, radii + step) - sample(img, radii - step)
    # Score each side separately and keep the weaker: a circle must find iris edges on both its left and right,
    # not just one strong edge with the other side off in the eye corner.
    half = len(theta) // 2
    sides = []
    for sl in (slice(0, half), slice(half, None)):
        wsum = weight[..., sl].sum(-1)
        s = (weight[..., sl] * edge[..., sl]).sum(-1) / np.maximum(wsum, 1e-6)
        s[wsum < 0.4 * half] = -np.inf
        sides.append(s)
    score = np.minimum(*sides)
    ix, ir = np.unravel_index(np.argmax(score), score.shape)
    best = score[ix, ir]
    # A peak on the edge of the search window means the guess was too far off to trust the result.
    if not np.isfinite(best) or best < min_contrast or ix in (0, len(xs) - 1):
        return None

    # Fine: subpixel limbus edges on mirrored pairs of rays. Each pair sits at the same height, so the midpoint of
    # its two edges is the centre's x whatever the true radius or height.
    r = float(radii[ir])
    x = _paired_edge_center(img, mask, (float(xs[ix]), guess[1]), r)
    if x is None:
        return None
    return np.array([x, guess[1]]), r, float(best)


def _paired_edge_center(img, mask, center, r, min_pairs=3):
    angles = np.radians(np.linspace(-25, 25, 11))
    radial = r * np.linspace(0.6, 1.4, 65)
    dr = radial[1] - radial[0]
    mids = []
    edges = {}
    for side in (1, -1):  # right rays at angle a, left rays at 180 - a
        dirs = np.c_[side * np.cos(angles), np.sin(angles)]
        mx = (center[0] + radial[None, :] * dirs[:, :1]).astype(np.float32)
        my = (center[1] + radial[None, :] * dirs[:, 1:]).astype(np.float32)
        grad = np.gradient(cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), axis=1)
        k = np.clip(np.argmax(grad[:, 1:-1], axis=1) + 1, 1, len(radial) - 2)
        rows = np.arange(len(angles))
        a, b, c = grad[rows, k - 1], grad[rows, k], grad[rows, k + 1]
        denom = a - 2 * b + c
        sub = np.where(denom < 0, np.clip(0.5 * (a - c) / np.where(denom < 0, denom, -1), -0.5, 0.5), 0)
        r_edge = radial[k] + sub * dr
        pts = np.array(center) + r_edge[:, None] * dirs
        # Both sides of the edge must lie inside the eye opening, or it is an eyelid or the skin.
        off = max(2.0, 0.08 * r)
        inside = lambda p: cv2.remap(mask, p[:, :1].astype(np.float32), p[:, 1:].astype(np.float32), cv2.INTER_NEAREST).ravel() > 0.5
        ok = (b > 0.25 * max(b.max(), 1e-6)) & inside(pts + off * dirs) & inside(pts - off * dirs)
        edges[side] = (pts[:, 0], ok)
    (xr, okr), (xl, okl) = edges[1], edges[-1]
    both = okr & okl
    if both.sum() < min_pairs:
        return None
    mids = (xr[both] + xl[both]) / 2
    # Drop pairs far from the rest (a glint or the glasses frame caught on one side).
    good = np.abs(mids - np.median(mids)) < max(0.5, 2.5 * np.median(np.abs(mids - np.median(mids))))
    return float(np.mean(mids[good]))


def eye_crop_rect(points, iris_radius, frame_size, max_size=(1600, 640)):
    """Axis-aligned crop (x, y, w, h) around both eyes in full-resolution pixels, with room for head motion."""
    x0, y0 = points.min(0)
    x1, y1 = points.max(0)
    pad_x = 0.3 * (x1 - x0) + 2 * iris_radius
    pad_y = 3 * iris_radius
    w = int(min(max_size[0], x1 - x0 + 2 * pad_x)) // 16 * 16
    h = int(min(max_size[1], y1 - y0 + 2 * pad_y)) // 8 * 8
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    x = int(np.clip(cx - w / 2, 0, frame_size[0] - w))
    y = int(np.clip(cy - h / 2, 0, frame_size[1] - h))
    return x, y, max(w, 64), max(h, 32)
