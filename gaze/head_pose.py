"""Head pose from MediaPipe face landmarks, with metric position from OAK-D stereo depth.

Head frame (right-handed, same axes as MediaPipe's canonical face model):
  origin  nose bridge between the eyes (landmark 168)
  +X      toward the person's left ear
  +Y      toward the top of the head
  +Z      out of the face: the direction the head is pointing
Camera frame is OpenCV's: +x image right, +y image down, +z out of the lens. Units are metres.
"""
from dataclasses import dataclass

import cv2
import numpy as np

ORIGIN_ID = 168
# Landmarks on rigid parts of the face: forehead, eye corners, nose, cheekbones. Mouth and jaw move when talking,
# and points on the face outline slide around the silhouette as the head turns, so both are left out.
RIGID_IDS = [
    10, 151, 9, 8, 107, 336, 109, 338, 67, 297, 69, 299, 104, 333, 108, 337,  # forehead
    33, 133, 362, 263, 130, 359, 243, 463,  # eye corners
    168, 6, 197, 195, 5, 4, 1, 2, 98, 327, 48, 278, 64, 294, 102, 331,  # nose
    116, 345, 117, 346, 118, 347, 50, 280, 205, 425, 36, 266,  # cheekbones
]


def load_canonical_face(path):
    """468 vertices of MediaPipe's canonical face model, converted from cm to metres."""
    with open(path) as f:
        verts = [[float(v) for v in line.split()[1:4]] for line in f if line.startswith("v ")]
    return np.array(verts) / 100.0


@dataclass
class HeadPose:
    R: np.ndarray  # head -> camera rotation; its columns are the head X/Y/Z axes in camera coordinates
    position: np.ndarray  # head-frame origin in camera coordinates (m)
    depth_source: str  # "stereo", or "face-size" when depth was missing and PnP assumed an average-sized face
    scale: float = 1.0  # this face's size relative to the canonical model, as measured by stereo depth

    def to_camera(self, head_point):
        """A point given in the canonical model's head frame (m), in camera coordinates for this face."""
        return self.R @ (self.scale * np.asarray(head_point)) + self.position

    @property
    def forward(self):
        return self.R[:, 2]

    @property
    def angles(self):
        """(yaw, pitch, roll) in degrees; all 0 when upright and facing the camera.

        Positive yaw turns toward the person's left, positive pitch looks up, positive roll tilts the head
        toward the left shoulder.
        """
        u = self.R[:, 1]
        roll = np.degrees(np.arctan2(u[0], -u[1]))
        return (*facing_angles(self.R[:, 2]), float(roll))


def facing_angles(direction):
    """(yaw, pitch) in degrees of a camera-frame direction, 0 when pointing straight back at the camera.
    Positive yaw is toward the image right (the person's left), positive pitch is up."""
    f = direction
    return float(np.degrees(np.arctan2(f[0], -f[2]))), float(np.degrees(np.arctan2(-f[1], np.hypot(f[0], f[2]))))


class HeadPoseEstimator:
    def __init__(self, canonical_path, K, dist):
        face = load_canonical_face(canonical_path)
        self.obj = (face - face[ORIGIN_ID])[RIGID_IDS]
        self.K = np.asarray(K, dtype=np.float64)
        self.dist = np.asarray(dist, dtype=np.float64)

    def estimate(self, landmarks_px, depth_mm=None):
        """landmarks_px: (>=468, 2) pixel coordinates from MediaPipe. depth_mm: depth aligned to the same image, or None."""
        img = np.ascontiguousarray(landmarks_px[RIGID_IDS], dtype=np.float64)
        ok, rvec, tvec = cv2.solvePnP(self.obj, img, self.K, self.dist, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            return None
        rvec, tvec = cv2.solvePnPRefineLM(self.obj, img, self.K, self.dist, rvec, tvec)
        R, t = cv2.Rodrigues(rvec)[0], tvec.ravel()
        if t[2] <= 0:
            return None

        # PnP gets the direction to the face right but its distance assumes an average face size.
        # Stereo depth gives the real distance, so slide the origin along the same line of sight.
        # Scaling the model and its distance together leaves the image unchanged, so the same factor also gives
        # this person's face size.
        source, scale = "face-size", 1.0
        if depth_mm is not None:
            z = self._origin_depth(R, img, depth_mm)
            if z is not None and abs(z / t[2] - 1) < 0.4:
                scale = z / t[2]
                t = t * scale
                source = "stereo"
        return HeadPose(R, t, source, scale)

    def _origin_depth(self, R, img, depth_mm):
        h, w = depth_mm.shape
        uv = np.round(img).astype(int)
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        d = np.zeros(len(uv))
        d[inside] = depth_mm[uv[inside, 1], uv[inside, 0]] / 1000.0
        valid = d > 0
        if valid.sum() < 10:
            return None
        # Each landmark's measured depth, minus how far it sits in front of or behind the origin along the
        # camera axis, is one estimate of the origin's depth. The median ignores holes and background pixels.
        offsets = (self.obj @ R.T)[:, 2]
        return float(np.median(d[valid] - offsets[valid]))


class PoseSmoother:
    """Exponential smoothing of a HeadPose: alpha near 1 follows quickly, near 0 is steadier but lags."""

    def __init__(self, alpha_rot=0.5, alpha_pos=0.3):
        self.alpha_rot, self.alpha_pos = alpha_rot, alpha_pos
        self.state = None

    def __call__(self, pose):
        if pose is None or self.state is None:
            self.state = pose
            return pose
        prev, a = self.state, self.alpha_rot
        z = (1 - a) * prev.R[:, 2] + a * pose.R[:, 2]
        y = (1 - a) * prev.R[:, 1] + a * pose.R[:, 1]
        z /= np.linalg.norm(z)
        x = np.cross(y, z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        position = (1 - self.alpha_pos) * prev.position + self.alpha_pos * pose.position
        scale = (1 - self.alpha_pos) * prev.scale + self.alpha_pos * pose.scale
        self.state = HeadPose(np.column_stack([x, y, z]), position, pose.depth_source, scale)
        return self.state


def intersect_plane(origin, direction, point, normal):
    """Where the ray origin + s * direction (s > 0) meets a plane, or None when it points away or runs parallel."""
    denom = float(np.dot(direction, normal))
    if abs(denom) < 1e-6:
        return None
    s = float(np.dot(np.subtract(point, origin), normal)) / denom
    return origin + s * direction if s > 0 else None


def locate_in_depth(depth_mm, box, z_ref, K, tol=0.35, min_fill=0.15, min_valid=0.75):
    """Find a head in the depth image without its face. Looks at the pixels in box (x0, y0, x1, y1, px of the
    image K describes) whose depth is within tol (m) of z_ref, the head's last known depth. A head turned away from
    the camera, which MediaPipe can't see, still shows up here.

    Returns (point, known). point is the middle of those pixels as a camera-frame point (m) when they fill at
    least min_fill of the box. With no head found, known says whether that proves nobody is there: only when at
    least min_valid of the box has depth. Dark hair often gives stereo nothing to match, so a turned head can be a
    patch of holes in front of a measured background, which mustn't read as absence."""
    h, w = depth_mm.shape
    x0, y0 = max(0, int(box[0])), max(0, int(box[1]))
    x1, y1 = min(w, int(np.ceil(box[2]))), min(h, int(np.ceil(box[3])))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None, False
    d = depth_mm[y0:y1, x0:x1].astype(np.float64) / 1000.0
    valid = d > 0
    near = valid & (np.abs(d - z_ref) < tol)
    if near.mean() < min_fill:
        return None, valid.mean() >= min_valid
    vs, us = np.nonzero(near)
    u, v, z = np.median(us) + x0, np.median(vs) + y0, float(np.median(d[near]))
    return np.linalg.solve(np.asarray(K, np.float64), [u, v, 1.0]) * z, True
