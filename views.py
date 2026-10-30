"""Panels for the head pose preview.

With mirror=True every panel is flipped left-right like a selfie, so turning your head to your left moves things
to the left on screen. The numbers served at /pose always stay in the unmirrored camera frame.
"""
import cv2
import numpy as np

from head_pose import RIGID_IDS

FONT = cv2.FONT_HERSHEY_SIMPLEX
AXIS_COLORS = [(60, 60, 255), (60, 200, 60), (255, 150, 40)]  # BGR: X red, Y green, Z blue
FACE_COLORS = [(0, 220, 255), (255, 100, 255), (120, 255, 120)]
BG, GRID, MUTED = (24, 24, 24), (58, 58, 58), (150, 150, 150)
PANEL_W, PANEL_H = 480, 300


def _text(img, text, org, color=MUTED, scale=0.42):
    cv2.putText(img, text, org, FONT, scale, color, 1, cv2.LINE_AA)


def _clip(pt, w, h, margin=8):
    """Clamp a pixel to the panel; the flag says whether it was outside."""
    x, y = pt
    cx, cy = min(max(x, margin), w - margin), min(max(y, margin), h - margin)
    return (int(cx), int(cy)), (cx, cy) != (x, y)


def _ray_end(origin, direction, length):
    """origin + direction * length, shortened so the tip stays in front of the lens."""
    if direction[2] < 0:
        length = min(length, 0.7 * origin[2] / -direction[2])
    return origin + direction * length


def camera_view(bgr, faces, poses, K, dist, mirror):
    img = bgr.copy()
    h, w = img.shape[:2]
    labels = []

    def project(points):
        px = cv2.projectPoints(np.array(points), np.zeros(3), np.zeros(3), K, dist)[0].reshape(-1, 2)
        return np.clip(px, -10 * w, 10 * w).astype(int)

    for i, (pts, pose) in enumerate(zip(faces, poses)):
        for u, v in pts[RIGID_IDS]:
            cv2.circle(img, (int(u), int(v)), 1, FACE_COLORS[i % 3], -1, cv2.LINE_AA)
        if pose is None:
            continue
        o = pose.position
        px = project([o, *(_ray_end(o, pose.R[:, k], length) for k, length in enumerate([0.08, 0.08, 0.3]))])
        for k in range(3):
            cv2.arrowedLine(img, tuple(px[0]), tuple(px[k + 1]), AXIS_COLORS[k], 2, cv2.LINE_AA, tipLength=0.12)
            labels.append((px[k + 1], "XYZ"[k], AXIS_COLORS[k]))
    if mirror:
        img = cv2.flip(img, 1)
    for (u, v), name, color in labels:
        _text(img, name, (int(w - 1 - u if mirror else u) + 5, int(v) - 5), color, 0.55)
    return img


def wall_view(poses, hits, trails, mirror, half_width=1.0):
    """The vertical plane through the camera, seen by the person facing it; a dot marks where each head points."""
    w, h = PANEL_W, PANEL_H
    img = np.full((h, w, 3), BG, np.uint8)
    s, cx, cy = w / (2 * half_width), w // 2, h // 2

    def to_px(p):
        x = -p[0] if mirror else p[0]
        return cx + x * s, cy + p[1] * s

    for cm in range(-100, 101, 20):
        x = int(cx + cm / 100 * s)
        cv2.line(img, (x, 0), (x, h), GRID, 1)
        if cm and cm % 40 == 0:
            _text(img, f"{cm}", (x + 3, h - 6))
    for cm in range(-60, 61, 20):
        y = int(cy + cm / 100 * s)
        cv2.line(img, (0, y), (w, y), GRID, 1)
    cv2.rectangle(img, (cx - 9, cy - 5), (cx + 9, cy + 5), (220, 220, 220), 1)
    _text(img, "camera", (cx + 12, cy + 4))
    _text(img, "cm", (w - 24, h - 6))

    for i, (pose, hit, trail) in enumerate(zip(poses, hits, trails)):
        color = FACE_COLORS[i % 3]
        if len(trail) > 1:
            pts = np.array([_clip(to_px(p), w, h)[0] for p in trail], np.int32)
            cv2.polylines(img, [pts], False, tuple(c // 2 for c in color), 1, cv2.LINE_AA)
        if hit is not None:
            pt, outside = _clip(to_px(hit), w, h)
            cv2.circle(img, pt, 8, color, 2 if outside else -1, cv2.LINE_AA)
        elif pose is not None:
            _text(img, "not facing this plane", (10, 20 + 18 * i), color)
    return img


def top_view(poses, K, image_width, mirror, max_depth=2.0):
    """Looking down from above: camera at the top, each head as a circle with its pointing direction."""
    w, h = PANEL_W, PANEL_H
    img = np.full((h, w, 3), BG, np.uint8)
    top = 22
    s, cx = (h - top - 10) / max_depth, w // 2

    def to_px(x, z):
        return int(cx + (-x if mirror else x) * s), int(top + z * s)

    for m in np.arange(0.5, max_depth + 0.01, 0.5):
        y = to_px(0, m)[1]
        cv2.line(img, (0, y), (w, y), GRID, 1)
        _text(img, f"{m:.1f} m", (6, y - 4))
    half_fov = np.arctan(image_width / 2 / K[0, 0])
    for side in (-1, 1):
        cv2.line(img, to_px(0, 0), to_px(side * np.tan(half_fov) * max_depth, max_depth), (90, 90, 90), 1, cv2.LINE_AA)
    cv2.rectangle(img, (cx - 12, top - 8), (cx + 12, top), (220, 220, 220), -1)
    _text(img, "camera", (cx + 16, top - 1))

    for i, pose in enumerate(poses):
        if pose is None:
            continue
        color = FACE_COLORS[i % 3]
        o, f = pose.position, pose.forward
        center = o - f * 0.09  # the origin is on the nose bridge; the middle of the head is ~9 cm behind it
        cv2.circle(img, to_px(center[0], center[2]), max(int(0.09 * s), 4), color, 1, cv2.LINE_AA)
        _ray(img, to_px, o, f, color)
    return img


def _ray(img, to_px, o, f, color):
    """Top-view arrow up to the camera plane, or 1 m when it points away from it."""
    length = 1.0 if f[2] >= 0 else min(o[2] / -f[2], 3.0)
    end = o + f * length
    cv2.arrowedLine(img, to_px(o[0], o[2]), to_px(end[0], end[2]), color, 2, cv2.LINE_AA, tipLength=0.04)
