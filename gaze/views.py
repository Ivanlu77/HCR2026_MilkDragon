"""Panels for the gaze preview.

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
GAZE = (255, 255, 255)
PANEL_W, PANEL_H = 480, 300
EYES_W, EYES_H = 640, 200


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


def camera_view(bgr, faces, poses, K, dist, mirror, gaze=None):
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
    if gaze is not None:
        px = project([gaze.origin, _ray_end(gaze.origin, gaze.direction, 0.3)])
        cv2.arrowedLine(img, tuple(px[0]), tuple(px[1]), GAZE, 2, cv2.LINE_AA, tipLength=0.12)
        labels.append((px[1], "gaze", GAZE))
    if mirror:
        img = cv2.flip(img, 1)
    for (u, v), name, color in labels:
        _text(img, name, (int(w - 1 - u if mirror else u) + 5, int(v) - 5), color, 0.55)
    return img


def angle_view(fld, target, eye=None, rays=None, trail=(), top=25, s=2.3):
    """What the person sees, as angles from their eyes: across is the horizontal direction (0 = toward the camera,
    the person's left on the left), up and down is the elevation (0 = level). Each table is the patch of directions
    it covers, so a ray inside a patch is a look at that table. Unlike a landing point on a plane, angles stay
    bounded and keep the scale of the noise the same everywhere. eye: field-frame point (m), else the nominal spot.
    rays: {"gaze"/"head": field-frame direction}; trail: recent rays used to decide."""
    w, h = PANEL_W, PANEL_H
    img = np.full((h, w, 3), BG, np.uint8)
    eye = np.array([*fld.person_pos, fld.eye_height]) if eye is None else np.asarray(eye, float)
    to_cam = fld.camera_pos[:2] - eye[:2]
    ref = np.arctan2(to_cam[1], to_cam[0])

    def angles(v):
        """Field-frame directions (n, 3) -> (yaw from the camera, positive = person's left; elevation), deg."""
        v = np.atleast_2d(v)
        yaw = (np.degrees(np.arctan2(v[:, 1], v[:, 0]) - ref) + 180) % 360 - 180
        return np.c_[yaw, np.degrees(np.arctan2(v[:, 2], np.hypot(v[:, 0], v[:, 1])))]

    def to_px(a):
        return np.c_[w / 2 - a[:, 0] * s, 10 + (top - a[:, 1]) * s]

    for deg in range(-90, 91, 30):
        x = int(w / 2 - deg * s)
        cv2.line(img, (x, 0), (x, h), GRID, 1)
        _text(img, f"{deg:+d}" if deg else "0", (x + 3, h - 6))
    for deg in range(0, -91, -30):
        y = int(10 + (top - deg) * s)
        cv2.line(img, (0, y), (w, y), GRID if deg else (90, 90, 90), 1)
        _text(img, f"{deg}", (3, y - 3))
    _text(img, "<- person's left", (8, 22))
    _text(img, "right ->", (w - 64, 22))

    current = target.get("table") if target else None
    for box in (*fld.tables, fld.robot):
        hull = cv2.convexHull(to_px(angles(box.samples - eye)).astype(np.float32)).astype(np.int32)
        if box is fld.robot:
            cv2.polylines(img, [hull], True, (160, 160, 160), 1, cv2.LINE_AA)
            label_color = MUTED
        else:
            color = TABLE_ACTIVE if box.id == current else TABLE_COLOR
            cv2.fillPoly(img, [hull], tuple(c // 3 for c in color))
            cv2.polylines(img, [hull], True, color, 2 if box.id == current else 1, cv2.LINE_AA)
            label_color = (230, 230, 230) if box.id == current else MUTED
        c = hull.reshape(-1, 2).mean(0)
        _text(img, box.id, (int(c[0]) - 4 * len(box.id), int(c[1]) + 4), label_color)
    cam = to_px(angles(fld.camera_pos - eye))[0]
    cv2.rectangle(img, (int(cam[0]) - 6, int(cam[1]) - 4), (int(cam[0]) + 6, int(cam[1]) + 4), (220, 220, 220), 1)

    if len(trail) > 1:
        pts = np.array([_clip(p, w, h)[0] for p in to_px(angles(np.array(trail)))], np.int32)
        cv2.polylines(img, [pts], False, (140, 140, 140), 1, cv2.LINE_AA)
    rays = rays or {}
    used = target.get("source") if target else None
    if "head" in rays:
        pt, _ = _clip(to_px(angles(rays["head"]))[0], w, h)
        cv2.circle(img, pt, 10, FACE_COLORS[0], 3 if used == "head" else 1, cv2.LINE_AA)
    if "gaze" in rays:
        pt, outside = _clip(to_px(angles(rays["gaze"]))[0], w, h)
        cv2.circle(img, pt, 6, GAZE, -1 if used == "gaze" and not outside else 1, cv2.LINE_AA)
    return img


def top_view(poses, K, image_width, mirror, gaze=None, max_depth=2.0):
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
    if gaze is not None:
        _ray(img, to_px, gaze.origin, gaze.direction, GAZE)
    return img


def _ray(img, to_px, o, f, color):
    """Top-view arrow up to the camera plane, or 1 m when it points away from it."""
    length = 1.0 if f[2] >= 0 else min(o[2] / -f[2], 3.0)
    end = o + f * length
    cv2.arrowedLine(img, to_px(o[0], o[2]), to_px(end[0], end[2]), color, 2, cv2.LINE_AA, tipLength=0.04)


def eyes_view(gray, overlay, mirror):
    """The full-resolution eye crop: eye outline, MediaPipe's iris guess (yellow), the fitted iris (green) and
    where the eyeball centre projects (red)."""
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    s = max(1, int(round(w / 640)))  # line width that stays visible after the panel is scaled down
    labels = []
    for name, o in overlay.items():
        cv2.polylines(img, [np.round(o["contour"]).astype(np.int32)], True, (110, 110, 110), s, cv2.LINE_AA)
        gx, gy = np.round(o["guess"]).astype(int)
        cv2.drawMarker(img, (gx, gy), (0, 220, 255), cv2.MARKER_CROSS, 12 * s, s, cv2.LINE_AA)
        ex, ey = np.round(o["eyeball"]).astype(int)
        cv2.circle(img, (ex, ey), 3 * s, (60, 60, 255), -1, cv2.LINE_AA)
        if o["found"] is not None:
            (cx, cy), r = o["found"][0], o["found"][1]
            # Drawn at 1/16 px precision so subpixel motion stays visible.
            c16 = (int(round(cx * 16)), int(round(cy * 16)))
            cv2.circle(img, c16, int(round(r * 16)), (60, 220, 60), s, cv2.LINE_AA, 4)
            cv2.circle(img, c16, 2 * s * 16, (60, 220, 60), -1, cv2.LINE_AA, 4)
        labels.append((o["contour"][:, 0].mean(), o["contour"][:, 1].min(), "R" if name == "right" else "L"))
    if mirror:
        img = cv2.flip(img, 1)

    scale = min(EYES_W / w, EYES_H / h)
    small = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    panel = np.full((EYES_H, EYES_W, 3), BG, np.uint8)
    oy, ox = (EYES_H - small.shape[0]) // 2, (EYES_W - small.shape[1]) // 2
    panel[oy:oy + small.shape[0], ox:ox + small.shape[1]] = small
    for x, y, text in labels:
        x = w - 1 - x if mirror else x
        _text(panel, text, (int(ox + x * scale) - 4, max(12, int(oy + y * scale) - 8)), (220, 220, 220), 0.5)
    _text(panel, f"full-res crop {w}x{h}", (8, EYES_H - 8))
    return panel


FIELD_H = 380
TABLE_COLOR, TABLE_ACTIVE = (90, 90, 90), (60, 200, 255)


def field_view(fld, target, person=None, ray=None):
    """The test field from above, 12 o'clock at the top: tables (the one being looked at highlighted), the robot
    and its camera, the person and the ray used to decide. person/ray are field-frame (m)."""
    w, h = PANEL_W, FIELD_H
    img = np.full((h, w, 3), BG, np.uint8)
    (rx0, rx1), (ry0, ry1) = fld.region
    pts = np.array([p for t in fld.tables for p in (t.lo[:2], t.hi[:2])] + [-fld.area / 2, fld.area / 2, (rx0, ry0), (rx1, ry1)])
    lo, hi = pts.min(0) - 0.08, pts.max(0) + 0.08
    s = min((w - 10) / (hi[0] - lo[0]), (h - 10) / (hi[1] - lo[1]))
    ox, oy = (w - s * (hi[0] - lo[0])) / 2, (h - s * (hi[1] - lo[1])) / 2

    def px(p):
        return int(round(ox + (p[0] - lo[0]) * s)), int(round(oy + (hi[1] - p[1]) * s))

    a = fld.area / 2
    cv2.rectangle(img, px((-a[0], a[1])), px((a[0], -a[1])), GRID, 1)
    current = target.get("table") if target else None
    for t in fld.tables:
        active = t.id == current
        color = TABLE_ACTIVE if active else TABLE_COLOR
        p0, p1 = px((t.lo[0], t.hi[1])), px((t.hi[0], t.lo[1]))
        cv2.rectangle(img, p0, p1, tuple(c // 3 for c in color), -1)
        cv2.rectangle(img, p0, p1, color, 2 if active else 1)
        c = px(t.center)
        _text(img, t.id, (c[0] - 4 * len(t.id), c[1] + 4), (230, 230, 230) if active else MUTED, 0.45)
    cv2.polylines(img, [np.array([px(c) for c in fld.robot_corners], np.int32)], True, (160, 160, 160), 1, cv2.LINE_AA)
    _text(img, "robot", (px(fld.robot_center)[0] - 18, px(fld.robot_center)[1] + 4))
    cam = px(fld.camera_pos)
    look = fld.R[:, 2][:2]
    if np.linalg.norm(look) > 1e-6:
        look = look / np.linalg.norm(look)
        cv2.arrowedLine(img, cam, px(fld.camera_pos[:2] + 0.15 * look), (220, 220, 220), 1, cv2.LINE_AA, tipLength=0.3)
    cv2.circle(img, cam, 4, (220, 220, 220), -1, cv2.LINE_AA)

    (x0, x1), (y0, y1) = fld.region
    for a, b in (((x0, y0), (x1, y0)), ((x0, y0), (x0, y1)), ((x1, y0), (x1, y1))):  # where a person can stand
        cv2.line(img, px(a), px(b), (70, 70, 70), 1, cv2.LINE_AA)
    if person is not None:
        p = px(person)
        cv2.circle(img, p, int(0.09 * s), FACE_COLORS[0], 2, cv2.LINE_AA)
        if ray is not None and np.linalg.norm(ray[:2]) > 1e-6:
            d = ray[:2] / np.linalg.norm(ray[:2])
            cv2.arrowedLine(img, p, px(person[:2] + 1.6 * d), GAZE, 2, cv2.LINE_AA, tipLength=0.04)
    status = "looking at: " + (current or ("robot" if target and target.get("robot") else "-"))
    if target and target.get("via_robot"):
        status += " (past the robot)"
    if target and target.get("source") == "lost":
        status += f"  (face lost {target.get('lost_s', 0)} s)"
    elif target and target.get("source"):
        status += f"  ({target['source']})"
    _text(img, status, (8, 16), (230, 230, 230), 0.5)
    _text(img, "12 o'clock up", (8, h - 8))
    return img
