"""Model of the test field (tables, robot, camera) and which gaze region a person is looking at.

    python field.py [field.json]     # where each table lies as seen from the person, and warnings about the layout

Field frame (metres internally, cm in field.json): origin at the centre of the free floor area, +x toward 3 o'clock,
+y toward 12 o'clock, +z up from the floor. The robot sits in the middle with the camera facing the person at
6 o'clock; tables stand at 9, 12 and 3 o'clock. The gaze regions ("tables" in field.json) are left (9 o'clock),
right (3 o'clock), and table and box: the left and right halves of the 12 o'clock table.

A ray (calibrated eye gaze, or the head's direction) is moved from the camera frame into the field frame. The
regions lie in different directions around the person, so the answer is decided by the ray's
horizontal direction alone: the table whose horizontal span, seen from where the person stands, contains it, or
the nearest one within max_angle_deg. Up and down only rule out looking at the floor right in front or above the
tables. That keeps the answer steady even though the eyes' vertical angle is poor: seen from a camera below the
face it barely changes between targets. To change its answer the ray has to move hysteresis_deg past the edge of
the current table. The robot stands between the person and the 12 o'clock table, so a ray toward it still reports
table or box, flagged via_robot: the eyes alone can't tell "looking at the robot" from "looking past it".

Angles "from the camera" follow the rest of the project: 0 is facing the camera, positive is the person's left
(toward 9 o'clock), negative their right (toward 3 o'clock).

A face turned more than ~60 degrees from the camera is not detected, and looking at a side table often takes that
much. When the face is lost while turned toward a side, that side's region (one marked "side" in field.json) is
kept until the face comes back.
"""
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
DEFAULT_PATH = HERE / "field.json"
FACE_DETECT_LIMIT_DEG = 60  # MediaPipe stops finding faces turned further than about this from the camera
ROBOT = "robot"


@dataclass
class Box:
    id: str
    name: str
    lo: np.ndarray  # corner (x, y, 0), m
    hi: np.ndarray  # corner (x, y, height), m
    samples: np.ndarray = field(repr=False, default=None)  # points on the top and sides: what a person looks at
    side: bool = False  # a 9 or 3 o'clock region, held when the face is lost turned that way

    @property
    def center(self):
        return (self.lo + self.hi) / 2

    @property
    def top_center(self):
        c = self.center
        return np.array([c[0], c[1], self.hi[2]])


def _box_samples(lo, hi, n=9):
    xs, ys, zs = (np.linspace(lo[k], hi[k], n) for k in range(3))
    pts = [[x, y, hi[2]] for x in xs for y in ys]
    for z in zs:
        pts += [[x, y, z] for x in xs for y in (lo[1], hi[1])]
        pts += [[x, y, z] for y in ys for x in (lo[0], hi[0])]
    return np.array(pts)


def _forward(facing_deg):
    a = np.radians(facing_deg)
    return np.array([np.sin(a), np.cos(a)])


def _right(facing_deg):
    a = np.radians(facing_deg)
    return np.array([np.cos(a), -np.sin(a)])


def _footprint_samples(corners, height, n=9):
    """Points on the top and sides of an upright box with any footprint (4 corners in order)."""
    pts = []
    for z in np.linspace(0, height, n):
        for a, b in zip(corners, np.roll(corners, -1, 0)):
            pts += [[*(a + (b - a) * t), z] for t in np.linspace(0, 1, n)]
    u, v = corners[1] - corners[0], corners[3] - corners[0]
    pts += [[*(corners[0] + u * i + v * j), height] for i in np.linspace(0, 1, n) for j in np.linspace(0, 1, n)]
    return np.array(pts)


def camera_to_field_rotation(facing_deg, pitch_deg):
    """Rotation taking camera-frame directions (OpenCV: +x image right, +y down, +z out of the lens) to the field."""
    a, p = np.radians(facing_deg), np.radians(pitch_deg)
    forward = np.array([np.sin(a) * np.cos(p), np.cos(a) * np.cos(p), np.sin(p)])
    right = np.array([np.cos(a), -np.sin(a), 0.0])
    down = np.cross(forward, right)
    return np.column_stack([right, down, forward])


class Field:
    def __init__(self, cfg):
        cm = lambda v: np.asarray(v, dtype=float) / 100.0
        self.cfg = cfg
        self.area = cm([cfg["area"]["width"], cfg["area"]["depth"]])
        self.tables = []
        for t in cfg["tables"]:
            (x0, x1), (y0, y1) = sorted(t["x"]), sorted(t["y"])
            lo, hi = cm([x0, y0, 0]), cm([x1, y1, t["height"]])
            self.tables.append(Box(t["id"], t.get("name", t["id"]), lo, hi, _box_samples(lo, hi), bool(t.get("side"))))
        r = cfg["robot"]
        self.robot_center, self.robot_size, self.robot_height = cm(r["center"]), cm(r["size"]), cm(r.get("height", 0))
        c = cfg["camera"]
        self.camera_pos = cm(c["position"])
        # field.json describes the robot facing home_facing (facing_deg there). It turns in place about its centre,
        # carrying the camera: where the camera sits on it is kept as (forward, right) of the centre.
        self.home_facing = self.facing_deg = float(c.get("facing_deg", 180)) % 360
        off = self.camera_pos[:2] - self.robot_center
        self.camera_mount = np.array([off @ _forward(self.home_facing), off @ _right(self.home_facing)])
        self.facing_source = "field.json"
        self.R = camera_to_field_rotation(self.facing_deg, c.get("pitch_deg", 0))
        self.imu_to_camera = np.array(c.get("imu_to_camera", [[-1, 0, 0], [0, -1, 0], [0, 0, 1]]), float)
        self.rotation_vector_to_camera = np.array(c.get("rotation_vector_to_camera", np.eye(3)), float)
        self.turn_sign = float(c.get("turn_sign", 1))
        self.tilt_source = "field.json"
        self.pitch_deg, self.roll_deg = float(c.get("pitch_deg", 0)), 0.0
        self._up = None
        self._place_robot()
        p = cfg["person"]
        self.person_pos = cm(p["position"])
        self.eye_height = cm(p.get("eye_height", 120))
        # Where a person can be: faces outside this region (the operator off to the side) are ignored. Default:
        # between the side tables, from the 12 o'clock table back to 1.5 m past the open 6 o'clock edge.
        reg = p.get("region_cm", {"x": [-cfg["area"]["width"] / 2, cfg["area"]["width"] / 2],
                                   "y": [-cfg["area"]["depth"] / 2 - 150, cfg["area"]["depth"] / 2]})
        self.region = (cm(sorted(reg["x"])), cm(sorted(reg["y"])))
        self.classifier = cfg.get("classifier", {})

    @classmethod
    def load(cls, path=DEFAULT_PATH):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    def table(self, table_id):
        return next((t for t in self.tables if t.id == table_id), None)

    def _place_robot(self):
        """Robot footprint and camera position for the current facing."""
        d = np.radians(self.facing_deg - self.home_facing)
        rot = np.array([[np.cos(d), np.sin(d)], [-np.sin(d), np.cos(d)]])  # clockwise seen from above
        half = self.robot_size / 2
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half
        self.robot_corners = self.robot_center + corners @ rot.T
        lo2, hi2 = self.robot_corners.min(0), self.robot_corners.max(0)
        self.robot = Box(ROBOT, "Robot", np.array([*lo2, 0.0]), np.array([*hi2, self.robot_height]),
                         _footprint_samples(self.robot_corners, self.robot_height))
        f, r = _forward(self.facing_deg), _right(self.facing_deg)
        self.camera_pos = np.array([*(self.robot_center + self.camera_mount[0] * f + self.camera_mount[1] * r),
                                    self.camera_pos[2]])

    def set_facing(self, facing_deg, source="imu"):
        """The robot has turned: it now faces facing_deg (clockwise from 12 o'clock; 180 = toward 6 o'clock)."""
        self.facing_deg, self.facing_source = float(facing_deg) % 360, source
        self._place_robot()
        if self._up is not None:
            self.set_up(self._up)
        else:
            self.R = camera_to_field_rotation(self.facing_deg, self.pitch_deg)

    def robot_distance(self, p):
        """Horizontal distance (m) from field point p to the robot's actual (turned) footprint, 0 inside it."""
        q = np.asarray(p, float)[:2]
        c = self.robot_corners
        # 2-D cross product by hand: numpy 2 refuses np.cross on 2-vectors.
        sides = [(b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0])
                 for a, b in zip(c, np.roll(c, -1, 0))]
        inside = all(s <= 0 for s in sides) or all(s >= 0 for s in sides)
        if inside:
            return 0.0
        d = np.inf
        for a, b in zip(c, np.roll(c, -1, 0)):
            t = np.clip((q - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
            d = min(d, float(np.linalg.norm(q - (a + t * (b - a)))))
        return d

    def bearing_to(self, p):
        """(compass bearing of field point p from the robot's centre, how far the robot must turn to face it), deg;
        the turn is positive clockwise seen from above, within +-180."""
        v = np.asarray(p, float)[:2] - self.robot_center
        bearing = float(np.degrees(np.arctan2(v[0], v[1]))) % 360
        return bearing, float((bearing - self.facing_deg + 180) % 360 - 180)

    def set_up(self, up_cam):
        """Camera tilt and roll from the IMU: up_cam is 'up' in the camera frame. Which way the robot faces comes
        from facing_deg (set_facing)."""
        u = np.asarray(up_cam, float)
        u = u / np.linalg.norm(u)
        self._up = u
        h = np.array([0.0, 0.0, 1.0]) - u[2] * u  # the lens direction, levelled
        if np.linalg.norm(h) < 0.2:  # lens pointing almost straight up or down: heading undefined
            return
        h /= np.linalg.norm(h)
        a = np.radians(self.facing_deg)
        field_axes = np.column_stack([[np.sin(a), np.cos(a), 0], [0, 0, 1], [np.cos(a), -np.sin(a), 0]])
        camera_axes = np.column_stack([h, u, np.cross(h, u)])
        self.R = field_axes @ camera_axes.T
        self.pitch_deg = float(np.degrees(np.arcsin(np.clip(u[2], -1, 1))))
        self.roll_deg = float(np.degrees(np.arctan2(u[0], -u[1])))
        self.tilt_source = "imu"

    # --- frames -------------------------------------------------------------------------------------------
    def point_to_field(self, p_cam):
        return self.R @ np.asarray(p_cam) + self.camera_pos

    def dir_to_field(self, d_cam):
        d = self.R @ np.asarray(d_cam)
        return d / np.linalg.norm(d)

    def yaw_from_camera(self, origin, direction):
        """Horizontal angle (deg) of a field-frame ray from the line toward the camera; positive = person's left."""
        return _ccw_angle(self.camera_pos[:2] - origin[:2], direction[:2])

    def amplify_head(self, origin, direction, gain=None):
        """People turn the head only part of the way and the eyes do the rest, so a head ray points short of the
        target. Scale its sideways angle from the camera by head_yaw_gain."""
        gain = self.classifier.get("head_yaw_gain", 1.0) if gain is None else gain
        extra = np.radians((gain - 1) * self.yaw_from_camera(origin, direction))
        c, s = np.cos(extra), np.sin(extra)
        d = np.array([c * direction[0] - s * direction[1], s * direction[0] + c * direction[1], direction[2]])
        return d / np.linalg.norm(d)

    # --- classification -----------------------------------------------------------------------------------
    def classify(self, origin, direction, keep=None):
        """(table id or None, details). keep: the current answer, kept while the ray is within hysteresis_deg of
        that table. details: angles_deg per table (how far the ray's horizontal direction is outside the table's
        span, 0 inside), pitch_deg of the ray, via_robot (the robot is in that direction, in front of the table),
        robot (robot_blocks is on and the robot is in the way)."""
        c = self.classifier
        o, d = np.asarray(origin, float), np.asarray(direction, float)
        yaw, pitch = _yaw_pitch(d)
        angles = {t.id: self._azimuth_miss(o, yaw, t) for t in self.tables}
        info = {"angles_deg": angles, "pitch_deg": pitch, "via_robot": False, "robot": False}
        if not c.get("min_pitch_deg", -65) <= pitch <= c.get("max_pitch_deg", 30):
            return None, info
        inside = [k for k, v in angles.items() if v == 0.0]
        if keep in angles and angles[keep] <= c.get("hysteresis_deg", 6):
            best = keep
        elif inside:
            best = min(inside, key=lambda k: self._distance(o, self.table(k)))
        else:
            best = min(angles, key=angles.get)
            if angles[best] > c.get("max_angle_deg", 25):
                return None, info
        if self._azimuth_miss(o, yaw, self.robot) == 0.0 and self.robot_distance(o) < self._distance(o, self.table(best)):
            info["via_robot"] = True
            if c.get("robot_blocks", False):
                info["robot"] = True
                return None, info
        return best, info

    @staticmethod
    def _azimuth_miss(o, yaw, box):
        """Degrees the compass direction yaw lies outside the box's horizontal span seen from o (0 when inside)."""
        wrap = lambda a: (a + 180) % 360 - 180
        v = box.samples[:, :2] - o[:2]
        c = box.center[:2] - o[:2]
        mid = np.degrees(np.arctan2(c[0], c[1]))  # spans are measured around the box's own centre: never wrap
        rel = wrap(np.degrees(np.arctan2(v[:, 0], v[:, 1])) - mid)
        off = wrap(yaw - mid)
        lo, hi = rel.min(), rel.max()
        return 0.0 if lo <= off <= hi else float(min(abs(wrap(off - lo)), abs(wrap(off - hi))))

    @staticmethod
    def _distance(o, box):
        return float(np.hypot(*np.maximum(0, np.maximum(box.lo[:2] - o[:2], o[:2] - box.hi[:2]))))

    def side_of(self, yaw_from_camera, eye=None):
        """The side region in the direction of a sideways angle from the camera (positive = person's left), seen
        from eye (field xy, m; default the nominal spot)."""
        return self._sides(eye).get("left" if yaw_from_camera > 0 else "right")

    def _sides(self, eye=None):
        """The nearest side region more than 30 degrees to the person's left / right of the camera, seen from eye.
        Only regions marked side count (all of them if none is marked), so table and box are never held."""
        eye = self.person_pos if eye is None else np.asarray(eye, float)[:2]
        out = {}
        for t in [t for t in self.tables if t.side] or self.tables:
            a = _ccw_angle(self.camera_pos[:2] - eye, t.top_center[:2] - eye)
            if abs(a) > 30:
                key = "left" if a > 0 else "right"
                if key not in out or abs(a) < out[key][1]:
                    out[key] = (t.id, abs(a))
        return {k: v[0] for k, v in out.items()}


def _yaw_pitch(d):
    """Field-frame direction -> (compass yaw clockwise from +y, pitch up), degrees."""
    return float(np.degrees(np.arctan2(d[0], d[1]))), float(np.degrees(np.arctan2(d[2], np.hypot(d[0], d[1]))))


def _ccw_angle(a, b):
    """Angle (deg) from 2D vector a to b, positive counter-clockwise seen from above."""
    return float(np.degrees(np.arctan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1])))


def _ray_entry(o, d, lo, hi):
    """Distance along the ray to where it enters the box (0 if it starts inside), or None if it misses."""
    tmin, tmax = 0.0, np.inf
    for k in range(3):
        if abs(d[k]) < 1e-12:
            if o[k] < lo[k] or o[k] > hi[k]:
                return None
            continue
        t1, t2 = (lo[k] - o[k]) / d[k], (hi[k] - o[k]) / d[k]
        tmin, tmax = max(tmin, min(t1, t2)), min(tmax, max(t1, t2))
        if tmin > tmax:
            return None
    return tmin


def quat_to_matrix(i, j, k, real):
    """Rotation matrix of a unit quaternion (vector part i, j, k)."""
    return np.array([
        [1 - 2 * (j * j + k * k), 2 * (i * j - k * real), 2 * (i * k + j * real)],
        [2 * (i * j + k * real), 1 - 2 * (i * i + k * k), 2 * (j * k - i * real)],
        [2 * (i * k - j * real), 2 * (j * k + i * real), 1 - 2 * (i * i + j * j)]])


class RobotHeading:
    """Which way the robot faces, from the OAK-D IMU's rotation vector (gyro + accelerometer fusion, no compass).

    The IMU knows how far it has turned, not which way the field is, so it is anchored to a known facing: at
    start, field.json's camera.facing_deg (start the robot at its home heading), later whenever set() is called
    (the robot reports its heading, or someone presses 'reset to home' on the page). Measured on this OAK-D at
    rest: under 0.05 deg of drift a minute. The same reading gives the camera's tilt and roll.
    """

    def __init__(self, fld):
        self.field = fld
        self.anchor = None  # (IMU yaw, facing_deg) at the anchoring moment
        self.yaw = None  # the IMU's latest yaw, deg counter-clockwise in its own world frame

    def update(self, i, j, k, real):
        """One rotation-vector reading: updates the field's camera tilt, robot facing and camera position."""
        M = self.field.rotation_vector_to_camera
        R = quat_to_matrix(i, j, k, real)  # IMU -> IMU world (z up)
        up_cam = M @ R.T @ np.array([0.0, 0.0, 1.0])
        # The camera's x axis (image right) stays level whatever the tilt; the lens heading is 90 deg left of it.
        right = R @ M.T @ np.array([1.0, 0.0, 0.0])
        if np.hypot(right[0], right[1]) < 0.3:  # camera rolled on its side: heading unreliable
            return
        self.yaw = float(np.degrees(np.arctan2(right[1], right[0]))) + 90.0
        if self.anchor is None:
            self.anchor = (self.yaw, self.field.facing_deg)
        # IMU yaw grows counter-clockwise seen from above; facing_deg grows clockwise. turn_sign flips this if the
        # IMU's axes turn out mirrored (check on site: turn the robot clockwise, the page must say clockwise).
        self.field.set_up(up_cam)
        self.field.set_facing(self.anchor[1] - self.field.turn_sign * (self.yaw - self.anchor[0]), "imu")

    def set(self, facing_deg, source="set"):
        """The robot is known to face facing_deg now (clockwise from 12 o'clock)."""
        if self.yaw is not None:
            self.anchor = (self.yaw, float(facing_deg))
        self.field.set_facing(facing_deg, source)


class PersonTracker:
    """Where the person stands, measured by stereo depth.

    Anyone whose head is inside the region where a person can be (person.region_cm; the operator off to the side
    is outside it) can be the person; the robot turns toward them. Once found, the person is followed: a face
    within follow_radius of where they were in the last follow_s seconds is them. With several faces, the one
    being followed wins, then the one nearest the camera's line of sight (the robot turns to face its user). While
    the face is lost, depth around the last head position (see gaze.py) still says whether the person is there.
    """

    def __init__(self, fld, alpha=0.3, follow_s=3.0, follow_radius=0.45):
        self.field = fld
        self.alpha, self.follow_s, self.follow_radius = alpha, follow_s, follow_radius
        self.pos = None  # field-frame head position (m), smoothed
        self.last_seen, self.source = None, None

    def in_region(self, p, margin=0.0):
        (x0, x1), (y0, y1) = self.field.region
        return x0 - margin <= p[0] <= x1 + margin and y0 - margin <= p[1] <= y1 + margin

    def following(self, now):
        return (self.pos is not None and self.last_seen is not None and now - self.last_seen <= self.follow_s
                and self.in_region(self.pos, self.follow_radius))

    def _near_followed(self, p, now):
        return self.following(now) and np.linalg.norm(np.asarray(p, float)[:2] - self.pos[:2]) <= self.follow_radius

    def accepts(self, p, now):
        """Is a head at field point p (m) possibly the person?"""
        return self._near_followed(p, now) or self.in_region(p)

    def rank(self, p, now=None):
        """Sort key among accepted faces, lowest wins: the person being followed, then the face nearest the
        middle of the camera's view."""
        f = self.field
        v = np.asarray(p, float)[:2] - f.camera_pos[:2]
        off_axis = abs(_ccw_angle(_forward(f.facing_deg), v))
        return (0 if now is not None and self._near_followed(p, now) else 1, off_axis)

    def is_new(self, p):
        """Is a head at p too far from where the person last was to be them (however long ago that was)?"""
        return self.pos is not None and np.linalg.norm(np.asarray(p, float)[:2] - self.pos[:2]) > self.follow_radius

    def update(self, now, p, source):
        """p: the person's head, field frame (m); source: "face" (stereo depth at the face), "face-size" (no
        depth) or "depth" (depth only, face not found)."""
        p = np.asarray(p, float)
        jump = self.pos is None or not self.following(now) or np.linalg.norm(p[:2] - self.pos[:2]) > self.follow_radius
        self.pos = p.copy() if jump else (1 - self.alpha) * self.pos + self.alpha * p
        self.last_seen, self.source = now, source

    @property
    def spot(self):
        """Where the person stands (field xy, m): measured when known, else field.json's guess."""
        return self.pos[:2] if self.pos is not None else self.field.person_pos

    def eye(self):
        return np.array([*self.pos]) if self.pos is not None else np.array([*self.field.person_pos, self.field.eye_height])

    def report(self, now):
        """JSON-ready: position and distances (cm), or None before the person was ever seen."""
        if self.pos is None:
            return None
        f, p = self.field, self.pos
        cm = lambda v: round(float(v) * 100, 1)
        robot_edge = f.robot_distance(p)
        bearing, turn = f.bearing_to(p)
        return {
            "position_cm": [cm(v) for v in p],
            "to_camera_cm": cm(np.linalg.norm(p[:2] - f.camera_pos[:2])),
            "to_robot_cm": cm(robot_edge),
            "to_robot_center_cm": cm(np.linalg.norm(p[:2] - f.robot_center)),
            "to_tables_cm": {t.id: cm(Field._distance(p, t)) for t in f.tables},
            "bearing_deg": round(bearing, 1),  # direction from the robot's centre, clockwise from 12 o'clock
            "turn_to_face_deg": round(turn, 1),  # how far the robot must turn to face them, + clockwise from above
            "source": self.source,
            "age_s": round(now - self.last_seen, 1),
        }


class RaySelector:
    """Eye gaze or the head's direction? The eyes, unless the head is turned far (the nose hides one eye) or the two
    eyes' yaw disagree (an iris was misread, e.g. in shadow). Once on the eyes both limits are eyes_hysteresis_deg
    looser, so the ray doesn't flick between the two: they can point tens of degrees apart."""

    def __init__(self, classifier):
        self.c = classifier
        self.eyes_on = False

    def update(self, head_yaw, eyes):
        """head_yaw: degrees from facing the camera; eyes: {name: (yaw, pitch)} calibrated, or None. True = eyes."""
        c = self.c
        slack = c.get("eyes_hysteresis_deg", 5) if self.eyes_on else 0
        self.eyes_on = bool(eyes is not None and len(eyes) == 2
                            and abs(head_yaw) < c.get("eyes_max_head_yaw_deg", 30) + slack
                            and abs(eyes["left"][0] - eyes["right"][0]) < c.get("eyes_max_disagree_deg", 15) + slack)
        return self.eyes_on


class TargetTracker:
    """Turns per-frame rays into a steady answer.

    A new answer must win dwell_frames frames in a row. When the face is lost the answer is kept for lost_grace_s
    (detection drops single frames); after that, if the head was turned at least lost_side_yaw_deg toward a side,
    that side's region is kept until the face returns or hold_lost_side_s passes; otherwise the answer is cleared.
    When stereo depth shows the person has left their spot (present=False), the answer is cleared at once after
    lost_grace_s instead."""

    def __init__(self, fld):
        self.field = fld
        c = fld.classifier
        self.dwell = int(c.get("dwell_frames", 4))
        self.grace = float(c.get("lost_grace_s", 0.5))
        self.hold_side = float(c.get("hold_lost_side_s", 30))
        self.side_yaw = float(c.get("lost_side_yaw_deg", 35))
        self.current = None
        self.candidate, self.count = None, 0
        self.last_seen, self.last_yaw, self.last_origin = None, 0.0, None
        self.last = {}

    def update(self, now, origin_cam=None, dir_cam=None, source=None, present=None):
        """origin/dir in the camera frame (m), or None when no face is tracked. source "head" rays are scaled by
        head_yaw_gain. present (face lost only): whether depth still sees the person on their spot, None if
        unknown. Returns a JSON-ready dict."""
        if origin_cam is None:
            return self._lost(now, present)
        o, d = self.field.point_to_field(origin_cam), self.field.dir_to_field(dir_cam)
        self.last_seen, self.last_yaw, self.last_origin = now, self.field.yaw_from_camera(o, d), o
        if source == "head":
            d = self.field.amplify_head(o, d)
        raw, info = self.field.classify(o, d, keep=self.current)
        if raw == self.current:
            self.candidate, self.count = None, 0
        elif raw == self.candidate:
            self.count += 1
        else:
            self.candidate, self.count = raw, 1
        if self.count >= self.dwell:
            self.current, self.candidate, self.count = raw, None, 0
        self.last = {
            "raw": raw, "source": source,
            "angles_deg": {k: (round(v, 1) if np.isfinite(v) else None) for k, v in info["angles_deg"].items()},
            "via_robot": info["via_robot"], "robot": info["robot"], "pitch_deg": round(info["pitch_deg"], 1),
            "origin_cm": [round(float(x) * 100, 1) for x in o],
            "direction": [round(float(x), 3) for x in d],
            "yaw_from_camera": round(self.last_yaw, 1),
        }
        return self._out()

    def _lost(self, now, present=None):
        if self.last_seen is None:
            self.current, self.last = None, {"raw": None, "source": None}
            return self._out()
        lost = now - self.last_seen
        if lost > self.grace and present is False:
            # Depth shows nobody on the spot: the person left. Forget the turn, so later frames where depth can't
            # tell (present None) don't bring the side region back.
            self.current, self.candidate, self.count, self.last_seen = None, None, 0, None
            self.last = {"raw": None, "source": "lost", "present": False}
            return self._out()
        if lost > self.grace:
            self.candidate, self.count = None, 0
            # Past ~110 degrees the person has turned away from the field, not toward a side table.
            if present is not False and self.side_yaw <= abs(self.last_yaw) <= 110 and lost <= self.hold_side:
                self.current = self.field.side_of(self.last_yaw, self.last_origin)
            else:
                self.current = None
        self.last = {"raw": None, "source": "lost", "lost_s": round(lost, 1), "yaw_from_camera": round(self.last_yaw, 1),
                     "present": present}
        if self.current is None and lost > self.hold_side:
            self.last_seen = None
        return self._out()

    def _out(self):
        t = self.field.table(self.current) if self.current else None
        return {**self.last, "table": self.current, "name": t.name if t else None}


def report(fld):
    """Where each table lies seen from the nominal person spot, and whether it can be told apart."""
    eye = np.array([*fld.person_pos, fld.eye_height])
    to_cam = fld.camera_pos[:2] - eye[:2]
    rc = fld.robot_center
    print(f"Person at ({fld.person_pos[0] * 100:.0f}, {fld.person_pos[1] * 100:.0f}) cm, eye height {fld.eye_height * 100:.0f} cm; "
          f"camera at ({', '.join(f'{v * 100:.0f}' for v in fld.camera_pos)}) cm, {np.linalg.norm(to_cam) * 100:.0f} cm from the person horizontally; "
          f"robot centre {np.linalg.norm(rc - eye[:2]) * 100:.0f} cm from the person")
    for t in fld.tables:
        gap = np.hypot(*np.maximum(0, np.maximum(t.lo[:2] - eye[:2], eye[:2] - t.hi[:2])))
        print(f"  Person to nearest edge of {t.name}: {gap * 100:.0f} cm")
    print("\nAngles relative to the person facing the camera; positive = the person's left (9 o'clock)\n")
    spans = {}
    for t in fld.tables:
        yaws = np.array([_ccw_angle(to_cam, p) for p in t.samples[:, :2] - eye[:2]])
        c = _ccw_angle(to_cam, t.top_center[:2] - eye[:2])
        pitch = np.degrees(np.arctan2(t.hi[2] - eye[2], np.linalg.norm(t.top_center[:2] - eye[:2])))
        spans[t.id] = (yaws.min(), yaws.max())
        warn = "  ⚠ beyond about 60°: the face is lost when the head turns this far" if max(abs(yaws.min()), abs(yaws.max())) > FACE_DETECT_LIMIT_DEG else ""
        print(f"  {t.name:<15} centre {c:+6.1f}°, span {yaws.min():+6.1f}° … {yaws.max():+6.1f}°, pitch to table-top centre {pitch:+5.1f}°{warn}")
    ids = list(spans)
    print()
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            (a0, a1), (b0, b1) = spans[ids[i]], spans[ids[j]]
            gap = max(b0 - a1, a0 - b1)
            word = f"{gap:.1f}° apart" if gap > 0.05 else f"overlap {-gap:.1f}°" if gap < -0.05 else "touching (corners meet): the boundary is right here"
            print(f"  {fld.table(ids[i]).name} and {fld.table(ids[j]).name}: {word}")

    # The camera sits below a standing person's face; aim it at the face. 640x480 sees about +-27 deg vertically.
    horiz = np.linalg.norm(to_cam)
    elev = {h: np.degrees(np.arctan2(h / 100 - fld.camera_pos[2], horiz)) for h in (140, 150, 160, 170)}
    aim = (min(elev.values()) + max(elev.values())) / 2
    print("\nThe camera is below the face: " + ", ".join(f"eye height {h} cm is {e:.0f}° above the lens" for h, e in elev.items())
          + f"\n  Tilt the camera up to about {aim:.0f}° (the page shows the IMU reading) and eye heights of 140–170 cm all fall within ±{(max(elev.values()) - min(elev.values())) / 2:.0f}° of the image centre (the image spans about ±27° vertically)")
    print()
    for t in fld.tables:
        top = t.samples[np.isclose(t.samples[:, 2], t.hi[2])]
        hidden = []
        for p in top:
            d = p - eye
            tr, tt = _ray_entry(eye, d, fld.robot.lo, fld.robot.hi), _ray_entry(eye, d, t.lo, t.hi)
            hidden.append(tr is not None and (tt is None or tr < tt))
        if np.mean(hidden) > 0:
            print(f"  ⚠ Seen from the person's eyes, {np.mean(hidden):.0%} of the {t.name} top is hidden by the robot (robot height {fld.robot_height * 100:.0f} cm): "
                  f"looking there can't be told apart from looking at the robot; the answer is flagged via_robot")


if __name__ == "__main__":
    report(Field.load(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PATH))
