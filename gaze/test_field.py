"""Synthetic checks of the field model and table classifier; no camera needed. Run: python test_field.py"""
import numpy as np

from field import Field, PersonTracker, RobotHeading, TargetTracker, camera_to_field_rotation, quat_to_matrix
from head_pose import facing_angles

FLD = Field.load()


def eye_point():
    return np.array([*FLD.person_pos, FLD.eye_height])


def camera_ray_toward(field_point, origin=None):
    """A camera-frame ray from the person's eyes (given in the field) toward a field point."""
    o = eye_point() if origin is None else origin
    d = field_point - o
    R = FLD.R
    return R.T @ (o - FLD.camera_pos), R.T @ (d / np.linalg.norm(d))


def test_rotation_is_proper_and_faces_the_person():
    R = camera_to_field_rotation(180, 0)
    assert np.allclose(R.T @ R, np.eye(3)) and np.isclose(np.linalg.det(R), 1)
    assert np.allclose(R[:, 2], [0, -1, 0])  # lens toward 6 o'clock
    assert np.allclose(R[:, 1], [0, 0, -1])  # image down is down
    assert np.allclose(R[:, 0], [-1, 0, 0])  # image right is 9 o'clock for a camera looking at 6 o'clock
    tilted = camera_to_field_rotation(180, 20)
    assert tilted[2, 2] > 0.3  # pitched up: the lens points up


def test_person_turning_left_looks_at_left_table():
    """'Positive yaw = the person's left' in the camera frame must land on the 9 o'clock region (and on table, the
    left half of the 12 o'clock table)."""
    o_cam = FLD.R.T @ (eye_point() - FLD.camera_pos)
    for yaw, expect in ((55, "left"), (-55, "right"), (12, "table"), (-12, "box")):
        a = np.radians(yaw)
        d_cam = np.array([np.sin(a), 0.2, -np.cos(a)])  # facing the camera, turned by yaw, looking a little down
        d_cam /= np.linalg.norm(d_cam)
        assert np.isclose(facing_angles(d_cam)[0], yaw, atol=1e-6)
        table, _ = FLD.classify(FLD.point_to_field(o_cam), FLD.dir_to_field(d_cam))
        assert table == expect, (yaw, table)


def test_rays_at_each_table_classify():
    for t in FLD.tables:
        table, info = FLD.classify(eye_point(), _unit(t.top_center - eye_point()))
        assert table == t.id and info["angles_deg"][t.id] == 0.0, (t.id, table, info)


def test_round_trip_through_camera_frame():
    for t in FLD.tables:
        o_cam, d_cam = camera_ray_toward(t.top_center)
        assert np.allclose(FLD.point_to_field(o_cam), eye_point())
        table, _ = FLD.classify(FLD.point_to_field(o_cam), FLD.dir_to_field(d_cam))
        assert table == t.id


def test_ceiling_and_floor_behind_are_none():
    table, _ = FLD.classify(eye_point(), np.array([0.0, 0.0, 1.0]))
    assert table is None
    table, _ = FLD.classify(eye_point(), _unit(np.array([0.0, -1.0, -0.2])))  # behind the person
    assert table is None


def test_floor_in_front_is_none():
    """Looking down at the floor just in front must not count as the 12 o'clock table (the review found it did)."""
    table, info = FLD.classify(eye_point(), _unit(np.array([0.0, 0.22, -1.20])))
    assert table is None, info


def test_robot_is_flagged():
    eye = eye_point()
    table, info = FLD.classify(eye, _unit(FLD.camera_pos - eye))  # looking at the camera
    assert info["via_robot"] or info["robot"], info
    # Off to the side of the robot, the outer corners of table and box are seen directly.
    for tid, x in (("table", FLD.table("table").lo[0] + 0.05), ("box", FLD.table("box").hi[0] - 0.05)):
        corner = np.array([x, FLD.table(tid).lo[1] + 0.05, FLD.table(tid).hi[2]])
        table, info = FLD.classify(eye, _unit(corner - eye))
        assert table == tid and not info["via_robot"], (tid, info)


def test_head_gain_reaches_side_table():
    """A head turned 22 deg toward the left region (eyes doing the rest) reads as left with the gain, table without."""
    eye = eye_point()
    to_cam = _unit(np.array([*(FLD.camera_pos[:2] - eye[:2]), 0.0]))
    a = np.radians(22)  # counter-clockwise = person's left
    d = _unit(np.array([to_cam[0] * np.cos(a) - to_cam[1] * np.sin(a), to_cam[0] * np.sin(a) + to_cam[1] * np.cos(a), -0.25]))
    assert np.isclose(FLD.yaw_from_camera(eye, d), 22, atol=0.5)
    assert FLD.classify(eye, FLD.amplify_head(eye, d, 1.0))[0] == "table"
    assert FLD.classify(eye, FLD.amplify_head(eye, d, 1.5))[0] == "left"


def test_tracker_dwell_and_lost_face_hold():
    tr = TargetTracker(FLD)
    left = FLD.table("left")
    o_cam, d_cam = camera_ray_toward(left.top_center)
    out = None
    for i in range(tr.dwell):
        out = tr.update(i * 0.03, o_cam, d_cam, "gaze")
    assert out["table"] == "left" and out["name"] == left.name
    # One stray frame toward the table doesn't switch.
    o2, d2 = camera_ray_toward(FLD.table("table").top_center)
    assert tr.update(0.2, o2, d2, "gaze")["table"] == "left"
    # Face lost while turned toward the left region: keep it until the face returns or hold_lost_side_s passes.
    assert tr.update(0.25, o_cam, d_cam, "gaze")["table"] == "left"
    assert tr.update(5.0)["table"] == "left" and tr.update(5.0)["source"] == "lost"
    assert tr.update(0.25 + tr.hold_side + 0.1)["table"] is None


def test_brief_dropout_keeps_the_answer():
    tr = TargetTracker(FLD)
    o, d = camera_ray_toward(FLD.table("box").top_center)
    for i in range(tr.dwell):
        tr.update(i * 0.03, o, d, "gaze")
    assert tr.update(0.15)["table"] == "box"  # one dropped frame
    assert tr.update(0.18, o, d, "gaze")["table"] == "box"
    assert tr.update(0.18 + tr.grace + 0.1)["table"] is None  # lost facing forward: no guess


def test_lost_while_turning_infers_side():
    """Turning past lost_side_yaw toward the right and then losing the face reports the right region."""
    tr = TargetTracker(FLD)
    o_cam, _ = camera_ray_toward(FLD.table("box").top_center)
    a = np.radians(-45)  # toward the person's right
    d_cam = _unit(np.array([np.sin(a), 0.2, -np.cos(a)]))
    tr.update(0.0, o_cam, d_cam, "head")
    assert tr.update(tr.grace + 0.1)["table"] == "right"


def test_imu_tilt_matches_configured_tilt():
    """Gravity seen by a camera pitched p degrees must give the same rotation as pitch_deg = p."""
    for facing, pitch in ((180, 0), (180, 26), (170, -10), (90, 15)):
        R = camera_to_field_rotation(facing, pitch)
        f = Field.load()
        f.facing_deg = facing
        f.set_up(R.T @ np.array([0.0, 0.0, 1.0]))
        assert np.allclose(f.R, R, atol=1e-9), (facing, pitch)
        assert np.isclose(f.pitch_deg, pitch) and abs(f.roll_deg) < 1e-6


def test_imu_reading_from_this_camera():
    """The OAK-D's accelerometer read (-0.35, 8.98, 4.31) with the lens visibly tilted up at the ceiling."""
    f = Field.load()
    up = f.imu_to_camera @ np.array([-0.347, 8.975, 4.308])
    f.set_up(up)
    assert 20 < f.pitch_deg < 30 and abs(f.roll_deg) < 5, (f.pitch_deg, f.roll_deg)
    # A head 16 cm below the image centre and 75 cm away is then about 18 cm above the camera, not 16 cm below.
    head = f.point_to_field(np.array([0.183, 0.163, 0.75]))
    assert 0.15 < head[2] - f.camera_pos[2] < 0.22, head


def _toward_yaw(yaw_deg, pitch_deg):
    """A field-frame direction from the person's eyes, yaw from the camera (positive = person's left)."""
    to_cam = FLD.camera_pos[:2] - eye_point()[:2]
    ref = np.arctan2(to_cam[1], to_cam[0]) + np.radians(yaw_deg)
    p = np.radians(pitch_deg)
    return np.array([np.cos(p) * np.cos(ref), np.cos(p) * np.sin(ref), np.sin(p)])


def test_pitch_does_not_change_the_table():
    """Up/down noise must not flip the answer: from level down to steeply at the floor in front of the table."""
    for yaw, expect in ((12, "table"), (-12, "box"), (50, "left"), (-50, "right")):
        for pitch in (0, -15, -30, -45, -60):
            assert FLD.classify(eye_point(), _toward_yaw(yaw, pitch))[0] == expect, (yaw, pitch)


def test_hysteresis_at_the_table_and_left_boundary():
    """Just past the edge of table into left: stays table if that's the current answer."""
    edge = next(y for y in np.arange(20, 40, 0.1) if FLD.classify(eye_point(), _toward_yaw(y, -20))[0] == "left")
    h = FLD.classifier.get("hysteresis_deg", 6)
    d = _toward_yaw(edge + h - 1, -20)
    assert FLD.classify(eye_point(), d)[0] == "left"
    assert FLD.classify(eye_point(), d, keep="table")[0] == "table"
    assert FLD.classify(eye_point(), _toward_yaw(edge + h + 1, -20), keep="table")[0] == "left"


def test_hysteresis_at_the_table_box_boundary():
    """table and box meet straight ahead: either one is kept until the ray is hysteresis_deg past the split."""
    h = FLD.classifier.get("hysteresis_deg", 6)
    edge = next(y for y in np.arange(5, -5, -0.1) if FLD.classify(eye_point(), _toward_yaw(y, -20))[0] == "box")
    assert abs(edge) < 1
    for current, other, sign in (("table", "box", -1), ("box", "table", 1)):
        d = _toward_yaw(edge + sign * (h - 1), -20)
        assert FLD.classify(eye_point(), d)[0] == other
        assert FLD.classify(eye_point(), d, keep=current)[0] == current
        assert FLD.classify(eye_point(), _toward_yaw(edge + sign * (h + 1), -20), keep=current)[0] == other


def test_tracker_does_not_flicker_at_a_boundary():
    """Noise of a few degrees around the table/left edge: one switch at most, not one every few frames."""
    edge = next(y for y in np.arange(20, 40, 0.1) if FLD.classify(eye_point(), _toward_yaw(y, -20))[0] == "left")
    tr = TargetTracker(FLD)
    rng = np.random.default_rng(1)
    answers = []
    for i in range(300):
        d = FLD.R.T @ _toward_yaw(edge + rng.normal(0, 3), -20 + rng.normal(0, 8))
        o = FLD.R.T @ (eye_point() - FLD.camera_pos)
        answers.append(tr.update(i / 30, o, d, "gaze")["table"])
    switches = sum(a != b for a, b in zip(answers, answers[1:]) if a is not None and b is not None)
    assert switches <= 1, switches


def test_person_tracker_follows_the_person_and_ignores_others():
    """Anyone in the region can be the person; the operator off to the side is not. Once followed, the person
    keeps their place against someone nearer the middle of the view."""
    f = Field.load()
    pt = PersonTracker(f)
    person = np.array([-0.4, -1.3, 1.55])  # back and to the left, not on field.json's spot
    operator = np.array([1.3, -1.0, 1.7])  # beside the 3 o'clock table, outside the region
    assert pt.accepts(person, 0.0) and not pt.accepts(operator, 0.0)
    pt.update(0.0, person, "face")
    for i in range(1, 31):  # walks 60 cm to their right
        p = person + [0.02 * i, 0, 0]
        assert pt.accepts(p, i * 0.1)
        pt.update(i * 0.1, p, "face")
    assert np.allclose(pt.spot, (person + [0.6, 0, 0])[:2], atol=0.05)
    other = np.array([0.0, -0.6, 1.5])  # someone else steps in, right in front of the camera
    faces = [pt.pos, other]
    assert min(faces, key=lambda p: pt.rank(p, 3.0)) is faces[0]
    assert pt.is_new(other) and not pt.is_new(pt.pos)
    # Nobody followed any more: the one nearest the middle of the view is taken.
    assert min(faces, key=lambda p: pt.rank(p, 3.0 + pt.follow_s + 1)) is other
    r = pt.report(3.0)
    assert r["to_camera_cm"] > 100 and set(r["to_tables_cm"]) == {"left", "table", "box", "right"}


def test_robot_turns_in_place_carrying_the_camera():
    f = Field.load()
    c0 = f.camera_pos.copy()
    r0 = np.linalg.norm(c0[:2] - f.robot_center)
    f.set_facing(f.home_facing + 90)  # a quarter turn clockwise: from facing 6 o'clock to facing 9 o'clock
    assert np.isclose(np.linalg.norm(f.camera_pos[:2] - f.robot_center), r0) and np.isclose(f.camera_pos[2], c0[2])
    assert f.camera_pos[0] < f.robot_center[0] - 0.9 * r0  # the camera is now on the 9 o'clock side
    assert np.allclose(f.R[:, 2][:2] / np.linalg.norm(f.R[:, 2][:2]), [-1, 0], atol=1e-6)  # lens toward 9 o'clock
    # A person standing at 9 o'clock in front of it: straight ahead, no turn needed.
    p = np.array([-0.7, f.robot_center[1], 1.5])
    bearing, turn = f.bearing_to(p)
    assert np.isclose(bearing, 270) and abs(turn) < 1e-6
    p_cam = f.R.T @ (p - f.camera_pos)
    assert abs(p_cam[0]) < 1e-6 and p_cam[2] > 0
    f.set_facing(f.home_facing)
    assert np.allclose(f.camera_pos, c0)


def test_distance_to_the_turned_robot():
    """The distance to the robot follows its real footprint, not the box around it, when turned 45 deg."""
    f = Field.load()
    p = np.array([0.60, -1.00])
    d0 = f.robot_distance(p)
    assert np.isclose(d0, Field._distance(p, f.robot))  # unturned: footprint and box agree
    f.set_facing(f.home_facing + 45)
    corners = f.robot_corners
    dense = np.array([a + (b - a) * t for a, b in zip(corners, np.roll(corners, -1, 0)) for t in np.linspace(0, 1, 2001)])
    assert np.isclose(f.robot_distance(p), np.linalg.norm(dense - p, axis=1).min(), atol=1e-3)
    assert f.robot_distance(p) > Field._distance(p, f.robot) + 0.05  # the box would be well short
    assert f.robot_distance(f.robot_center) == 0.0


def test_tables_from_a_person_anywhere_with_the_robot_turned():
    """A person near the 9 o'clock table, robot turned to face them: rays toward each table still classify."""
    f = Field.load()
    eye = np.array([-0.55, -0.3, 1.55])
    _, turn = f.bearing_to(eye)
    f.set_facing(f.facing_deg + turn)
    for t in f.tables:
        o_cam, d_cam = f.R.T @ (eye - f.camera_pos), f.R.T @ _unit(t.top_center - eye)
        assert f.classify(f.point_to_field(o_cam), f.dir_to_field(d_cam))[0] == t.id, t.id


def test_robot_heading_from_imu():
    """Rotation-vector readings: the start is the home facing; turning the IMU 40 deg counter-clockwise about
    the vertical (seen from above) is the robot turning 40 deg counter-clockwise; tilt is kept."""
    f = Field.load()
    M = f.rotation_vector_to_camera
    tilt = camera_to_field_rotation(f.home_facing, 27)  # camera -> field, pitched up 27 deg

    def reading(extra_ccw_deg):
        a = np.radians(extra_ccw_deg)
        Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        R = Rz @ tilt @ M.T  # IMU axes -> camera -> world; the IMU world's x/y are arbitrary, z is up
        q = _matrix_to_quat(R)
        assert np.allclose(quat_to_matrix(*q), R, atol=1e-9)
        return q

    h = RobotHeading(f)
    h.update(*reading(0))
    assert np.isclose(f.facing_deg, f.home_facing) and np.isclose(f.pitch_deg, 27, atol=1e-6)
    h.update(*reading(40))
    assert np.isclose(f.facing_deg, (f.home_facing - 40) % 360, atol=1e-6) and np.isclose(f.pitch_deg, 27, atol=1e-6)
    h.set(f.home_facing)  # reset while turned: from now on this is home
    assert np.isclose(f.facing_deg, f.home_facing)
    h.update(*reading(40))
    assert np.isclose(f.facing_deg, f.home_facing, atol=1e-6)


def test_side_table_from_where_the_person_stands():
    """The side inference uses the measured position: standing further back still finds the side regions."""
    eye = np.array([0.0, -1.27])
    assert FLD.side_of(40, eye) == "left" and FLD.side_of(-40, eye) == "right"


def test_side_hold_off_centre_never_picks_table_or_box():
    """Standing off to one side, table or box can lie more than 30 deg off the camera line; only regions marked
    side are held, so a lost face turned that way still holds left or right."""
    assert FLD.side_of(40, np.array([-0.6, -0.5])) == "left"  # all tables would give table here
    assert FLD.side_of(-40, np.array([0.6, -0.9])) == "right"  # and box here
    cfg = dict(FLD.cfg, tables=[{k: v for k, v in t.items() if k != "side"} for t in FLD.cfg["tables"]])
    assert Field(cfg).side_of(40, np.array([-0.6, -0.5])) == "table"  # none marked: every table counts


def test_lost_face_off_centre_holds_the_side_region():
    eye = np.array([-0.6, -0.5, 1.55])
    tr = TargetTracker(FLD)
    o_cam = FLD.R.T @ (eye - FLD.camera_pos)
    a = np.radians(45)  # toward the person's left
    tr.update(0.0, o_cam, _unit(np.array([np.sin(a), 0.2, -np.cos(a)])), "head")
    assert tr.update(tr.grace + 0.1)["table"] == "left"


def test_lost_face_cleared_when_depth_shows_nobody():
    tr = TargetTracker(FLD)
    o_cam, _ = camera_ray_toward(FLD.table("table").top_center)
    a = np.radians(45)
    d_cam = _unit(np.array([np.sin(a), 0.2, -np.cos(a)]))
    for i in range(tr.dwell):
        tr.update(i * 0.03, o_cam, d_cam, "head")
    assert tr.update(1.0, present=True)["table"] == "left"  # turned away, but still standing there
    assert tr.update(1.1, present=None)["table"] == "left"  # depth unsure: keep
    assert tr.update(1.2, present=False)["table"] is None  # walked off
    assert tr.update(4.5, present=None)["table"] is None  # and depth can't tell any more: stays cleared
    assert tr.update(20.0)["table"] is None


def _matrix_to_quat(R):
    """(i, j, k, real) of a rotation matrix, stable for any angle (Shepperd's method)."""
    k = int(np.argmax([np.trace(R), R[0, 0], R[1, 1], R[2, 2]]))
    if k == 0:
        w = np.sqrt(1 + np.trace(R)) / 2
        return [(R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w), w]
    i = k - 1
    j, l = (i + 1) % 3, (i + 2) % 3
    v = np.zeros(3)
    v[i] = np.sqrt(1 + R[i, i] - R[j, j] - R[l, l]) / 2
    v[j] = (R[j, i] + R[i, j]) / (4 * v[i])
    v[l] = (R[l, i] + R[i, l]) / (4 * v[i])
    return [*v, (R[l, j] - R[j, l]) / (4 * v[i])]


def _unit(v):
    return v / np.linalg.norm(v)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
