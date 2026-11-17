"""Synthetic checks of the field model and table classifier; no camera needed. Run: python test_field.py"""
import numpy as np

from field import Field, PersonTracker, TargetTracker, camera_to_field_rotation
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
    """'Positive yaw = the person's left' in the camera frame must land on the 9 o'clock table."""
    o_cam = FLD.R.T @ (eye_point() - FLD.camera_pos)
    for yaw, expect in ((55, "left"), (-55, "right"), (0, "middle")):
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
    """Looking down at the floor just in front must not count as the middle table (the review found it did)."""
    table, info = FLD.classify(eye_point(), _unit(np.array([0.0, 0.22, -1.20])))
    assert table is None, info


def test_robot_is_flagged():
    eye = eye_point()
    table, info = FLD.classify(eye, _unit(FLD.camera_pos - eye))  # looking at the camera
    assert info["via_robot"] or info["robot"], info
    # Off to the side of the robot, the middle table is seen directly.
    corner = np.array([FLD.table("middle").hi[0] - 0.05, FLD.table("middle").lo[1] + 0.05, FLD.table("middle").hi[2]])
    table, info = FLD.classify(eye, _unit(corner - eye))
    assert table == "middle" and not info["via_robot"], info


def test_head_gain_reaches_side_table():
    """A head turned 22 deg toward the left table (eyes doing the rest) reads as left with the gain, middle without."""
    eye = eye_point()
    to_cam = _unit(np.array([*(FLD.camera_pos[:2] - eye[:2]), 0.0]))
    a = np.radians(22)  # counter-clockwise = person's left
    d = _unit(np.array([to_cam[0] * np.cos(a) - to_cam[1] * np.sin(a), to_cam[0] * np.sin(a) + to_cam[1] * np.cos(a), -0.25]))
    assert np.isclose(FLD.yaw_from_camera(eye, d), 22, atol=0.5)
    assert FLD.classify(eye, FLD.amplify_head(eye, d, 1.0))[0] == "middle"
    assert FLD.classify(eye, FLD.amplify_head(eye, d, 1.5))[0] == "left"


def test_tracker_dwell_and_lost_face_hold():
    tr = TargetTracker(FLD)
    left = FLD.table("left")
    o_cam, d_cam = camera_ray_toward(left.top_center)
    out = None
    for i in range(tr.dwell):
        out = tr.update(i * 0.03, o_cam, d_cam, "gaze")
    assert out["table"] == "left" and out["name"] == left.name
    # One stray frame toward the middle doesn't switch.
    o2, d2 = camera_ray_toward(FLD.table("middle").top_center)
    assert tr.update(0.2, o2, d2, "gaze")["table"] == "left"
    # Face lost while turned toward the left table: keep it until the face returns or hold_lost_side_s passes.
    assert tr.update(0.25, o_cam, d_cam, "gaze")["table"] == "left"
    assert tr.update(5.0)["table"] == "left" and tr.update(5.0)["source"] == "lost"
    assert tr.update(0.25 + tr.hold_side + 0.1)["table"] is None


def test_brief_dropout_keeps_middle():
    tr = TargetTracker(FLD)
    o, d = camera_ray_toward(FLD.table("middle").top_center)
    for i in range(tr.dwell):
        tr.update(i * 0.03, o, d, "gaze")
    assert tr.update(0.15)["table"] == "middle"  # one dropped frame
    assert tr.update(0.18, o, d, "gaze")["table"] == "middle"
    assert tr.update(0.18 + tr.grace + 0.1)["table"] is None  # lost facing forward: no guess


def test_lost_while_turning_infers_side():
    """Turning past lost_side_yaw toward the right and then losing the face reports the right table."""
    tr = TargetTracker(FLD)
    o_cam, _ = camera_ray_toward(FLD.table("middle").top_center)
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
    for yaw, expect in ((0, "middle"), (50, "left"), (-50, "right")):
        for pitch in (0, -15, -30, -45, -60):
            assert FLD.classify(eye_point(), _toward_yaw(yaw, pitch))[0] == expect, (yaw, pitch)


def test_hysteresis_at_the_middle_left_boundary():
    """Just past the edge of the middle table into the left one: stays middle if that's the current answer."""
    edge = next(y for y in np.arange(20, 40, 0.1) if FLD.classify(eye_point(), _toward_yaw(y, -20))[0] == "left")
    h = FLD.classifier.get("hysteresis_deg", 6)
    d = _toward_yaw(edge + h - 1, -20)
    assert FLD.classify(eye_point(), d)[0] == "left"
    assert FLD.classify(eye_point(), d, keep="middle")[0] == "middle"
    assert FLD.classify(eye_point(), _toward_yaw(edge + h + 1, -20), keep="middle")[0] == "left"


def test_tracker_does_not_flicker_at_a_boundary():
    """Noise of a few degrees around the middle/left edge: one switch at most, not one every few frames."""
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
    """Found near field.json's spot, then followed as they step back a metre in small steps; a face appearing
    elsewhere (the operator) is not taken for them."""
    pt = PersonTracker(FLD)
    spot = np.array([*FLD.person_pos, 1.55])
    assert pt.accepts(spot, 0.0)
    operator = spot + [1.2, 0.3, 0]
    assert not pt.accepts(operator, 0.0)
    pt.update(0.0, spot, "face")
    for i in range(1, 51):
        p = spot + [0, -0.02 * i, 0]
        assert pt.accepts(p, i * 0.1)
        pt.update(i * 0.1, p, "face")
    assert np.allclose(pt.spot, (spot + [0, -1.0, 0])[:2], atol=0.05)
    far_back = spot + [0, -1.05, 0]  # outside max_offset of the spot, but where the person now stands
    assert np.linalg.norm(far_back[:2] - FLD.person_pos) > FLD.max_offset
    assert pt.accepts(far_back, 5.1)
    assert not pt.accepts(far_back, 5.1 + pt.follow_s + 1)  # long gone: back to the spot in field.json
    assert pt.is_new(spot) and not pt.is_new(far_back)
    r = pt.report(5.1)
    assert r["from_spot_cm"] > 90 and r["to_camera_cm"] > 150


def test_operator_crossing_the_spot_does_not_take_the_persons_place():
    """The operator walks across the spot and off to the side; then the person stands on the spot. With both in
    view, the person wins, and the operator isn't followed far from the spot."""
    pt = PersonTracker(FLD)
    spot = np.array([*FLD.person_pos, 1.6])
    t = 0.0
    for x in np.arange(0.0, 1.6, 0.03):  # operator at 1.5 m/s, 30 fps
        p = spot + [x, 0, 0]
        if pt.accepts(p, t):
            pt.update(t, p, "face")
        t += 1 / 30
    operator = spot + [1.5, 0, 0]
    assert not pt.accepts(operator, t)
    person = spot + [0.05, -0.1, 0]
    faces = [p for p in (operator, person) if pt.accepts(p, t)]
    assert min(faces, key=pt.distance) is person


def test_side_table_from_where_the_person_stands():
    """The side inference uses the measured position: standing further back still finds the side tables."""
    eye = np.array([0.0, -1.27])
    assert FLD.side_of(40, eye) == "left" and FLD.side_of(-40, eye) == "right"


def test_lost_face_cleared_when_depth_shows_nobody():
    tr = TargetTracker(FLD)
    o_cam, _ = camera_ray_toward(FLD.table("middle").top_center)
    a = np.radians(45)
    d_cam = _unit(np.array([np.sin(a), 0.2, -np.cos(a)]))
    for i in range(tr.dwell):
        tr.update(i * 0.03, o_cam, d_cam, "head")
    assert tr.update(1.0, present=True)["table"] == "left"  # turned away, but still standing there
    assert tr.update(1.1, present=None)["table"] == "left"  # depth unsure: keep
    assert tr.update(1.2, present=False)["table"] is None  # walked off
    assert tr.update(4.5, present=None)["table"] is None  # and depth can't tell any more: stays cleared
    assert tr.update(20.0)["table"] is None


def _unit(v):
    return v / np.linalg.norm(v)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
