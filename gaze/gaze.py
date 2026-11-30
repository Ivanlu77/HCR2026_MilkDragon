"""Real-time head pose and eye gaze with an OAK-D: where a head is, which way it points, and where the eyes look.
Open http://localhost:8080.

    python gaze.py [--faces N] [--no-mirror] [--port 8080]

Head pose comes from a 640x480 stream plus stereo depth. Eye gaze (first face only) comes from a crop around
both eyes taken on the camera from the full 4056x3040 sensor image, so only a few hundred kB per frame cross USB.
/pose returns the latest result as JSON, in the camera frame (+x image right, +y image down, +z out of the lens, cm).
"""
import argparse
import datetime
import json
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import depthai as dai
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision

import views
from field import DEFAULT_PATH as FIELD_PATH, Field, PersonTracker, RaySelector, RobotHeading, TargetTracker
from eyes import EYES, IRIS_RADIUS, EyeModel, GazeSmoother, IrisFusion, eye_crop_rect, refine_iris
from head_pose import HeadPoseEstimator, PoseSmoother, facing_angles, locate_in_depth

HERE = Path(__file__).parent
CANONICAL = HERE / "models" / "canonical_face_model.obj"
W, H = 640, 480  # 4:3, the sensor's full height: the camera looks up at standing people and needs the vertical view
PANELS = ["camera", "eyes", "wall", "top", "field"]
MAX_EYE_CROP = (1600, 640)
CALIBRATION_FRAMES = 30
MAX_FPS = 15  # MediaPipe + panel drawing per frame shares the CPU with nav, SLAM and speech


class Hub:
    """Latest JPEG per panel plus the latest pose JSON, shared with the HTTP threads."""

    def __init__(self):
        self.frames = dict.fromkeys(PANELS)
        self.pose = b"{}"
        self.cond = threading.Condition()
        self.calibrate_requested = False
        self.record_request = None  # (label, seconds)
        self.facing_request = None  # degrees, from POST /robot
        # On demand (--on-demand) the camera is open only while a session is wanted (POST /session).
        self.session = "idle"  # idle / starting / running / error
        self.session_wanted = False
        self.session_facing = None
        self.set_session("idle")

    def set_session(self, state, error=None, **extra):
        """Set the session state; when not running, /pose shows only this and extra."""
        with self.cond:
            self.session = state
            if state != "running":
                self.pose = json.dumps({"session": state, "error": error, "time": round(time.time(), 3),
                                        **extra}).encode()
            self.cond.notify_all()

    def request_session(self, active, facing=None):
        with self.cond:
            self.session_wanted = bool(active)
            if active:
                self.session_facing = facing
            self.cond.notify_all()

    def wait_for_session(self):
        """Block until a session is wanted; returns the robot facing it was asked with (or None)."""
        with self.cond:
            self.cond.wait_for(lambda: self.session_wanted)
            self.session = "starting"
            self.pose = json.dumps({"session": "starting", "time": round(time.time(), 3)}).encode()
            return self.session_facing

    def publish(self, images, pose):
        jpgs = {name: cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes() for name, img in images.items()}
        with self.cond:
            self.frames.update(jpgs)
            self.pose = json.dumps(pose).encode()
            self.cond.notify_all()


def make_handler(hub, page):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, body, content_type):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path == "/calibrate":
                hub.calibrate_requested = True
                return self.reply(b"{}", "application/json")
            if self.path == "/record":
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    label = str(body["label"]).strip()[:40]
                    seconds = min(max(float(body.get("seconds", 5)), 1.0), 60.0)
                except (ValueError, KeyError, TypeError):
                    return self.send_error(400)
                if not label:
                    return self.send_error(400)
                hub.record_request = (label, seconds)
                return self.reply(b"{}", "application/json")
            if self.path == "/session":
                # {"active": true, "facing_deg": d} opens the camera (facing_deg optional: which way the robot faces,
                # clockwise from 12 o'clock); {"active": false} closes it so another program can use it. /pose's
                # "session" says when it has happened: running, or idle again.
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    active = bool(body["active"])
                    facing = body.get("facing_deg")
                    facing = None if facing is None else float(facing)
                except (ValueError, KeyError, TypeError):
                    return self.send_error(400)
                if facing is not None and not np.isfinite(facing):
                    return self.send_error(400)
                hub.request_session(active, facing)
                return self.reply(json.dumps({"session": hub.session, "wanted": active}).encode(), "application/json")
            if self.path == "/robot":
                # The robot (or the page's reset button) says which way it faces: {"facing_deg": clockwise from
                # 12 o'clock}. The IMU then measures turns from there.
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    facing = float(body["facing_deg"])
                except (ValueError, KeyError, TypeError):
                    return self.send_error(400)
                if not np.isfinite(facing):
                    return self.send_error(400)
                hub.facing_request = facing
                return self.reply(b"{}", "application/json")
            self.send_error(404)

        def do_GET(self):
            if self.path == "/pose":
                with hub.cond:
                    return self.reply(hub.pose, "application/json")
            if self.path.startswith("/frame/"):
                # The latest picture of one panel, for pages that poll instead of streaming.
                with hub.cond:
                    jpg = hub.frames.get(self.path.removeprefix("/frame/"))
                return self.reply(jpg, "image/jpeg") if jpg else self.send_error(404)
            name = self.path.removeprefix("/stream/")
            if name not in PANELS:
                return self.reply(page, "text/html; charset=utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            last = None
            try:
                while True:
                    with hub.cond:
                        hub.cond.wait_for(lambda: hub.frames[name] is not last)
                        jpg = last = hub.frames[name]
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Handler


def build_pipeline(p, fps):
    """RGB paired with a full-resolution eye crop of the same sensor frame, plus stereo depth aligned to the RGB.
    Returns the RGB+eyes queue, the depth queue, the queue that moves the eye crop, the RGB camera's control queue
    (exposure) and the accelerometer queue (None when the device has no IMU)."""
    rgb = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
    left = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
    right = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
    stereo = p.create(dai.node.StereoDepth)
    stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.FACE)
    # Depth only sets how far away the head is, which changes slowly; 10 fps leaves the camera's processing and the
    # USB link free for the RGB and eye streams.
    left.requestOutput((640, 400), fps=min(fps, 10)).link(stereo.left)
    right.requestOutput((640, 400), fps=min(fps, 10)).link(stereo.right)

    # Undistorted on the camera so depth lines up with it exactly and the pinhole intrinsics apply as-is.
    rgb_out = rgb.requestOutput((W, H), fps=fps, enableUndistortion=True)
    rgb_out.link(stereo.inputAlignTo)

    # The eye crop follows the face: the host sends a new rectangle whenever the eyes move, and ImageManip keeps
    # using the latest one for every frame.
    manip = p.create(dai.node.ImageManip)
    manip.initialConfig.addCrop(1700, 1300, 640, 320)
    manip.initialConfig.setFrameType(dai.ImgFrame.Type.GRAY8)
    manip.setMaxOutputFrameSize(MAX_EYE_CROP[0] * MAX_EYE_CROP[1])
    manip.inputConfig.setWaitForMessage(False)
    manip.inputConfig.setReusePreviousMessage(True)
    rgb.requestFullResolutionOutput(fps=fps).link(manip.inputImage)

    # Depth stays out of the sync so the loop runs at the RGB rate; the latest depth frame is recent enough.
    sync = p.create(dai.node.Sync)
    sync.setSyncThreshold(datetime.timedelta(milliseconds=10))
    rgb_out.link(sync.inputs["rgb"])
    manip.out.link(sync.inputs["eyes"])

    # The IMU's fused orientation gives the camera's tilt and how far the robot has turned.
    imu_queue = None
    if str(p.getDefaultDevice().getConnectedIMU()).upper() not in ("", "NONE"):
        imu = p.create(dai.node.IMU)
        imu.enableIMUSensor(dai.IMUSensor.GAME_ROTATION_VECTOR, 100)
        imu.setBatchReportThreshold(5)
        imu.setMaxBatchReports(20)
        imu_queue = imu.out.createOutputQueue(maxSize=8, blocking=False)
    return (
        sync.out.createOutputQueue(maxSize=2, blocking=False),
        stereo.depth.createOutputQueue(maxSize=1, blocking=False),
        manip.inputConfig.createInputQueue(),
        rgb.inputControl.createInputQueue(),
        imu_queue,
    )


def face_sensor_rect(pts, low_tr, eye_tr):
    """The middle of the face (eyes to mouth, cheek to cheek) in full-sensor pixels, for metering exposure."""
    lo, hi = pts[:, :2].min(0), pts[:, :2].max(0)
    c, half = (lo + hi) / 2, (hi - lo) * 0.3
    corners = [c - half, c + half]
    full = np.array([_xy(eye_tr.invTransformPoint(low_tr.remapPointTo(eye_tr, dai.Point2f(*map(float, q))))) for q in corners])
    src_w, src_h = eye_tr.getSourceSize()
    x0, y0 = np.clip(full.min(0), 0, [src_w - 2, src_h - 2]).astype(int)
    x1, y1 = np.clip(full.max(0), [x0 + 1, y0 + 1], [src_w - 1, src_h - 1]).astype(int)
    return int(x0), int(y0), int(x1 - x0), int(y1 - y0), int(src_w), int(src_h)


class Exposure:
    """Meters auto-exposure on the tracked face, so a bright background (ceiling lights, windows) doesn't leave the
    face and eyes too dark to find the iris. With no face, it meters on the middle of the image, where the camera is
    aimed at the face: metering on the whole image would let ceiling lights darken the face until it can't be found."""

    def __init__(self, control_queue, sensor_size, every=0.5, release_after=10.0):
        self.queue, self.every, self.release_after = control_queue, every, release_after
        w, h = sensor_size
        self.middle = [int(w * 0.3), int(h * 0.25), int(w * 0.4), int(h * 0.5)]
        self.sent_at, self.seen_at, self.rect = -1e9, -1e9, None

    def update(self, now, rect):
        """rect: face_sensor_rect() of the tracked face, or None when there is none."""
        if rect is not None:
            self.seen_at = now
            r = list(rect[:4])
            moved = self.rect is None or max(abs(x - y) for x, y in zip(r, self.rect)) > 0.1 * r[2]
            if moved and now - self.sent_at >= self.every:
                self._send(r, now)
        elif self.rect != self.middle and now - self.seen_at > self.release_after:
            self._send(self.middle, now)

    def _send(self, r, now):
        ctrl = dai.CameraControl()
        ctrl.setAutoExposureRegion(*map(int, r))
        self.queue.send(ctrl)
        self.rect, self.sent_at = list(r), now


def _xy(p):
    return np.array([p.x, p.y])


class EyeTracker:
    """Moves the full-resolution crop to follow the eyes, finds the irises in it, and turns them into a gaze ray.

    Two eye models run side by side on the same frames, one fed MediaPipe's iris landmark from the 640x480 image and
    one the iris refined at full resolution, so their jitter can be compared directly.
    The gaze itself uses IrisFusion: the refined iris where found, else the landmark corrected toward it, median
    filtered.
    """

    def __init__(self, K, crop_queue, eye_pitch=None, median_frames=5):
        self.K = K
        self.crop_queue = crop_queue
        self.crop = None
        self.eye_pitch = eye_pitch
        self.fullres = EyeModel(CANONICAL, K)
        self.lowres = EyeModel(CANONICAL, K)
        self.fusion = IrisFusion(median_frames)
        self.history = {key: deque(maxlen=30) for key in ("head", "eyes_lowres", "eyes_fullres")}
        self.calibration = None  # list of samples while calibrating
        self.calibrated = False
        self.smooth = GazeSmoother()

    def update(self, pts, pose, low_tr, eye_msg):
        """pts: MediaPipe landmarks (px, 640x480 image); pose: unsmoothed head pose for this frame."""
        eye_tr = eye_msg.getTransformation()
        gray = eye_msg.getCvFrame()
        ch, cw = gray.shape[:2]
        to_crop = lambda p: _xy(low_tr.remapPointTo(eye_tr, dai.Point2f(float(p[0]), float(p[1]))))
        to_low = lambda p: _xy(eye_tr.remapPointTo(low_tr, dai.Point2f(float(p[0]), float(p[1]))))
        fx = eye_tr.getIntrinsicMatrix()[0][0]

        lowres, fullres, fused, overlay = {}, {}, {}, {}
        for name, eye in EYES.items():
            iris_low = pts[eye["iris"]]
            contour = np.array([to_crop(pts[i]) for i in eye["contour"]])
            guess = to_crop(iris_low)
            E = self.fullres.eyeball_center(pose, name)
            radius = IRIS_RADIUS * fx / E[2]
            found = None
            if radius * 1.5 < guess[0] < cw - radius * 1.5 and radius < guess[1] < ch - radius:
                found = refine_iris(gray, guess, radius, contour)
            low = self.lowres.raw_angles(pose, name, iris_low)
            lowres[name] = low
            # fullres: the refined iris, or the bare landmark, as before IrisFusion; kept in recordings to compare.
            fullres[name] = self.fullres.raw_angles(pose, name, to_low(found[0])) if found else low
            fused[name] = self.fusion.update(name, low, fullres[name] if found else None)
            e = self.K @ E
            overlay[name] = dict(contour=contour, guess=guess, found=found, eyeball=to_crop(e[:2] / e[2]))

        self._move_crop(pts, pose, low_tr, eye_tr, fx)

        filtered = self.fusion.filtered()
        gaze = self.fullres.gaze_from_angles(pose, filtered, self.eye_pitch)
        gaze_low = self.lowres.gaze_from_angles(pose, lowres, self.eye_pitch)
        for key, d in (("head", pose.forward), ("eyes_lowres", gaze_low.direction), ("eyes_fullres", gaze.direction)):
            self.history[key].append(d)

        if self.calibration is not None:
            self.calibration.append(tuple({name: raw[name] - model.lens_angles(pose, name) for name in EYES}
                                          for model, raw in ((self.fullres, fused), (self.lowres, lowres))))
            if len(self.calibration) >= CALIBRATION_FRAMES:
                self.fullres.calibrate([s[0] for s in self.calibration])
                self.lowres.calibrate([s[1] for s in self.calibration])
                self.calibration, self.calibrated = None, True
                gaze = self.fullres.gaze_from_angles(pose, filtered, self.eye_pitch)

        gaze = self.smooth(gaze)
        refined = {name: overlay[name]["found"] is not None for name in EYES}
        # Everything needed to redo calibration or train a classifier offline; eye angles are uncalibrated.
        r3 = lambda angles: {name: np.round(v, 3).tolist() for name, v in angles.items()}
        sample = {
            "head_R": pose.R.round(5).tolist(),
            "head_pos": pose.position.round(4).tolist(),
            "scale": round(float(pose.scale), 4),
            "eyes_fullres": r3(fullres),
            "eyes_lowres": r3(lowres),
            "eyes_fused": r3(fused),  # fullres, with MediaPipe + running correction where no iris was refined
            "refined": refined,
        }
        return gaze, gray, overlay, refined, sample

    def new_person(self):
        """Someone else is being tracked: their iris correction differs too."""
        self.lost()
        self.fusion = IrisFusion(self.fusion.recent["left"].maxlen)

    def lost(self):
        self.smooth(None)
        self.fusion.reset()
        for h in self.history.values():
            h.clear()

    def jitter(self):
        """Per path, [yaw, pitch] RMS deviation in degrees over the last second: the noise while holding still."""
        out = {}
        for key, h in self.history.items():
            if len(h) >= 10:
                a = np.array([facing_angles(d) for d in h])
                out[key] = [round(float(x), 2) for x in np.sqrt(((a - a.mean(0)) ** 2).mean(0))]
        return out

    def _move_crop(self, pts, pose, low_tr, eye_tr, fx):
        ids = [i for eye in EYES.values() for i in eye["contour"]]
        full = np.array([_xy(eye_tr.invTransformPoint(low_tr.remapPointTo(eye_tr, dai.Point2f(*map(float, pts[i]))))) for i in ids])
        radius = IRIS_RADIUS * fx / pose.position[2]
        src_w, src_h = eye_tr.getSourceSize()
        rect = eye_crop_rect(full, radius, (src_w, src_h), MAX_EYE_CROP)
        if self.crop is not None and max(abs(a - b) for a, b in zip(rect, self.crop)) < 0.2 * radius:
            return
        cfg = dai.ImageManipConfig()
        cfg.addCrop(*rect)
        cfg.setFrameType(dai.ImgFrame.Type.GRAY8)
        self.crop_queue.send(cfg)
        self.crop = rect


class Recorder:
    """Writes one line of features per frame, tagged with what the person is looking at, while a recording runs.
    Recording starts after a short delay so there is time to look away from the button and at the target."""

    def __init__(self, path, delay=1.5):
        self.path, self.delay = path, delay
        self.label, self.start, self.until = None, 0.0, 0.0
        self.segment = 0
        self.counts = {}

    def begin(self, label, seconds):
        now = time.monotonic()
        self.label, self.start, self.until = label, now + self.delay, now + self.delay + seconds
        self.segment += 1

    def add(self, sample):
        now = time.monotonic()
        if self.label is None or now < self.start:
            return
        if now > self.until:
            self.label = None
            return
        # Frames with no face are kept too, marked lost, so the analysis can show how often the face was lost.
        row = {"t": round(time.time(), 3), "label": self.label, "segment": self.segment, **(sample or {"lost": True})}
        self.path.parent.mkdir(exist_ok=True)
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")
        if sample is not None:
            self.counts[self.label] = self.counts.get(self.label, 0) + 1

    def status(self):
        now = time.monotonic()
        state = None if self.label is None else ("waiting" if now < self.start else "recording")
        return {
            "state": state, "label": self.label,
            "remaining": round(max(0.0, (self.start if state == "waiting" else self.until) - now), 1) if state else 0,
            "counts": self.counts, "file": str(self.path.relative_to(HERE)),
        }


def pose_json(poses, gaze, eyes, eye_face):
    faces = []
    cm = lambda v: [round(float(x) * 100, 1) for x in v]
    unit = lambda v: [round(float(x), 3) for x in v]
    for i, pose in enumerate(poses):
        if pose is None:
            continue
        yaw, pitch, roll = pose.angles
        face = {
            "position_cm": cm(pose.position),
            "distance_cm": round(float(np.linalg.norm(pose.position)) * 100, 1),
            "yaw": round(yaw, 1), "pitch": round(pitch, 1), "roll": round(roll, 1),
            "axes": {"x": unit(pose.R[:, 0]), "y": unit(pose.R[:, 1]), "z": unit(pose.R[:, 2])},
            "depth_source": pose.depth_source,
        }
        if i == eye_face and gaze is not None:
            g_yaw, g_pitch = facing_angles(gaze.direction)
            face["gaze"] = {
                "direction": unit(gaze.direction),
                "yaw": round(g_yaw, 1), "pitch": round(g_pitch, 1),
                "eyes": {name: [round(a, 1) for a in angles] for name, angles in gaze.eyes.items()},
                "refined": eyes["refined"],
                "crop": eyes["crop"],
            }
        faces.append(face)
    return faces


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--faces", type=int, default=1, help="how many people to track (eye gaze follows the first)")
    ap.add_argument("--no-mirror", dest="mirror", action="store_false", help="show the views unmirrored")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", default="127.0.0.1", help="address the web server listens on")
    ap.add_argument("--on-demand", action="store_true",
                    help="keep the camera closed until POST /session {\"active\": true} opens it (the robot's mode)")
    ap.add_argument("--warm-camera", action="store_true",
                    help="on demand: keep the camera open; POST /session only starts and stops tracking")
    ap.add_argument("--open-timeout", type=float, default=15.0,
                    help="on demand: keep trying this long to open a camera another program is releasing")
    ap.add_argument("--fps", type=int, default=10, help=f"camera and tracking rate, at most {MAX_FPS} (CPU budget on the Jetson)")
    ap.add_argument("--device", default="", help="serial of the OAK-D to open (default: the first free one)")
    ap.add_argument("--field", default=str(FIELD_PATH), help="test field layout (tables, camera) for 'which table'")
    args = ap.parse_args()
    if not 1 <= args.fps <= MAX_FPS:
        print(f"--fps {args.fps} out of range; using {min(max(args.fps, 1), MAX_FPS)}", flush=True)
        args.fps = min(max(args.fps, 1), MAX_FPS)

    hub = Hub()
    page = (HERE / "page.html").read_text(encoding="utf-8").replace("{{MIRROR}}", "true" if args.mirror else "false")
    server = ThreadingHTTPServer((args.host, args.port), make_handler(hub, page.encode()))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(HERE / "models" / "face_landmarker.task")),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=args.faces,
    ))
    recorder = Recorder(HERE / "data" / time.strftime("%Y%m%d-%H%M%S.jsonl"))

    if not args.on_demand:
        hub.set_session("starting")
        run_session(args, hub, landmarker, recorder, None, lambda: True)
        return
    if args.warm_camera:
        run_warm(args, hub, landmarker, recorder)
        return
    print(f"waiting for POST /session on http://{args.host}:{args.port}", flush=True)
    while True:
        facing = hub.wait_for_session()
        deadline = time.monotonic() + args.open_timeout
        while hub.session_wanted:
            try:
                run_session(args, hub, landmarker, recorder, facing, lambda: hub.session_wanted)
                break
            except RuntimeError as problem:  # no free camera yet: the ROS driver may still be letting go of it
                if time.monotonic() > deadline:
                    print(f"cannot open the camera: {problem}", flush=True)
                    hub.set_session("error", str(problem))
                    hub.session_wanted = False
                    break
                time.sleep(0.5)
        if hub.session != "error":
            hub.set_session("idle")
        print("camera closed", flush=True)


def run_warm(args, hub, landmarker, recorder):
    """Keep the camera open; track only while a session is wanted."""
    print(f"camera kept open; tracking on POST /session at http://{args.host}:{args.port}", flush=True)
    while True:
        try:
            run_session(args, hub, landmarker, recorder, None, lambda: True, warm=True)
            problem = "the camera stopped"
        except RuntimeError as error:  # no camera, or it is in use
            problem = str(error)
        print(f"camera closed ({problem}); reopening in 2 s", flush=True)
        hub.set_session("error" if hub.session_wanted else "idle", problem, camera="closed")
        time.sleep(2.0)


def run_session(args, hub, landmarker, recorder, facing, active, warm=False):
    """Open the camera and track until active() turns false; closing the pipeline releases the camera.
    facing: which way the robot faces now (clockwise from 12 o'clock), or None for field.json's home facing.
    warm: keep the camera open and track only while a session is wanted; other frames are dropped."""
    smoothers = [PoseSmoother() for _ in range(args.faces)]
    ray_trail = deque(maxlen=20)
    fld = Field.load(args.field)
    if facing is not None:  # the robot says which way it faces as the session starts
        fld.set_facing(facing, "set")
    targets = TargetTracker(fld)
    selector = RaySelector(fld.classifier)
    face_count = 0
    persons = PersonTracker(fld)
    head_size = None

    # A pinned camera: with two OAK-Ds, "the first free one" is the other camera while this one is busy.
    with (dai.Pipeline(dai.Device(dai.DeviceInfo(args.device))) if args.device else dai.Pipeline()) as p:
        device_id = p.getDefaultDevice().getDeviceId()
        usb_speed = p.getDefaultDevice().getUsbSpeed().name
        queue, depth_queue, crop_queue, control_queue, imu_queue = build_pipeline(p, args.fps)
        sensor = next(f for f in p.getDefaultDevice().getConnectedCameraFeatures() if f.socket == dai.CameraBoardSocket.CAM_A)
        exposure = Exposure(control_queue, (sensor.width, sensor.height))
        heading = RobotHeading(fld) if imu_queue is not None else None
        calib = p.getDefaultDevice().readCalibration()
        K = np.array(calib.getCameraIntrinsics(dai.CameraBoardSocket.CAM_A, W, H))
        dist = np.zeros(5)
        estimator = HeadPoseEstimator(CANONICAL, K, dist)
        eye_tracker = EyeTracker(K, crop_queue, eye_pitch=None if fld.classifier.get("use_eye_pitch", False) else 0.0)
        p.start()
        tracking = not warm
        if warm:
            hub.set_session("idle", camera="open", device=device_id, usb_speed=usb_speed)
        else:
            hub.set_session("running")
        print(f"streaming on http://localhost:{args.port}", flush=True)

        last_ts, frame_dt, last_t, frame_count = 0, 1 / args.fps, time.monotonic(), 0
        host_ms = 0.0
        depth = None
        eye_panel = np.zeros((200, 640, 3), np.uint8)
        while p.isRunning() and active():
            group = queue.get()
            t_start = time.monotonic()
            rgb_msg, eye_msg = group["rgb"], group["eyes"]
            if heading is not None:
                for imu_msg in imu_queue.tryGetAll():
                    for pk in imu_msg.packets:
                        rv = pk.rotationVector
                        heading.update(rv.i, rv.j, rv.k, rv.real)
            with hub.cond:  # take the request atomically: a POST may arrive at any moment
                facing_request, hub.facing_request = hub.facing_request, None
            if facing_request is not None:
                if heading is not None:
                    heading.set(facing_request, "set")
                else:
                    fld.set_facing(facing_request, "set")
            depth_msg = depth_queue.tryGet()
            if warm and not hub.session_wanted:
                # Not tracking: drop the frame.
                if tracking:
                    tracking = False
                    hub.set_session("idle", camera="open", device=device_id, usb_speed=usb_speed)
                continue
            if warm and not tracking:
                # New session: reset the trackers.
                tracking = True
                smoothers = [PoseSmoother() for _ in range(args.faces)]
                ray_trail.clear()
                targets = TargetTracker(fld)
                selector = RaySelector(fld.classifier)
                persons = PersonTracker(fld)
                face_count, head_size, depth = 0, None, None
                eye_tracker.new_person()
                with hub.cond:
                    session_facing = hub.session_facing
                if session_facing is not None:
                    if heading is not None:
                        heading.set(session_facing, "set")
                    else:
                        fld.set_facing(session_facing, "set")
                last_t, frame_dt = time.monotonic(), 1 / args.fps
                hub.set_session("running")
            bgr = rgb_msg.getCvFrame()
            h, w = bgr.shape[:2]
            if depth_msg is not None:
                depth = depth_msg.getFrame()
                if depth.shape != (h, w):
                    depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)

            # VIDEO mode tracks faces between frames and needs strictly increasing timestamps.
            last_ts = max(last_ts + 1, int(time.monotonic() * 1000))
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            result = landmarker.detect_for_video(image, last_ts)
            faces = sorted(
                (np.array([(lm.x * w, lm.y * h) for lm in lms]) for lms in result.face_landmarks),
                key=lambda pts: pts[:, 0].mean(),
            )
            raw = [estimator.estimate(pts, depth) for pts in faces]
            # Smoothers go by left-to-right order; when a face appears or drops the order shifts and a smoother
            # would blend two people, so start them all afresh.
            if len(faces) != face_count:
                for smoother in smoothers:
                    smoother(None)
                face_count = len(faces)
            poses = [smoothers[i](pose) for i, pose in enumerate(raw)]
            for smoother in smoothers[len(faces):]:
                smoother(None)

            if hub.calibrate_requested:
                hub.calibrate_requested = False
                eye_tracker.calibration = []
            if hub.record_request:
                recorder.begin(*hub.record_request)
                hub.record_request = None
            gaze = sample = None
            eyes_info = {}
            # The person is found and followed by their stereo-measured position (PersonTracker): anyone standing
            # in person.region_cm, preferring whoever is already followed, then whoever is nearest the middle of the
            # view. Others, such as whoever runs the test off to the side, are ignored: when the person's own face
            # is lost (turned toward a side table) that counts as lost.
            now = time.monotonic()
            at = lambda pose: fld.point_to_field(pose.position)
            candidates = [i for i, pose in enumerate(raw) if pose is not None and persons.accepts(at(pose), now)
                          and len(faces[i]) > max(e["iris"] for e in EYES.values())]
            eye_face = min(candidates, key=lambda i: persons.rank(at(raw[i]), now), default=None)
            if eye_face is not None:
                # Far from where the person last was means someone else: drop what was learned from them.
                if persons.is_new(at(raw[eye_face])):
                    eye_tracker.new_person()
                    selector.eyes_on = False
                gaze, gray, overlay, refined, sample = eye_tracker.update(faces[eye_face], raw[eye_face], rgb_msg.getTransformation(), eye_msg)
                eye_panel = views.eyes_view(gray, overlay, args.mirror)
                eyes_info = {"refined": refined, "crop": list(eye_tracker.crop or [])}
            else:
                eye_tracker.lost()
            # Which region: eye gaze, or where the head points when the eyes can't be trusted (RaySelector).
            # Calibration removes a few degrees of bias but isn't required: region centres are 24+ degrees apart.
            head_face = eye_face if eye_face is not None else min(
                (i for i, pose in enumerate(poses) if pose is not None and persons.accepts(at(pose), now)),
                key=lambda i: persons.rank(at(poses[i]), now), default=None)
            # Where the person stands. With a face: stereo depth at the face. Without one: depth around where the
            # head last was, which still finds a head turned away toward a side table, or finds nobody there.
            present = None
            if head_face is not None:
                persons.update(now, at(poses[head_face]), "face" if poses[head_face].depth_source == "stereo" else "face-size")
                # The head's size in metres, to size the depth search box at any distance.
                head_size = (faces[head_face].max(0) - faces[head_face].min(0)) * poses[head_face].position[2] / K[0, 0]
            elif head_size is not None and depth is not None and persons.following(now):
                # Search where the person's head is now, projected from the field with the camera's current pose:
                # the robot may have turned since the face was lost, moving the head across the image.
                p_cam = fld.R.T @ (persons.pos - fld.camera_pos)
                if p_cam[2] > 0.2:
                    c = (K @ p_cam)[:2] / p_cam[2]
                    half = 0.65 * head_size * K[0, 0] / p_cam[2]
                    found, known = locate_in_depth(depth, (*(c - half), *(c + half)), float(p_cam[2]), K)
                    present = True if found is not None else (False if known else None)
                    if present:
                        persons.update(now, fld.point_to_field(found), "depth")
            if not persons.following(now):
                head_size = None
            eyes_on = selector.update(raw[eye_face].angles[0] if gaze is not None else 0.0, gaze.eyes if gaze is not None else None)
            person = ray = eye_point = None
            rays = {}
            if head_face is not None:
                pose = poses[head_face]
                origin, direction, source = (gaze.origin, gaze.direction, "gaze") if eyes_on else (pose.position, pose.forward, "head")
                target = targets.update(time.monotonic(), origin, direction, source)
                person = fld.point_to_field(pose.position)
                ray = np.array(target["direction"])
                eye_point = fld.point_to_field(origin)
                rays["head"] = fld.amplify_head(eye_point, fld.dir_to_field(pose.forward))
                if gaze is not None:
                    rays["gaze"] = fld.dir_to_field(gaze.direction)
                ray_trail.append(ray)
            else:
                target = targets.update(time.monotonic(), present=present)
                ray_trail.clear()
                person = persons.pos if persons.following(now) else None
            exposure.update(time.monotonic(), None if head_face is None else
                            face_sensor_rect(faces[head_face], rgb_msg.getTransformation(), eye_msg.getTransformation()))
            if sample is not None:
                sample["target"] = target.get("raw")
                sample["up_cam"] = None if fld._up is None else fld._up.round(4).tolist()
                sample["facing_deg"] = round(fld.facing_deg, 2)
                sample["calibrated"] = eye_tracker.calibrated
                sample["eye_offsets"] = {key: {name: model.offsets[name].round(3).tolist() for name in EYES}
                                         for key, model in (("eyes_fullres", eye_tracker.fullres), ("eyes_lowres", eye_tracker.lowres))}
            recorder.add(sample)

            # Average the interval, not its inverse: frames arrive in bursts, and averaging 1/dt overstates the rate.
            now = time.monotonic()
            frame_dt = 0.95 * frame_dt + 0.05 * (now - last_t)
            last_t = now
            frame_count += 1
            hub.publish({
                "camera": views.camera_view(bgr, faces, poses, K, dist, args.mirror, gaze),
                "eyes": eye_panel,
                "wall": views.angle_view(fld, target, eye_point if eye_point is not None else persons.eye(), rays, ray_trail),
                "top": views.top_view(poses, K, w, args.mirror, gaze),
                "field": views.field_view(fld, target, person, ray),
            }, {
                "session": "running",
                "time": round(time.time(), 3),  # unix seconds, to line frames up with speech
                "fps": round(1 / frame_dt, 1),
                "frame": frame_count,
                "device": device_id,
                "usb_speed": usb_speed,  # LOW/FULL/HIGH (USB 2)/SUPER (USB 3)/SUPER_PLUS
                "host_ms": round(host_ms, 1),
                "faces": pose_json(poses, gaze, eyes_info, eye_face),
                "target": target,
                "camera_tilt": {"pitch": round(fld.pitch_deg, 1), "roll": round(fld.roll_deg, 1), "source": fld.tilt_source,
                                # How far the tracked face is above the image centre, to aim the camera at it.
                                "face_above_center": None if head_face is None else round(float(np.degrees(np.arctan2(
                                    -poses[head_face].position[1], poses[head_face].position[2]))), 1)},
                "person_field_cm": None if person is None else [round(float(v) * 100, 1) for v in person],
                "person": persons.report(now),
                "robot": {"facing_deg": round(fld.facing_deg, 1), "home_facing_deg": fld.home_facing, "source": fld.facing_source,
                          "camera_cm": [round(float(v) * 100, 1) for v in fld.camera_pos]},
                "jitter_deg": eye_tracker.jitter(),
                "calibrated": eye_tracker.calibrated,
                "calibrating": None if eye_tracker.calibration is None else round(len(eye_tracker.calibration) / CALIBRATION_FRAMES, 2),
                "recording": recorder.status(),
            })
            host_ms = 0.9 * host_ms + 0.1 * (time.monotonic() - t_start) * 1000


if __name__ == "__main__":
    main()
