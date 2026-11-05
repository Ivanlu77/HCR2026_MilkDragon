"""Real-time head pose and eye gaze with an OAK-D: where a head is, which way it points, and where the eyes look.
Open http://localhost:8080.

    python gaze.py [--faces N] [--no-mirror] [--port 8080]

Head pose comes from a 640x360 stream plus stereo depth. Eye gaze (first face only) comes from a crop around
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
from eyes import EYES, IRIS_RADIUS, EyeModel, eye_crop_rect, refine_iris
from head_pose import HeadPoseEstimator, PoseSmoother, facing_angles, intersect_plane

HERE = Path(__file__).parent
CANONICAL = HERE / "models" / "canonical_face_model.obj"
W, H = 640, 360
CAMERA_PLANE = (np.zeros(3), np.array([0.0, 0.0, 1.0]))
PANELS = ["camera", "eyes", "wall", "top"]
MAX_EYE_CROP = (1600, 640)
CALIBRATION_FRAMES = 30


class Hub:
    """Latest JPEG per panel plus the latest pose JSON, shared with the HTTP threads."""

    def __init__(self):
        self.frames = dict.fromkeys(PANELS)
        self.pose = b"{}"
        self.cond = threading.Condition()
        self.calibrate_requested = False
        self.record_request = None  # (label, seconds)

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
            self.send_error(404)

        def do_GET(self):
            if self.path == "/pose":
                with hub.cond:
                    return self.reply(hub.pose, "application/json")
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
    Returns the RGB+eyes queue, the depth queue, and the queue that moves the eye crop."""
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
    return (
        sync.out.createOutputQueue(maxSize=2, blocking=False),
        stereo.depth.createOutputQueue(maxSize=1, blocking=False),
        manip.inputConfig.createInputQueue(),
    )


def _xy(p):
    return np.array([p.x, p.y])


class EyeTracker:
    """Moves the full-resolution crop to follow the eyes, finds the irises in it, and turns them into a gaze ray.

    Two eye models run side by side on the same frames, one fed MediaPipe's iris landmark from the 640x360 image and
    one the iris refined at full resolution, so their jitter can be compared directly.
    """

    def __init__(self, K, crop_queue):
        self.K = K
        self.crop_queue = crop_queue
        self.crop = None
        self.fullres = EyeModel(CANONICAL, K)
        self.lowres = EyeModel(CANONICAL, K)
        self.history = {key: deque(maxlen=30) for key in ("head", "eyes_lowres", "eyes_fullres")}
        self.calibration = None  # list of samples while calibrating
        self.calibrated = False
        self.smooth = None

    def update(self, pts, pose, low_tr, eye_msg):
        """pts: MediaPipe landmarks (px, 640x360 image); pose: unsmoothed head pose for this frame."""
        eye_tr = eye_msg.getTransformation()
        gray = eye_msg.getCvFrame()
        ch, cw = gray.shape[:2]
        to_crop = lambda p: _xy(low_tr.remapPointTo(eye_tr, dai.Point2f(float(p[0]), float(p[1]))))
        to_low = lambda p: _xy(eye_tr.remapPointTo(low_tr, dai.Point2f(float(p[0]), float(p[1]))))
        fx = eye_tr.getIntrinsicMatrix()[0][0]

        lowres, fullres, overlay = {}, {}, {}
        for name, eye in EYES.items():
            iris_low = pts[eye["iris"]]
            lowres[name] = iris_low
            contour = np.array([to_crop(pts[i]) for i in eye["contour"]])
            guess = to_crop(iris_low)
            E = self.fullres.eyeball_center(pose, name)
            radius = IRIS_RADIUS * fx / E[2]
            found = None
            if radius * 1.5 < guess[0] < cw - radius * 1.5 and radius < guess[1] < ch - radius:
                found = refine_iris(gray, guess, radius, contour)
            # An eye whose iris wasn't found at full resolution falls back to MediaPipe's landmark.
            fullres[name] = to_low(found[0]) if found else iris_low
            e = self.K @ E
            overlay[name] = dict(contour=contour, guess=guess, found=found, eyeball=to_crop(e[:2] / e[2]))

        self._move_crop(pts, pose, low_tr, eye_tr, fx)

        gaze = self.fullres.gaze(pose, fullres)
        gaze_low = self.lowres.gaze(pose, lowres)
        for key, d in (("head", pose.forward), ("eyes_lowres", gaze_low.direction), ("eyes_fullres", gaze.direction)):
            self.history[key].append(d)

        if self.calibration is not None:
            self.calibration.append((self.fullres.calibration_error(pose, fullres), self.lowres.calibration_error(pose, lowres)))
            if len(self.calibration) >= CALIBRATION_FRAMES:
                self.fullres.calibrate([s[0] for s in self.calibration])
                self.lowres.calibrate([s[1] for s in self.calibration])
                self.calibration, self.calibrated = None, True
                gaze = self.fullres.gaze(pose, fullres)

        if self.smooth is None:
            self.smooth = gaze
        else:
            a = 0.35
            d = (1 - a) * self.smooth.direction + a * gaze.direction
            gaze.origin = (1 - a) * self.smooth.origin + a * gaze.origin
            gaze.direction = d / np.linalg.norm(d)
            self.smooth = gaze
        refined = {name: overlay[name]["found"] is not None for name in EYES}
        # Everything needed to redo calibration or train a classifier offline; eye angles are uncalibrated.
        sample = {
            "head_R": pose.R.round(5).tolist(),
            "head_pos": pose.position.round(4).tolist(),
            "scale": round(float(pose.scale), 4),
            "eyes_fullres": {name: self.fullres.raw_angles(pose, name, px).round(3).tolist() for name, px in fullres.items()},
            "eyes_lowres": {name: self.lowres.raw_angles(pose, name, px).round(3).tolist() for name, px in lowres.items()},
            "refined": refined,
        }
        return gaze, gray, overlay, refined, sample

    def lost(self):
        self.smooth = None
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
        if sample is None:
            return
        self.path.parent.mkdir(exist_ok=True)
        with open(self.path, "a") as f:
            f.write(json.dumps({"t": round(time.time(), 3), "label": self.label, "segment": self.segment, **sample}) + "\n")
        self.counts[self.label] = self.counts.get(self.label, 0) + 1

    def status(self):
        now = time.monotonic()
        state = None if self.label is None else ("waiting" if now < self.start else "recording")
        return {
            "state": state, "label": self.label,
            "remaining": round(max(0.0, (self.start if state == "waiting" else self.until) - now), 1) if state else 0,
            "counts": self.counts, "file": str(self.path.relative_to(HERE)),
        }


def pose_json(poses, hits, gaze, gaze_hit, eyes, eye_face):
    faces = []
    cm = lambda v: [round(float(x) * 100, 1) for x in v]
    unit = lambda v: [round(float(x), 3) for x in v]
    for i, (pose, hit) in enumerate(zip(poses, hits)):
        if pose is None:
            continue
        yaw, pitch, roll = pose.angles
        face = {
            "position_cm": cm(pose.position),
            "distance_cm": round(float(np.linalg.norm(pose.position)) * 100, 1),
            "yaw": round(yaw, 1), "pitch": round(pitch, 1), "roll": round(roll, 1),
            "axes": {"x": unit(pose.R[:, 0]), "y": unit(pose.R[:, 1]), "z": unit(pose.R[:, 2])},
            "hit_cm": cm(hit[:2]) if hit is not None else None,
            "depth_source": pose.depth_source,
        }
        if i == eye_face and gaze is not None:
            g_yaw, g_pitch = facing_angles(gaze.direction)
            face["gaze"] = {
                "direction": unit(gaze.direction),
                "yaw": round(g_yaw, 1), "pitch": round(g_pitch, 1),
                "hit_cm": cm(gaze_hit[:2]) if gaze_hit is not None else None,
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
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()

    hub = Hub()
    page = (HERE / "page.html").read_text(encoding="utf-8").replace("{{MIRROR}}", "true" if args.mirror else "false")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(hub, page.encode()))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(HERE / "models" / "face_landmarker.task")),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=args.faces,
    ))
    smoothers = [PoseSmoother() for _ in range(args.faces)]
    trails = [deque(maxlen=30) for _ in range(args.faces)]
    gaze_trail = deque(maxlen=30)
    recorder = Recorder(HERE / "data" / time.strftime("%Y%m%d-%H%M%S.jsonl"))

    with dai.Pipeline() as p:
        queue, depth_queue, crop_queue = build_pipeline(p, args.fps)
        calib = p.getDefaultDevice().readCalibration()
        K = np.array(calib.getCameraIntrinsics(dai.CameraBoardSocket.CAM_A, W, H))
        dist = np.zeros(5)
        estimator = HeadPoseEstimator(CANONICAL, K, dist)
        eye_tracker = EyeTracker(K, crop_queue)
        p.start()
        print(f"streaming on http://localhost:{args.port}", flush=True)

        last_ts, frame_dt, last_t, frame_count = 0, 1 / args.fps, time.monotonic(), 0
        host_ms = 0.0
        depth = None
        eye_panel = np.zeros((200, 640, 3), np.uint8)
        while p.isRunning():
            group = queue.get()
            t_start = time.monotonic()
            rgb_msg, eye_msg = group["rgb"], group["eyes"]
            bgr = rgb_msg.getCvFrame()
            h, w = bgr.shape[:2]
            depth_msg = depth_queue.tryGet()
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
            poses = [smoothers[i](pose) for i, pose in enumerate(raw)]
            for smoother in smoothers[len(faces):]:
                smoother(None)
            hits = [intersect_plane(pose.position, pose.forward, *CAMERA_PLANE) if pose else None for pose in poses]
            for i, trail in enumerate(trails):
                if i < len(hits) and hits[i] is not None:
                    trail.append(hits[i])
                else:
                    trail.clear()

            if hub.calibrate_requested:
                hub.calibrate_requested = False
                eye_tracker.calibration = []
            if hub.record_request:
                recorder.begin(*hub.record_request)
                hub.record_request = None
            gaze = gaze_hit = sample = None
            eyes_info = {}
            # Eye gaze follows the biggest face in the image, normally the one nearest the camera.
            candidates = [i for i, pose in enumerate(raw) if pose is not None and len(faces[i]) > max(e["iris"] for e in EYES.values())]
            eye_face = max(candidates, key=lambda i: np.ptp(faces[i][:, 0]), default=None)
            if eye_face is not None:
                gaze, gray, overlay, refined, sample = eye_tracker.update(faces[eye_face], raw[eye_face], rgb_msg.getTransformation(), eye_msg)
                gaze_hit = intersect_plane(gaze.origin, gaze.direction, *CAMERA_PLANE)
                eye_panel = views.eyes_view(gray, overlay, args.mirror)
                eyes_info = {"refined": refined, "crop": list(eye_tracker.crop or [])}
            else:
                eye_tracker.lost()
            if gaze_hit is not None:
                gaze_trail.append(gaze_hit)
            else:
                gaze_trail.clear()
            recorder.add(sample)

            # Average the interval, not its inverse: frames arrive in bursts, and averaging 1/dt overstates the rate.
            now = time.monotonic()
            frame_dt = 0.95 * frame_dt + 0.05 * (now - last_t)
            last_t = now
            frame_count += 1
            hub.publish({
                "camera": views.camera_view(bgr, faces, poses, K, dist, args.mirror, gaze),
                "eyes": eye_panel,
                "wall": views.wall_view(poses, hits, trails, args.mirror, gaze_hit, gaze_trail),
                "top": views.top_view(poses, K, w, args.mirror, gaze),
            }, {
                "fps": round(1 / frame_dt, 1),
                "frame": frame_count,
                "host_ms": round(host_ms, 1),
                "faces": pose_json(poses, hits, gaze, gaze_hit, eyes_info, eye_face),
                "jitter_deg": eye_tracker.jitter(),
                "calibrated": eye_tracker.calibrated,
                "calibrating": None if eye_tracker.calibration is None else round(len(eye_tracker.calibration) / CALIBRATION_FRAMES, 2),
                "recording": recorder.status(),
            })
            host_ms = 0.9 * host_ms + 0.1 * (time.monotonic() - t_start) * 1000


if __name__ == "__main__":
    main()
