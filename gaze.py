"""Real-time head pose with an OAK-D: where each head is and which way it points. Open http://localhost:8080.

    python gaze.py [--faces N] [--no-mirror] [--port 8080]

Head pose comes from a 640x360 stream plus stereo depth aligned to it.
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
from head_pose import HeadPoseEstimator, PoseSmoother, intersect_plane

HERE = Path(__file__).parent
CANONICAL = HERE / "models" / "canonical_face_model.obj"
W, H = 640, 360
CAMERA_PLANE = (np.zeros(3), np.array([0.0, 0.0, 1.0]))
PANELS = ["camera", "wall", "top"]


class Hub:
    """Latest JPEG per panel plus the latest pose JSON, shared with the HTTP threads."""

    def __init__(self):
        self.frames = dict.fromkeys(PANELS)
        self.pose = b"{}"
        self.cond = threading.Condition()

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
    """RGB and stereo depth aligned to it, paired by timestamp."""
    rgb = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
    left = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
    right = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
    stereo = p.create(dai.node.StereoDepth)
    stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.FACE)
    left.requestOutput((640, 400), fps=fps).link(stereo.left)
    right.requestOutput((640, 400), fps=fps).link(stereo.right)

    # Undistorted on the camera so depth lines up with it exactly and the pinhole intrinsics apply as-is.
    rgb_out = rgb.requestOutput((W, H), fps=fps, enableUndistortion=True)
    rgb_out.link(stereo.inputAlignTo)
    sync = p.create(dai.node.Sync)
    sync.setSyncThreshold(datetime.timedelta(milliseconds=25))
    rgb_out.link(sync.inputs["rgb"])
    stereo.depth.link(sync.inputs["depth"])
    return sync.out.createOutputQueue(maxSize=2, blocking=False)


def pose_json(poses, hits):
    faces = []
    cm = lambda v: [round(float(x) * 100, 1) for x in v]
    unit = lambda v: [round(float(x), 3) for x in v]
    for pose, hit in zip(poses, hits):
        if pose is None:
            continue
        yaw, pitch, roll = pose.angles
        faces.append({
            "position_cm": cm(pose.position),
            "distance_cm": round(float(np.linalg.norm(pose.position)) * 100, 1),
            "yaw": round(yaw, 1), "pitch": round(pitch, 1), "roll": round(roll, 1),
            "axes": {"x": unit(pose.R[:, 0]), "y": unit(pose.R[:, 1]), "z": unit(pose.R[:, 2])},
            "hit_cm": cm(hit[:2]) if hit is not None else None,
            "depth_source": pose.depth_source,
        })
    return faces


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--faces", type=int, default=1, help="how many people to track")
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

    with dai.Pipeline() as p:
        queue = build_pipeline(p, args.fps)
        calib = p.getDefaultDevice().readCalibration()
        K = np.array(calib.getCameraIntrinsics(dai.CameraBoardSocket.CAM_A, W, H))
        dist = np.zeros(5)
        estimator = HeadPoseEstimator(CANONICAL, K, dist)
        p.start()
        print(f"streaming on http://localhost:{args.port}", flush=True)

        last_ts, frame_dt, last_t, frame_count = 0, 1 / args.fps, time.monotonic(), 0
        host_ms = 0.0
        while p.isRunning():
            group = queue.get()
            t_start = time.monotonic()
            bgr = group["rgb"].getCvFrame()
            depth = group["depth"].getFrame()
            h, w = bgr.shape[:2]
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
            poses = [smoothers[i](estimator.estimate(pts, depth)) for i, pts in enumerate(faces)]
            for smoother in smoothers[len(faces):]:
                smoother(None)
            hits = [intersect_plane(pose.position, pose.forward, *CAMERA_PLANE) if pose else None for pose in poses]
            for i, trail in enumerate(trails):
                if i < len(hits) and hits[i] is not None:
                    trail.append(hits[i])
                else:
                    trail.clear()

            # Average the interval, not its inverse: frames arrive in bursts, and averaging 1/dt overstates the rate.
            now = time.monotonic()
            frame_dt = 0.95 * frame_dt + 0.05 * (now - last_t)
            last_t = now
            frame_count += 1
            hub.publish({
                "camera": views.camera_view(bgr, faces, poses, K, dist, args.mirror),
                "wall": views.wall_view(poses, hits, trails, args.mirror),
                "top": views.top_view(poses, K, w, args.mirror),
            }, {
                "fps": round(1 / frame_dt, 1),
                "frame": frame_count,
                "host_ms": round(host_ms, 1),
                "faces": pose_json(poses, hits),
            })
            host_ms = 0.9 * host_ms + 0.1 * (time.monotonic() - t_start) * 1000


if __name__ == "__main__":
    main()
