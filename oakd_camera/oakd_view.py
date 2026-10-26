#!/usr/bin/env python3
"""Read the OAK-D stereo camera: left / right mono, RGB, and stereo depth.

Works on Windows, macOS and Linux (needs: pip install -r requirements.txt).

    python oakd_view.py                 # live windows; q quits, s saves a snapshot
    python oakd_view.py --no-rgb        # stereo pair + depth only
    python oakd_view.py --snapshot out  # grab one set of frames into out/ and exit

Depth is computed on the camera from the left/right pair; the windows show it
colourised, and the depth (mm) at the image centre is printed on it.
"""
import argparse
import os
import time

import cv2
import depthai as dai
import numpy as np

SNAP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "snapshots")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="640x400", help="mono/depth resolution (OV9282 is 1280x800 native)")
    ap.add_argument("--rgb-size", default="640x480")
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--no-rgb", action="store_true")
    ap.add_argument("--no-depth", action="store_true")
    ap.add_argument("--snapshot", metavar="DIR", help="save one set of frames to DIR and exit")
    args = ap.parse_args()
    mono_size = tuple(int(v) for v in args.size.split("x"))
    rgb_size = tuple(int(v) for v in args.rgb_size.split("x"))

    if not dai.Device.getAllAvailableDevices():
        raise SystemExit("No OAK device found. Check the USB cable (use a USB 3 port/cable) "
                         "and that no other program is using the camera.")

    with dai.Pipeline() as pipeline:
        left = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
        right = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
        left_out = left.requestOutput(mono_size, type=dai.ImgFrame.Type.GRAY8, fps=args.fps)
        right_out = right.requestOutput(mono_size, type=dai.ImgFrame.Type.GRAY8, fps=args.fps)

        queues = {"left": left_out.createOutputQueue(maxSize=4, blocking=False),
                  "right": right_out.createOutputQueue(maxSize=4, blocking=False)}

        if not args.no_rgb:
            rgb = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
            rgb_out = rgb.requestOutput(rgb_size, type=dai.ImgFrame.Type.BGR888i, fps=args.fps)
            queues["rgb"] = rgb_out.createOutputQueue(maxSize=4, blocking=False)

        stereo = None
        if not args.no_depth:
            stereo = pipeline.create(dai.node.StereoDepth)
            stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.DEFAULT)
            stereo.setLeftRightCheck(True)
            stereo.setSubpixel(False)
            # the DEFAULT preset decimates by 2; keep depth at the mono resolution
            stereo.initialConfig.postProcessing.decimationFilter.decimationFactor = 1
            left_out.link(stereo.left)
            right_out.link(stereo.right)
            queues["depth"] = stereo.depth.createOutputQueue(maxSize=4, blocking=False)

        pipeline.start()
        device = pipeline.getDefaultDevice()
        print(f"{device.getDeviceName()}  id={device.getDeviceId()}  usb={device.getUsbSpeed().name}")
        print("streams:", ", ".join(queues))

        latest, t_fps, n = {}, time.time(), 0
        t_start = time.time()
        while pipeline.isRunning():
            for name, q in queues.items():
                msg = q.tryGet()
                if msg is not None:
                    latest[name] = msg.getFrame() if name == "depth" else msg.getCvFrame()
            if "left" not in latest:
                time.sleep(0.002)
                continue

            if args.snapshot:
                # give auto-exposure a moment to settle before saving
                if len(latest) < len(queues) or time.time() - t_start < 2.0:
                    continue
                save(latest, args.snapshot)
                break

            for name, img in latest.items():
                cv2.imshow(f"OAK-D {name}", colorize(img) if name == "depth" else img)
            n += 1
            if time.time() - t_fps > 2:
                print(f"\r{n / (time.time() - t_fps):5.1f} fps", end="", flush=True)
                t_fps, n = time.time(), 0

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                save(latest, SNAP_DIR)
        cv2.destroyAllWindows()


def colorize(depth_mm, max_mm=2000):
    """uint16 depth (mm) -> colour image, near = warm, invalid (0) = black."""
    d = np.clip(depth_mm, 0, max_mm).astype(np.float32) / max_mm
    img = cv2.applyColorMap((255 - d * 255).astype(np.uint8), cv2.COLORMAP_JET)
    img[depth_mm == 0] = 0
    h, w = depth_mm.shape
    c = int(depth_mm[h // 2, w // 2])
    cv2.drawMarker(img, (w // 2, h // 2), (255, 255, 255), cv2.MARKER_CROSS, 16, 2)
    cv2.putText(img, f"{c} mm" if c else "--", (w // 2 + 10, h // 2 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return img


def save(frames, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for name, img in frames.items():
        if name == "depth":
            cv2.imwrite(os.path.join(out_dir, f"{stamp}_depth_raw.png"), img)  # uint16, mm
            img = colorize(img)
        cv2.imwrite(os.path.join(out_dir, f"{stamp}_{name}.png"), img)
    print(f"\nsaved {', '.join(frames)} -> {out_dir}/{stamp}_*.png")


if __name__ == "__main__":
    try:
        main()
    except dai.MessageQueue.QueueException:
        cv2.destroyAllWindows()
        raise SystemExit("\nOAK-D disconnected. Usually power: plug in the camera's own 5V adapter, "
                         "or connect it directly to the computer with a USB 3 cable instead of via a hub.")
