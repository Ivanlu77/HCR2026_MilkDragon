#!/usr/bin/env python3
"""Preview the Sonix USB camera. Run with: lerobot/.venv/bin/python test/open_sonix_camera.py"""

import cv2


CAMERA_PATH = "/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._USB_Camera_SN0003-video-index0"


def main() -> int:
    camera = cv2.VideoCapture(CAMERA_PATH, cv2.CAP_V4L2)
    if not camera.isOpened():
        print(f"Could not open Sonix camera at {CAMERA_PATH}")
        return 1

    try:
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                print("Sonix camera stopped returning frames")
                return 1

            cv2.imshow("Sonix USB Camera (press q or Esc to close)", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                return 0
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
