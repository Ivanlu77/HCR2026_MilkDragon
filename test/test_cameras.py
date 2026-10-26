#!/usr/bin/env python3
"""Check that two cameras can be opened and can each return a frame.

Run with: python test/test_cameras.py
Optionally pass camera indexes, for example: python test/test_cameras.py 0 2
"""

import sys

import cv2


def check_camera(index: int) -> bool:
    """Return True if the camera opens and produces a non-empty frame."""
    camera = cv2.VideoCapture(index)
    try:
        if not camera.isOpened():
            print(f"Camera {index}: could not open")
            return False

        ok, frame = camera.read()
        if not ok or frame is None or frame.size == 0:
            print(f"Camera {index}: opened, but did not return a frame")
            return False

        height, width = frame.shape[:2]
        print(f"Camera {index}: OK ({width}x{height})")
        return True
    finally:
        camera.release()


def main() -> int:
    indexes = [int(value) for value in sys.argv[1:]] if len(sys.argv) > 1 else range(10)
    working = [index for index in indexes if check_camera(index)]

    if len(working) >= 2:
        print(f"PASS: found {len(working)} working cameras: {working}")
        return 0

    print(f"FAIL: found {len(working)} working camera(s); need at least 2")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
