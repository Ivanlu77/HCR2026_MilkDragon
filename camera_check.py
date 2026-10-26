
import cv2
import sys

MAX_CAMERAS = 10


def find_cameras(max_cameras=MAX_CAMERAS):
    """Scan for available cameras."""
    available = []

    for index in range(max_cameras):
        cap = cv2.VideoCapture(index)

        if cap.isOpened():
            ret, frame = cap.read()

            if ret and frame is not None:
                available.append(index)

        cap.release()

    return available


def open_camera(index):
    """Open a camera by its index."""
    cap = cv2.VideoCapture(index)

    if not cap.isOpened():
        print(f"Failed to open camera {index}")
        cap.release()
        return None

    return cap


def main():
    print("Scanning for cameras...")
    cameras = find_cameras()

    if not cameras:
        print("No cameras found.")
        return

    print(f"Available cameras: {cameras}")

    current_pos = 0
    cap = open_camera(cameras[current_pos])

    if cap is None:
        return

    print("\nControls:")
    print("  N / Right Arrow : Next camera")
    print("  P / Left Arrow  : Previous camera")
    print("  R               : Rescan cameras")
    print("  Q / ESC         : Quit")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Failed to read frame.")
            break

        camera_index = cameras[current_pos]

        cv2.putText(
            frame,
            f"Camera: {camera_index} ({current_pos + 1}/{len(cameras)})",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )

        cv2.putText(
            frame,
            "N: Next | P: Previous | R: Rescan | Q: Quit",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )

        try:
            cv2.imshow("OpenCV Camera Switcher", frame)
            key = cv2.waitKeyEx(1)
        except cv2.error as exc:
            # Headless OpenCV builds (often installed via opencv-python-headless)
            # can capture frames but do not implement GUI windows.
            message = str(exc).lower()
            if "function is not implemented" in message or "highgui" in message:
                print(
                    "\nCamera capture works, but this OpenCV installation has no GUI "
                    "support, so a live preview cannot be shown.\n"
                    "Install a GUI-enabled OpenCV build (opencv-python) and ensure "
                    "GTK/display support is available, or use test/test_cameras.py "
                    "for a terminal-only camera check."
                )
                cap.release()
                return
            raise

        if key in (ord("q"), ord("Q"), 27):
            break

        elif key in (ord("n"), ord("N"), 2555904, 65363):
            current_pos = (current_pos + 1) % len(cameras)

            cap.release()
            cap = open_camera(cameras[current_pos])

            if cap is None:
                break

            print(f"Switched to camera {cameras[current_pos]}")

        elif key in (ord("p"), ord("P"), 2424832, 65361):
            current_pos = (current_pos - 1) % len(cameras)

            cap.release()
            cap = open_camera(cameras[current_pos])

            if cap is None:
                break

            print(f"Switched to camera {cameras[current_pos]}")

        elif key in (ord("r"), ord("R")):
            print("Rescanning cameras...")

            cap.release()
            cameras = find_cameras()

            if not cameras:
                print("No cameras found.")
                break

            current_pos = 0
            cap = open_camera(cameras[current_pos])

            if cap is None:
                break

            print(f"Available cameras: {cameras}")

    cap.release()
    try:
        cv2.destroyAllWindows()
    except cv2.error:
        # No GUI backend is available to destroy windows.
        pass


if __name__ == "__main__":
    main()
