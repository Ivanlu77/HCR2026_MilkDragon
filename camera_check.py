
import cv2
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import glob
import re


class CameraViewer:
    def __init__(self, root):
        self.root = root
        self.root.title("OpenCV Camera Viewer")
        self.root.geometry("960x720")

        self.cap = None
        self.current_camera = None
        self.running = True

        # Camera selection menu
        toolbar = ttk.Frame(root, padding=10)
        toolbar.pack(fill=tk.X)

        ttk.Label(toolbar, text="Camera:").pack(side=tk.LEFT, padx=5)

        self.camera_var = tk.StringVar()
        self.camera_menu = ttk.Combobox(
            toolbar,
            textvariable=self.camera_var,
            state="readonly",
            width=25
        )
        self.camera_menu.pack(side=tk.LEFT, padx=5)
        self.camera_menu.bind(
            "<<ComboboxSelected>>",
            self.on_camera_selected
        )

        ttk.Button(
            toolbar,
            text="Refresh Cameras",
            command=self.refresh_cameras
        ).pack(side=tk.LEFT, padx=10)

        self.status = ttk.Label(toolbar, text="Ready")
        self.status.pack(side=tk.RIGHT, padx=10)

        # Video display
        self.video_label = ttk.Label(root)
        self.video_label.pack(
            fill=tk.BOTH,
            expand=True,
            padx=10,
            pady=10
        )

        self.refresh_cameras()
        self.update_frame()

        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def detect_cameras(self):
        """Find working Linux V4L2 camera devices."""
        devices = glob.glob("/dev/video*")
        cameras = []

        for device in sorted(
            devices,
            key=lambda x: int(re.search(r"\d+$", x).group())
        ):
            index = int(re.search(r"\d+$", device).group())

            cap = cv2.VideoCapture(index, cv2.CAP_V4L2)

            if cap.isOpened():
                success, frame = cap.read()

                if success and frame is not None:
                    cameras.append(index)

            cap.release()

        return cameras

    def refresh_cameras(self):
        cameras = self.detect_cameras()

        self.camera_menu["values"] = [
            f"Camera {i} (/dev/video{i})"
            for i in cameras
        ]

        if not cameras:
            self.camera_var.set("")
            self.status.config(text="No cameras detected")
            self.stop_camera()
            return

        # Preserve current camera when possible
        selected = (
            self.current_camera
            if self.current_camera in cameras
            else cameras[0]
        )

        self.camera_menu.current(cameras.index(selected))

        if self.current_camera != selected:
            self.switch_camera(selected)

    def on_camera_selected(self, event=None):
        selection = self.camera_var.get()
        match = re.search(r"/dev/video(\d+)", selection)

        if match:
            self.switch_camera(int(match.group(1)))

    def stop_camera(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

        self.current_camera = None
        self.video_label.config(image="")
        self.video_label.image = None

    def switch_camera(self, index):
        self.stop_camera()

        self.cap = cv2.VideoCapture(index, cv2.CAP_V4L2)

        if not self.cap.isOpened():
            self.status.config(text=f"Cannot open camera {index}")
            self.cap.release()
            self.cap = None
            return

        self.current_camera = index
        self.status.config(text=f"Using /dev/video{index}")

    def update_frame(self):
        if not self.running:
            return

        if self.cap is not None and self.cap.isOpened():
            ret, frame = self.cap.read()

            if ret:
                frame = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB
                )

                # Resize to fit window while keeping aspect ratio
                width = max(self.video_label.winfo_width(), 1)
                height = max(self.video_label.winfo_height(), 1)

                if width > 1 and height > 1:
                    h, w = frame.shape[:2]
                    scale = min(width / w, height / h)
                    frame = cv2.resize(
                        frame,
                        (max(1, int(w * scale)),
                         max(1, int(h * scale)))
                    )

                image = Image.fromarray(frame)
                photo = ImageTk.PhotoImage(image)

                self.video_label.config(image=photo)
                self.video_label.image = photo
            else:
                self.status.config(text="Failed to read frame")

        self.root.after(30, self.update_frame)

    def close(self):
        self.running = False
        self.stop_camera()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = CameraViewer(root)
    root.mainloop()
