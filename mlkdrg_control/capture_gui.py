"""Head-camera training photo collector with hold-to-drive desktop controls."""

import argparse
import math
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

from mlkdrg_control.console_camera import photo_object, to_bgr


class PhotoSession:
    """Save original frames without accepting stale or repeated samples."""

    def __init__(self):
        self.last_sample = None

    def save(self, root, name, frame, sample, received, now=None):
        import cv2
        now = time.monotonic() if now is None else now
        if now - received > 2.0:
            raise ValueError('图像已过期，请检查相机连接')
        if sample == self.last_sample:
            raise ValueError('等待新的相机画面，当前帧已经保存过')
        folder = Path(root).expanduser().resolve() / photo_object(name)
        folder.mkdir(parents=True, exist_ok=True)
        ok, encoded = cv2.imencode(
            '.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise ValueError('图像编码失败')
        stem = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        path = folder / f'{stem}_{uuid.uuid4().hex[:8]}.jpg'
        output = path.open('xb')
        try:
            with output:
                output.write(encoded.tobytes())
        except OSError:
            path.unlink(missing_ok=True)
            raise
        self.last_sample = sample
        return path


class DriveCommand:
    """Expire movement if the GUI stops refreshing its heartbeat."""

    def __init__(self):
        self.enabled = False
        self.direction = (0.0, 0.0, 0.0)
        self.deadline = 0.0

    def velocity(self, now):
        if not self.enabled or now > self.deadline:
            return (0.0, 0.0, 0.0)
        return self.direction


class CaptureBridge:
    """Keep ROS receiving and the drive watchdog independent of GUI I/O."""

    def __init__(self, topic):
        import rclpy
        from geometry_msgs.msg import Twist
        from rclpy.qos import (
            DurabilityPolicy, QoSProfile, ReliabilityPolicy,
            qos_profile_sensor_data,
        )
        from sensor_msgs.msg import CompressedImage, Image
        from std_msgs.msg import Bool, Empty

        self.node = rclpy.create_node('training_capture_gui')
        self.lock = threading.Lock()
        self.latest = None
        self.sequence = 0
        self.error = ''
        self.safety_active = False
        self.drive = DriveCommand()
        self.Twist, self.Bool, self.Empty = Twist, Bool, Empty
        self.velocity_pub = self.node.create_publisher(
            Twist, '/cmd_vel_teleop', 1)
        self.stop_pub = self.node.create_publisher(Empty, '/stop', 1)
        self.estop_pub = self.node.create_publisher(Bool, '/estop', 1)
        qos = QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.node.create_subscription(
            Bool, '/safety/stop_active', self.on_safety, qos)
        compressed = topic.rstrip('/').endswith('/compressed')
        self.node.create_subscription(
            CompressedImage if compressed else Image, topic,
            self.on_image, qos_profile_sensor_data)
        self.node.create_timer(0.05, self.tick_drive)
        self.thread = threading.Thread(target=self.spin, daemon=True)
        self.thread.start()

    def spin(self):
        from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
        executor = SingleThreadedExecutor()
        executor.add_node(self.node)
        try:
            executor.spin()
        except ExternalShutdownException:
            pass
        except Exception as exc:
            self.error = f'ROS 已停止：{exc}'
        finally:
            executor.shutdown()

    def on_image(self, message):
        with self.lock:
            self.sequence += 1
            self.latest = (self.sequence, time.monotonic(), message)

    def on_safety(self, message):
        with self.lock:
            self.safety_active = message.data
            if message.data:
                self.drive.direction = (0.0, 0.0, 0.0)
                self.drive.deadline = 0.0

    def tick_drive(self):
        with self.lock:
            enabled = self.drive.enabled
            velocity = self.drive.velocity(time.monotonic())
            if self.safety_active:
                velocity = (0.0, 0.0, 0.0)
            if enabled:
                self.publish_velocity(velocity)

    def publish_velocity(self, velocity):
        msg = self.Twist()
        msg.linear.x, msg.linear.y, msg.angular.z = velocity
        self.velocity_pub.publish(msg)

    def command(self, enabled, velocity):
        with self.lock:
            was_enabled = self.drive.enabled
            self.drive.enabled = enabled
            self.drive.direction = velocity
            self.drive.deadline = time.monotonic() + 0.3
        if was_enabled and not enabled:
            import rclpy
            if rclpy.ok():
                self.publish_velocity((0.0, 0.0, 0.0))


class CaptureWindow:
    """Chinese desktop GUI; only the preview is resized."""

    def __init__(self, root, bridge, options):
        import tkinter as tk
        from tkinter import ttk

        self.tk, self.ttk = tk, ttk
        self.root, self.bridge = root, bridge
        self.session = PhotoSession()
        self.frame = self.sample = self.received = None
        self.seen = None
        self.batch = None
        self.saved = 0
        self.direction = (0, 0, 0)
        self.root.title('Head 相机 · YOLO 数据采集')
        self.root.geometry('1060x820')
        self.root.minsize(850, 720)
        self.folder = tk.StringVar(value=options.root)
        self.name = tk.StringVar(value=options.object)
        self.interval = tk.StringVar(value='1.0')
        self.count = tk.StringVar(value='100')
        self.enabled = tk.BooleanVar(value=False)
        self.speed = tk.DoubleVar(value=0.10)
        self.turn = tk.DoubleVar(value=0.35)
        self.status = tk.StringVar(value='等待相机图像…')
        self.info = tk.StringVar()
        self.progress = tk.StringVar(value='本次启动已保存 0 张')
        body = ttk.Frame(root, padding=12)
        body.pack(fill='both', expand=True)
        ttk.Label(body, text='Head 相机 · YOLO 训练图像采集',
                  font=('', 17, 'bold')).pack(anchor='w')
        ttk.Label(body, text=f'图像话题：{options.topic}').pack(anchor='w')
        self.preview = tk.Label(body, bg='#18212b', fg='white',
                                text='等待 head 相机…')
        self.preview.pack(fill='both', expand=True, pady=8)
        ttk.Label(body, textvariable=self.info).pack(anchor='w')
        fields = ttk.Frame(body)
        fields.pack(fill='x', pady=6)
        ttk.Label(fields, text='保存根目录').grid(row=0, column=0)
        ttk.Entry(fields, textvariable=self.folder).grid(
            row=0, column=1, sticky='ew', padx=6)
        ttk.Button(fields, text='浏览…', command=self.browse).grid(
            row=0, column=2)
        ttk.Label(fields, text='物体名称').grid(row=1, column=0, pady=6)
        ttk.Entry(fields, textvariable=self.name).grid(
            row=1, column=1, sticky='ew', padx=6)
        ttk.Label(fields, text='a-z / 0-9 / _，例如 pill_bottle').grid(
            row=1, column=2)
        fields.columnconfigure(1, weight=1)
        capture = ttk.Frame(body)
        capture.pack(fill='x')
        ttk.Button(capture, text='拍一张', command=self.capture).pack(side='left')
        ttk.Label(capture, text='  间隔（秒）').pack(side='left')
        ttk.Entry(capture, textvariable=self.interval, width=6).pack(side='left')
        ttk.Label(capture, text='  张数').pack(side='left')
        ttk.Entry(capture, textvariable=self.count, width=6).pack(side='left')
        ttk.Button(capture, text='开始连拍', command=self.start_batch).pack(
            side='left', padx=8)
        ttk.Button(capture, text='停止连拍', command=self.stop_batch).pack(
            side='left')
        ttk.Label(body, textvariable=self.progress).pack(anchor='w', pady=4)
        drive = ttk.LabelFrame(body, text='底盘移动 · 按住按钮移动，松开停止',
                               padding=8)
        drive.pack(fill='x', pady=6)
        ttk.Checkbutton(drive, text='启用底盘控制（接管导航速度）',
                        variable=self.enabled, command=self.stop_motion).grid(
                            row=0, column=0, columnspan=3, sticky='w')
        for label, direction, row, col in [
                ('↶ 左转', (0, 0, 1), 1, 0),
                ('↑ 前进', (1, 0, 0), 1, 1),
                ('右转 ↷', (0, 0, -1), 1, 2),
                ('← 左平移', (0, 1, 0), 2, 0),
                ('↓ 后退', (-1, 0, 0), 2, 1),
                ('右平移 →', (0, -1, 0), 2, 2)]:
            button = ttk.Button(drive, text=label)
            button.grid(row=row, column=col, padx=3, pady=3, sticky='ew')
            button.bind('<ButtonPress-1>',
                        lambda event, d=direction: self.move(d))
            button.bind('<ButtonRelease-1>', lambda event: self.stop_motion())
            button.bind('<Leave>', lambda event: self.stop_motion())
        ttk.Label(drive, text='平移 m/s').grid(row=0, column=3, padx=10)
        ttk.Scale(drive, from_=0.03, to=0.25, variable=self.speed).grid(
            row=1, column=3)
        ttk.Label(drive, text='转向 rad/s').grid(row=0, column=4)
        ttk.Scale(drive, from_=0.1, to=0.8, variable=self.turn).grid(
            row=1, column=4)
        ttk.Button(drive, text='停止 / Space', command=self.soft_stop).grid(
            row=2, column=3)
        tk.Button(drive, text='急停（锁定）', bg='#b91c1c', fg='white',
                  command=lambda: self.estop(True)).grid(row=2, column=4)
        ttk.Button(drive, text='解除急停', command=lambda: self.estop(False)).grid(
            row=2, column=5, padx=8)
        ttk.Label(body, textvariable=self.status, wraplength=1000).pack(
            anchor='w', pady=4)
        ttk.Label(body, text='保存原始分辨率 JPG；物体文件夹不是检测框标注，'
                  '采集后请用现有训练工具生成并检查标注。').pack(anchor='w')
        root.bind('<space>', lambda event: self.soft_stop())
        root.bind('<Escape>', lambda event: self.soft_stop())
        root.bind('<FocusOut>', lambda event: root.after_idle(self.check_focus))
        root.protocol('WM_DELETE_WINDOW', self.close)
        self.tick()

    def browse(self):
        from tkinter import filedialog
        self.stop_motion()
        folder = filedialog.askdirectory(parent=self.root)
        if folder:
            self.folder.set(folder)

    def check_focus(self):
        if self.root.focus_displayof() is None:
            self.stop_motion()

    def move(self, direction):
        if self.enabled.get() and not self.bridge.safety_active:
            self.direction = direction

    def stop_motion(self):
        self.direction = (0, 0, 0)
        self.bridge.command(self.enabled.get(), (0.0, 0.0, 0.0))

    def soft_stop(self):
        self.stop_motion()
        self.stop_batch()
        self.bridge.stop_pub.publish(self.bridge.Empty())
        self.status.set('已发送全局停止请求 /stop')

    def estop(self, active):
        self.stop_motion()
        self.stop_batch()
        self.bridge.estop_pub.publish(self.bridge.Bool(data=active))
        self.status.set('已请求锁定急停' if active else '已请求解除急停，请重新按移动按钮')

    def capture(self, settings=None):
        import cv2
        try:
            if self.frame is None:
                raise ValueError('尚未收到可用图像')
            root, name = settings or (self.folder.get(), self.name.get())
            if not root.strip():
                raise ValueError('请选择保存根目录')
            path = self.session.save(root, name, self.frame, self.sample,
                                     self.received)
            self.saved += 1
            self.status.set(f'已保存：{path}')
            self.progress.set(f'本次启动已保存 {self.saved} 张')
            return True
        except (ValueError, OSError, cv2.error) as exc:
            self.status.set(f'未保存：{exc}')
            return False

    def start_batch(self):
        try:
            interval = float(self.interval.get())
            count = int(self.count.get())
            if not math.isfinite(interval) or interval < 0.2 or count < 1:
                raise ValueError('间隔必须 ≥ 0.2 秒，张数必须 ≥ 1')
            name = photo_object(self.name.get())
            if not self.folder.get().strip():
                raise ValueError('请选择保存根目录')
            if self.frame is None or time.monotonic() - self.received > 2:
                raise ValueError('请先等待实时图像')
            self.batch = {'interval': interval, 'total': count, 'done': 0,
                          'next': time.monotonic(),
                          'settings': (self.folder.get(), name)}
        except ValueError as exc:
            self.status.set(f'无法连拍：{exc}')

    def stop_batch(self):
        if self.batch:
            self.status.set(f'连拍已停止：{self.batch["done"]} 张')
        self.batch = None

    def tick(self):
        import cv2
        import numpy as np
        import rclpy
        if not rclpy.ok() or self.bridge.error:
            self.direction = (0, 0, 0)
            self.stop_batch()
            self.status.set(self.bridge.error or 'ROS 已关闭，请退出窗口')
            return
        if self.bridge.safety_active:
            self.direction = (0, 0, 0)
        velocity = tuple(float(d) * (self.turn.get() if i == 2
                                     else self.speed.get())
                         for i, d in enumerate(self.direction))
        self.bridge.command(self.enabled.get(), velocity)
        with self.bridge.lock:
            latest = self.bridge.latest
        if latest and latest[0] != self.seen:
            sequence, received, msg = latest
            self.seen = sequence
            try:
                if hasattr(msg, 'format'):
                    frame = cv2.imdecode(np.frombuffer(msg.data, np.uint8),
                                         cv2.IMREAD_COLOR)
                else:
                    frame = to_bgr(msg.width, msg.height, msg.encoding,
                                   msg.step, msg.data)
                if frame is None:
                    raise ValueError('不支持的图像编码或损坏的压缩图像')
                self.frame, self.received = frame, received
                stamp = msg.header.stamp
                self.sample = (msg.header.frame_id, stamp.sec, stamp.nanosec)
                if stamp.sec == 0 and stamp.nanosec == 0:
                    self.sample = sequence
                h, w = frame.shape[:2]
                scale = min(max(1, self.preview.winfo_width()) / w,
                            max(1, self.preview.winfo_height()) / h, 1.0)
                preview = cv2.resize(frame, (max(1, int(w * scale)),
                                             max(1, int(h * scale))))
                ok, ppm = cv2.imencode('.ppm', preview)
                if ok:
                    self.photo = self.tk.PhotoImage(data=ppm.tobytes(), format='PPM')
                    self.preview.configure(image=self.photo, text='')
            except (ValueError, cv2.error) as exc:
                self.status.set(f'图像错误：{exc}')
        age = (time.monotonic() - self.received
               if self.received is not None else None)
        image_info = (f'{self.frame.shape[1]}×{self.frame.shape[0]} · '
                      f'距收到图像 {age:.1f}s' if age is not None
                      else '未收到图像：请启动相机，并检查 ROS 域和话题')
        safety_info = ' · 安全停止生效' if self.bridge.safety_active else ''
        self.info.set(image_info + safety_info)
        batch = self.batch
        if batch and time.monotonic() >= batch['next']:
            if self.capture(batch['settings']):
                batch['done'] += 1
                self.progress.set(f'连拍 {batch["done"]}/{batch["total"]} · '
                                  f'本次启动共保存 {self.saved} 张')
                batch['next'] = time.monotonic() + batch['interval']
                if batch['done'] >= batch['total']:
                    self.batch = None
                    self.status.set('连拍完成')
            else:
                self.batch = None
        self.root.after(80, self.tick)

    def close(self):
        self.enabled.set(False)
        self.stop_motion()
        self.root.destroy()


def main(args=None):
    """Run from ROS or directly with python -m."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--topic', default='/oak/rgb/head/compressed')
    parser.add_argument('--root', default='~/HCR_ws/photos')
    parser.add_argument('--object', default='pill_bottle')
    options, ros_args = parser.parse_known_args(args)
    import tkinter as tk
    import rclpy

    # Open the display before starting ROS or publishing any commands.
    root = tk.Tk()
    bridge = None
    try:
        rclpy.init(args=ros_args)
        bridge = CaptureBridge(options.topic)
        CaptureWindow(root, bridge, options)
        root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        if bridge:
            bridge.command(False, (0.0, 0.0, 0.0))
        if rclpy.ok():
            rclpy.shutdown()
        if bridge:
            bridge.thread.join(timeout=2)
            bridge.node.destroy_node()
        try:
            root.destroy()
        except tk.TclError:
            pass


if __name__ == '__main__':
    main()
