"""
Detect objects with YOLO on this PC and measure their depth.

Runs alongside the mapping / navigation stack and shares its camera: the
OAK-D is owned by the DepthAI ROS driver, so instead of running the
detector on the camera (as ``object_locator`` from the identification
packages does) this node runs a YOLO ``.pt`` model on the host GPU, on the
colour images the driver already publishes:

    /oak/rgb/image_raw      ─┐
    /oak/rgb/camera_info    ─┼─> YOLO boxes ─> depth at the box centre
    /oak/stereo/image_raw   ─┘      (aligned to colour)

For every box, the depth is the median of the valid depth pixels in a
small patch at the box centre (``center_fraction`` of the box), which is
almost always on the object itself even for narrow objects like a bottle.
That depth and the camera intrinsics give the object's position relative
to the camera. Output uses the identification packages' message types, so
their tools (e.g. ``watch_objects``) work with it:

    ~/detections   object_locator_interfaces/DetectedObjectArray
    ~/image        sensor_msgs/Image, annotated (boxes, patch, depth)

The default model is the stock 80-class YOLOv8n (``bottle`` is class 39).
A custom model trained with identification/object_locator/training is a
YOLOv8 ``.pt`` too: pass it as ``model:=/path/<name>_best.pt``.

With ``slots_file`` set (``config/align_slots.yaml``, as the task launch
does) one model recognises the object of every task: each ready slot is
one class of it, and one slot is active at a time, so only that class is
reported. A slot name on
``/object_depth/select`` (``std_msgs/String``) makes it the active one;
``object_approach`` sends it at the start of each fine positioning. An
unknown or empty slot switches detection off.

Asleep (``start_awake`` false, as the task launch has it) the node does
not even subscribe to the colour and depth images: taking 30 raw
pictures a second into Python costs a good part of a core, for
detections that only the fine positioning on arrival uses. The model
stays loaded. ``/object_depth/enable`` (``std_msgs/Bool``) wakes it or
puts it to sleep; selecting a slot with a model wakes it too.
``object_approach`` wakes it as a positioning starts and puts it back to
sleep when it ends.
"""

import collections
import math
import time

from mlkdrg_control import align_slots
import numpy as np
from object_locator.geometry import body_from_optical, optical_from_pixel


def centre_patch(x_min, y_min, x_max, y_max, fraction):
    """
    Return integer (x0, y0, x1, y1) of the box's central patch.

    ``fraction`` is the patch size as a share of the box's width and
    height. The patch is at least one pixel and never empty.
    """
    if not 0 < fraction <= 1:
        raise ValueError('fraction must be in (0, 1]')
    cx, cy = (x_min + x_max) / 2.0, (y_min + y_max) / 2.0
    half_w = max((x_max - x_min) * fraction / 2.0, 0.5)
    half_h = max((y_max - y_min) * fraction / 2.0, 0.5)
    x0, x1 = int(math.floor(cx - half_w)), int(math.ceil(cx + half_w))
    y0, y1 = int(math.floor(cy - half_h)), int(math.ceil(cy + half_h))
    return x0, y0, max(x1, x0 + 1), max(y1, y0 + 1)


def patch_depth(depth_m, patch, depth_min, depth_max):
    """
    Median of the valid depths (metres) in ``patch``, and how many.

    ``depth_m`` is a float image in metres where 0 / NaN means no data.
    Returns (nan, 0) when no pixel in the patch is valid.
    """
    height, width = depth_m.shape[:2]
    x0, y0, x1, y1 = patch
    x0, x1 = max(x0, 0), min(x1, width)
    y0, y1 = max(y0, 0), min(y1, height)
    if x0 >= x1 or y0 >= y1:
        return float('nan'), 0
    values = depth_m[y0:y1, x0:x1].ravel()
    values = values[np.isfinite(values)]
    values = values[(values >= depth_min) & (values <= depth_max)]
    if values.size == 0:
        return float('nan'), 0
    return float(np.median(values)), int(values.size)


def image_to_array(msg):
    """
    Convert a sensor_msgs/Image to a numpy array without cv_bridge.

    Colour comes back as BGR uint8 (H, W, 3); depth as float32 metres
    (16UC1 millimetres are scaled, 32FC1 is already metres).
    """
    enc = msg.encoding.lower()
    if enc in ('rgb8', 'bgr8'):
        row = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
        img = row[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
        return img[:, :, ::-1].copy() if enc == 'rgb8' else img.copy()
    if enc in ('16uc1', 'mono16'):
        dtype = np.dtype('>u2' if msg.is_bigendian else '<u2')
        row = np.frombuffer(msg.data, dtype).reshape(
            msg.height, msg.step // 2)
        return row[:, :msg.width].astype(np.float32) * 1e-3
    if enc == '32fc1':
        dtype = np.dtype('>f4' if msg.is_bigendian else '<f4')
        row = np.frombuffer(msg.data, dtype).reshape(
            msg.height, msg.step // 4)
        return row[:, :msg.width].astype(np.float32)
    raise ValueError(f'Unsupported image encoding: {msg.encoding}')


def scale_box(box, src_size, dst_size):
    """Scale pixel box (x0, y0, x1, y1) from src (w, h) to dst (w, h)."""
    sx = dst_size[0] / float(src_size[0])
    sy = dst_size[1] / float(src_size[1])
    x0, y0, x1, y1 = box
    return x0 * sx, y0 * sy, x1 * sx, y1 * sy


def main(args=None):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image
    from std_msgs.msg import Bool, String
    from object_locator_interfaces.msg import DetectedObject
    from object_locator_interfaces.msg import DetectedObjectArray

    class ObjectDepth(Node):
        """YOLO on the host GPU plus depth at each box centre."""

        def __init__(self):
            super().__init__('object_depth')
            self.declare_parameter('model', 'yolov8n.pt')
            # Class name to report; empty reports every class.
            self.declare_parameter('target', 'bottle')
            # One class per task: see align_slots. Empty: `model` only.
            self.declare_parameter('slots_file', '')
            self.declare_parameter('model_dirs', [''])
            self.declare_parameter('min_confidence', 0.5)
            self.declare_parameter('rate_hz', 5.0)
            # 0: the size each model was trained at.
            self.declare_parameter('image_size', 0)
            # '' picks the GPU when available, else the CPU.
            self.declare_parameter('device', '')
            self.declare_parameter('center_fraction', 0.3)
            self.declare_parameter('depth_min_m', 0.1)
            self.declare_parameter('depth_max_m', 10.0)
            # Colour and depth frames further apart than this are skipped.
            self.declare_parameter('max_sync_s', 0.15)
            self.declare_parameter('image_topic', '/oak/rgb/image_raw')
            self.declare_parameter('depth_topic', '/oak/stereo/image_raw')
            self.declare_parameter('info_topic', '/oak/rgb/camera_info')
            # False: asleep until /object_depth/enable or a slot select.
            self.declare_parameter('start_awake', True)

            p = self.get_parameter
            self.min_conf = float(p('min_confidence').value)
            self.image_size = int(p('image_size').value)
            self.fraction = float(p('center_fraction').value)
            self.depth_min = float(p('depth_min_m').value)
            self.depth_max = float(p('depth_max_m').value)
            self.max_sync = float(p('max_sync_s').value)

            import torch
            from ultralytics import YOLO
            device = str(p('device').value) or (
                'cuda:0' if torch.cuda.is_available() else 'cpu')
            self.device = device
            # slot -> (model, class ids or None, text for the log).
            self.slots = {}
            slots_file = str(p('slots_file').value)
            if slots_file:
                slots = align_slots.load_slots(slots_file)
                folders = [d for d in p('model_dirs').value if d]
                ready = align_slots.ready_slots(slots, folders)
                loaded = {}     # one model serves several slots
                for name, path in ready.items():
                    if path not in loaded:
                        loaded[path] = YOLO(str(path))
                    model = loaded[path]
                    try:
                        classes, label = align_slots.pick_classes(
                            model.names, slots[name]['target'])
                    except ValueError as error:
                        self.get_logger().error(
                            f"Slot '{name}' ({path.name}) not used: {error}")
                        continue
                    self.slots[name] = (model, classes, label)
                    self.get_logger().info(
                        f"Slot '{name}': {path} looking for '{label}'")
                empty = [name for name in slots if name not in self.slots]
                if empty:
                    self.get_logger().info(
                        'Empty slots: ' + ', '.join(empty))
            else:
                model = YOLO(str(p('model').value))
                target = str(p('target').value).strip()
                classes, label = None, 'all'
                if target:
                    classes, label = align_slots.pick_classes(
                        model.names, target)
                self.slots[''] = (model, classes, label)
            # slot -> inference size.
            self.sizes = {
                name: self.image_size or int(
                    model.overrides.get('imgsz') or 640)
                for name, (model, _classes, _label) in self.slots.items()}
            self.active = next(iter(self.slots), None)
            self.warm_up()
            self.get_logger().info(
                f'YOLO on {device}, confidence >= {self.min_conf}, depth '
                f'from the central {self.fraction:.0%} of each box; active: '
                + self.describe_active())

            self.rgb = None
            self.last_rgb_stamp = None
            # Recent depth frames; each colour frame takes the closest one.
            self.depths = collections.deque(maxlen=10)
            self.K = None
            self.warned = set()
            self.last_log = 0.0
            self.Bool = Bool
            self.inputs = []        # the image subscriptions, while awake
            self.create_subscription(
                CameraInfo, p('info_topic').value, self.on_info,
                qos_profile_sensor_data)
            self.create_subscription(
                String, '/object_depth/select', self.on_select, 10)
            self.create_subscription(
                Bool, '/object_depth/enable',
                lambda msg: self.set_awake(msg.data), 10)
            self.det_pub = self.create_publisher(
                DetectedObjectArray, '~/detections', 10)
            self.img_pub = self.create_publisher(Image, '~/image', 1)
            self.DetectedObject = DetectedObject
            self.DetectedObjectArray = DetectedObjectArray
            self.Image = Image
            self.create_timer(1.0 / float(p('rate_hz').value), self.tick)
            if bool(p('start_awake').value):
                self.set_awake(True)
            else:
                self.get_logger().info(
                    'Asleep until a fine positioning (/object_depth/enable)')

        def warm_up(self):
            """
            Run each model once on a blank picture, now.

            The first inference on the GPU sets up CUDA and compiles its
            kernels: on the Orin, under load, that took 36 s. Asleep until
            a fine positioning, that would happen during the positioning,
            which gives up after a few seconds without a detection.
            """
            started = time.monotonic()
            blank = np.zeros((400, 640, 3), np.uint8)   # the OAK-D's picture
            done = set()
            for name, (model, _classes, _label) in self.slots.items():
                if id(model) in done:
                    continue
                done.add(id(model))
                model.predict(blank, imgsz=self.sizes[name],
                              device=self.device, verbose=False)
            self.get_logger().info(
                f'YOLO warmed up in {time.monotonic() - started:.1f} s')

        def set_awake(self, on):
            """Subscribe to the images (awake) or drop them (asleep)."""
            if bool(on) == bool(self.inputs):
                return
            p = self.get_parameter
            if on:
                self.inputs = [
                    self.create_subscription(
                        self.Image, p('image_topic').value, self.on_rgb,
                        qos_profile_sensor_data),
                    self.create_subscription(
                        self.Image, p('depth_topic').value, self.on_depth,
                        qos_profile_sensor_data),
                ]
            else:
                for subscription in self.inputs:
                    self.destroy_subscription(subscription)
                self.inputs = []
                self.rgb = None
                self.depths.clear()
            self.get_logger().info('Awake: detecting' if on
                                   else 'Asleep: no images taken')

        def warn_once(self, key, text):
            if key not in self.warned:
                self.warned.add(key)
                self.get_logger().warn(text)

        def describe_active(self):
            if self.active is None:
                return 'none (detection off)'
            label = self.slots[self.active][2]
            return (f"slot '{self.active}' ('{label}')" if self.active
                    else f"'{label}'")

        def on_select(self, msg):
            slot = msg.data if msg.data in self.slots else None
            if msg.data and slot is None:
                self.get_logger().warn(
                    f"Slot '{msg.data}' has no model; detection off")
            if slot is not None:
                self.set_awake(True)
            if slot != self.active:
                self.active = slot
                self.get_logger().info('Active: ' + self.describe_active())

        def on_rgb(self, msg):
            self.rgb = msg

        def on_depth(self, msg):
            self.depths.append(msg)

        def on_info(self, msg):
            self.K = [msg.k[0:3], msg.k[3:6], msg.k[6:9]]

        def tick(self):
            if not self.inputs:
                return      # asleep
            rgb_msg = self.rgb
            if rgb_msg is None or not self.depths or self.K is None:
                missing = [n for n, v in (('colour', rgb_msg),
                                          ('depth', self.depths),
                                          ('camera_info', self.K))
                           if not v]
                self.warn_once('wait', 'Waiting for ' + ', '.join(missing))
                return

            def stamp(msg):
                return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

            if self.active is None:
                return
            yolo, classes, _label = self.slots[self.active]
            t_rgb = stamp(rgb_msg)
            if t_rgb == self.last_rgb_stamp:
                return  # no new colour frame since the last detection
            depth_msg = min(self.depths, key=lambda m: abs(stamp(m) - t_rgb))
            if abs(stamp(depth_msg) - t_rgb) > self.max_sync:
                self.warn_once(
                    'sync', 'Colour and depth frames are more than '
                    f'{self.max_sync:.2f} s apart; skipping such frames.')
                return
            self.last_rgb_stamp = t_rgb
            frame = image_to_array(rgb_msg)
            depth = image_to_array(depth_msg)
            h, w = frame.shape[:2]
            dh, dw = depth.shape[:2]
            if (dw, dh) != (w, h):
                self.warn_once(
                    'size', f'Depth {dw}x{dh} differs from colour {w}x{h}; '
                    'scaling boxes into the depth image (it must be '
                    'aligned to colour).')

            result = yolo.predict(
                frame, conf=self.min_conf, classes=classes,
                imgsz=self.sizes[self.active], device=self.device,
                verbose=False)[0]

            out = self.DetectedObjectArray()
            out.header = rgb_msg.header
            annotated = frame.copy()
            import cv2
            for box, conf, cls in zip(result.boxes.xyxy.cpu().numpy(),
                                      result.boxes.conf.cpu().numpy(),
                                      result.boxes.cls.cpu().numpy()):
                label = yolo.names[int(cls)]
                x0, y0, x1, y1 = (float(v) for v in box)
                patch = centre_patch(x0, y0, x1, y1, self.fraction)
                dpatch = patch if (dw, dh) == (w, h) else tuple(
                    int(round(v)) for v in scale_box(patch, (w, h), (dw, dh)))
                z, n_valid = patch_depth(depth, dpatch, self.depth_min,
                                         self.depth_max)
                cv2.rectangle(annotated, (int(x0), int(y0)),
                              (int(x1), int(y1)), (0, 255, 0), 2)
                cv2.rectangle(annotated, patch[:2], patch[2:],
                              (0, 255, 255), 1)
                if not math.isfinite(z):
                    text = f'{label} {conf:.2f}: no depth'
                    cv2.putText(annotated, text, (int(x0), max(int(y0) - 6, 12)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                    continue
                u, v = (x0 + x1) / 2.0, (y0 + y1) / 2.0
                ox, oy, oz = optical_from_pixel(u, v, z, self.K)
                bx, by, bz = body_from_optical(ox, oy, oz)
                obj = self.DetectedObject()
                obj.label = label
                obj.confidence = float(conf)
                obj.position.x, obj.position.y, obj.position.z = bx, by, bz
                (obj.position_optical.x, obj.position_optical.y,
                 obj.position_optical.z) = ox, oy, oz
                obj.distance = float(math.sqrt(ox * ox + oy * oy + oz * oz))
                obj.x_min, obj.y_min = int(x0), int(y0)
                obj.x_max, obj.y_max = int(x1), int(y1)
                out.objects.append(obj)
                text = f'{label} {conf:.2f}: depth {z:.2f} m'
                cv2.putText(annotated, text, (int(x0), max(int(y0) - 6, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            out.objects.sort(key=lambda o: o.distance)
            self.det_pub.publish(out)

            img = self.Image()
            img.header = rgb_msg.header
            img.height, img.width = annotated.shape[:2]
            img.encoding = 'bgr8'
            img.step = img.width * 3
            img.data = annotated.tobytes()
            self.img_pub.publish(img)

            now = time.monotonic()
            if now - self.last_log >= 1.0:
                self.last_log = now
                if out.objects:
                    for o in out.objects:
                        self.get_logger().info(
                            f'{o.label} ({o.confidence:.2f}): depth '
                            f'{o.position.x:.3f} m | {o.distance:.3f} m away, '
                            f'{o.position.y:+.3f} m left, '
                            f'{o.position.z:+.3f} m up | box '
                            f'[{o.x_min},{o.y_min},{o.x_max},{o.y_max}]')
                elif len(result.boxes):
                    self.get_logger().info(
                        f'{len(result.boxes)} detection(s), none with valid '
                        'depth (too close? < ~0.35 m)')

    rclpy.init(args=args)
    node = ObjectDepth()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
