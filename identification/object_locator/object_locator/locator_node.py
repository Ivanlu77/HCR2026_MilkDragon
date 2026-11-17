"""Locate objects in 3D with the OAK-D when asked over a ROS service.

The node keeps a DepthAI pipeline running on the camera:

    colour camera ──> YOLO detector (runs on the camera) ──┐
    left + right mono ──> stereo depth (aligned to colour) ┴─> objects

On each /object_locator/locate call it takes the next frame, keeps the
detections that match the requested class, and returns each object's
position relative to the camera in metres. The depth and annotated colour
images used for that answer are published, and optionally saved to disk.

Run it with the venv's Python, which has DepthAI:

    ros2 launch object_locator object_locator.launch.py
"""

from datetime import datetime
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import Header

from object_locator.geometry import (
    bbox_pixels,
    body_from_optical,
    label_matches,
    optical_from_pixel,
    unit_scale,
)
from object_locator.models import resolve_model
from object_locator.photos import clean_prefix, photo_stem, resolve_folder
from object_locator.web_view import LiveWebServer
from object_locator_interfaces.msg import DetectedObject, DetectedObjectArray
from object_locator_interfaces.srv import CapturePhoto, LocateObject


def image_message(array, encoding, header):
    """Pack a numpy image into sensor_msgs/Image without cv_bridge."""
    array = np.ascontiguousarray(array)
    return Image(
        header=header,
        height=array.shape[0],
        width=array.shape[1],
        encoding=encoding,
        is_bigendian=0,
        step=array.strides[0],
        data=array.tobytes(),
    )


def draw_objects(image, objects):
    """Draw each object's box with its label and x/y/z (metres) in place."""
    for obj in objects:
        cv2.rectangle(image, (obj.x_min, obj.y_min),
                      (obj.x_max, obj.y_max), (0, 255, 0), 2)
        lines = (
            f'{obj.label} {obj.confidence:.2f}',
            f'x{obj.position.x:.2f} y{obj.position.y:+.2f} '
            f'z{obj.position.z:+.2f}m',
        )
        top = obj.y_min - 22 if obj.y_min >= 30 else obj.y_max + 14
        for i, text in enumerate(lines):
            origin = (obj.x_min, top + 14 * i)
            cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (0, 255, 0), 1, cv2.LINE_AA)
    return image


def depth_colour_map(depth):
    """Colour a millimetre depth image for viewing; black = no data."""
    valid = depth[depth > 0]
    far = float(np.percentile(valid, 99)) if valid.size else 1.0
    view = cv2.applyColorMap(
        np.clip(depth / max(far, 1.0) * 255, 0, 255).astype(np.uint8),
        cv2.COLORMAP_JET,
    )
    view[depth == 0] = 0
    return view


class ObjectLocator(Node):
    """Own the OAK-D pipeline and answer LocateObject requests."""

    def __init__(self):
        super().__init__('object_locator')
        # 'auto': the model installed with install_model, if any, else the
        # default zoo model. Also accepts a zoo name or an NN Archive path.
        self.declare_parameter('model', 'auto')
        self.declare_parameter(
            'model_cache',
            str(Path.home() / '.cache' / 'object_locator' / 'models'),
        )
        self.declare_parameter('fps', 10.0)
        self.declare_parameter('min_confidence', 0.5)
        self.declare_parameter('depth_min_mm', 100)
        self.declare_parameter('depth_max_mm', 10000)
        self.declare_parameter('timeout', 3.0)
        self.declare_parameter('frame_id', 'oak')
        self.declare_parameter('save_dir', '')
        # Frames where locate finds something go to <detections_dir>/<label>/.
        # Empty turns this off.
        self.declare_parameter(
            'detections_dir', str(Path.home() / 'photos' / 'detections')
        )
        # CapturePhoto: default folder and photo resolution.
        self.declare_parameter(
            'photo_dir', str(Path.home() / 'object_locator_photos')
        )
        self.declare_parameter('photo_width', 1280)
        self.declare_parameter('photo_height', 720)
        # Live view on ~/live_image(/compressed), only while someone watches.
        self.declare_parameter('live_fps', 10.0)
        self.declare_parameter('live_width', 640)
        # Real-time detection: every detector frame is published on
        # ~/detections and drawn on ~/live_detections(/compressed).
        self.declare_parameter('live_detections', True)
        self.declare_parameter('live_target', '')  # '' = every class
        # Built-in web page with the live detections (0 = off). Only this
        # computer can open it unless web_host is 0.0.0.0.
        self.declare_parameter('web_port', 8080)
        self.declare_parameter('web_host', '127.0.0.1')

        def value(name):
            return self.get_parameter(name).value

        self.min_confidence = float(value('min_confidence'))
        self.timeout = float(value('timeout'))
        self.frame_id = str(value('frame_id'))
        save_dir = str(value('save_dir')).strip()
        self.save_dir = Path(save_dir).expanduser() if save_dir else None
        detections_dir = str(value('detections_dir')).strip()
        self.detections_dir = (
            Path(detections_dir).expanduser() if detections_dir else None
        )
        if not 0.0 < self.min_confidence <= 1.0:
            raise ValueError('min_confidence must be in (0, 1]')
        if self.timeout <= 0:
            raise ValueError('timeout must be positive')

        self.photo_dir = str(value('photo_dir'))
        photo_size = (int(value('photo_width')), int(value('photo_height')))
        if min(photo_size) <= 0:
            raise ValueError('photo_width and photo_height must be positive')

        self.warned_axes = False
        self.build_pipeline(
            str(value('model')), Path(str(value('model_cache'))).expanduser(),
            float(value('fps')), int(value('depth_min_mm')),
            int(value('depth_max_mm')), photo_size,
        )

        self.depth_pub = self.create_publisher(Image, '~/depth_image', 1)
        self.image_pub = self.create_publisher(Image, '~/annotated_image', 1)

        self.latest_photo = None        # newest full-view colour frame
        self.latest_photo_time = 0.0    # time.monotonic() when received
        self.live_width = int(value('live_width'))
        live_fps = float(value('live_fps'))
        self.live_pub = self.create_publisher(Image, '~/live_image', 1)
        self.live_jpeg_pub = self.create_publisher(
            CompressedImage, '~/live_image/compressed', 1
        )
        if live_fps > 0:
            self.create_timer(1.0 / live_fps, self.publish_live)

        # Real-time detections, paired with their frame by sequence number.
        self.live_target = str(value('live_target')).strip()
        self.live_dets = {}
        self.live_frames = {}
        self.live_rate = 0.0
        self.live_last = None
        self.detections_pub = self.create_publisher(
            DetectedObjectArray, '~/detections', 10
        )
        self.live_det_pub = self.create_publisher(
            Image, '~/live_detections', 1
        )
        self.live_det_jpeg_pub = self.create_publisher(
            CompressedImage, '~/live_detections/compressed', 1
        )
        self.web = None
        web_port = int(value('web_port'))
        if bool(value('live_detections')):
            self.create_timer(0.02, self.update_live_detections)
            if web_port > 0:
                web = LiveWebServer(str(value('web_host')), web_port,
                                    self.live_target)
                try:
                    web.start()
                    self.web = web
                    self.get_logger().info(
                        f'Live view in a web browser: {web.url}')
                except OSError as exc:
                    self.get_logger().warn(
                        f'Web view off: cannot use port {web_port} ({exc}). '
                        'Is another object_locator running? Try '
                        'web_port:=8081.')

        self.create_service(LocateObject, '~/locate', self.on_locate)
        self.create_service(CapturePhoto, '~/capture', self.on_capture)
        name = self.get_fully_qualified_name()
        self.get_logger().info(
            f'Ready: {name}/locate ({len(self.labels)} classes), '
            f'{name}/capture (photos to {self.photo_dir} by default)'
        )

    def build_pipeline(self, model, cache, fps, depth_min, depth_max,
                       photo_size):
        try:
            import depthai as dai
        except ImportError as exc:
            raise RuntimeError(
                'DepthAI is not importable; run this node with the venv '
                'Python (see the README)'
            ) from exc
        self.dai = dai

        self.pipeline = dai.Pipeline()
        device = self.pipeline.getDefaultDevice()
        platform = device.getPlatformAsString()

        kind, source = resolve_model(model)
        if kind == 'archive':
            self.get_logger().info(f'Loading custom model {source}')
            archive_path = source
        else:
            # Downloaded once from the Luxonis model zoo, then reused.
            cache.mkdir(parents=True, exist_ok=True)
            self.get_logger().info(
                f'Loading zoo model {source} for {platform}...'
            )
            archive_path = dai.getModelFromZoo(
                dai.NNModelDescription(source, platform),
                cacheDirectory=str(cache),
            )
        archive = dai.NNArchive(str(archive_path))

        rgb = self.pipeline.create(dai.node.Camera).build(
            dai.CameraBoardSocket.CAM_A
        )
        left = self.pipeline.create(dai.node.Camera).build(
            dai.CameraBoardSocket.CAM_B
        )
        right = self.pipeline.create(dai.node.Camera).build(
            dai.CameraBoardSocket.CAM_C
        )
        stereo = self.pipeline.create(dai.node.StereoDepth)
        left.requestOutput((640, 400)).link(stereo.left)
        right.requestOutput((640, 400)).link(stereo.right)

        # Runs YOLO on the colour image and reads the aligned depth inside
        # each box on the camera itself.
        detector = self.pipeline.create(dai.node.SpatialDetectionNetwork)
        detector.build(rgb, stereo, archive, fps=fps)
        detector.setConfidenceThreshold(0.1)  # filtered per request
        detector.setBoundingBoxScaleFactor(0.5)  # depth from box centre
        detector.setDepthLowerThreshold(depth_min)
        detector.setDepthUpperThreshold(depth_max)
        detector.setSpatialCalculationAlgorithm(
            dai.SpatialLocationCalculatorAlgorithm.MEDIAN
        )
        self.labels = list(detector.getClasses() or [])

        self.det_queue = detector.out.createOutputQueue(
            maxSize=2, blocking=False
        )
        self.rgb_queue = detector.passthrough.createOutputQueue(
            maxSize=2, blocking=False
        )
        self.depth_queue = detector.passthroughDepth.createOutputQueue(
            maxSize=2, blocking=False
        )
        # Separate full-view colour stream for photos; the detector's own
        # input is a small cropped image.
        self.photo_queue = rgb.requestOutput(
            photo_size, dai.ImgFrame.Type.BGR888i
        ).createOutputQueue(maxSize=1, blocking=False)
        self.pipeline.start()

    def capture(self):
        """Return the next (detections, colour, depth) taken after now."""
        for queue in (self.det_queue, self.rgb_queue, self.depth_queue):
            queue.tryGetAll()  # drop frames taken before the request

        latest = {}
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            if not self.pipeline.isRunning():
                raise RuntimeError('The OAK-D pipeline stopped')
            for key, queue in (('det', self.det_queue),
                               ('rgb', self.rgb_queue),
                               ('depth', self.depth_queue)):
                message = queue.tryGet()
                if message is not None:
                    latest[key] = message
            if len(latest) == 3:
                return latest['det'], latest['rgb'], latest['depth']
            time.sleep(0.005)
        raise TimeoutError(
            f'No camera frame within {self.timeout:.1f} s'
        )

    def label_name(self, detection):
        if 0 <= detection.label < len(self.labels):
            return str(self.labels[detection.label])
        return str(getattr(detection, 'labelName', '') or detection.label)

    def locate(self, detections, rgb_frame, target, min_confidence):
        """Turn device detections into DetectedObject messages."""
        width, height = rgb_frame.getWidth(), rgb_frame.getHeight()
        try:
            scale = unit_scale(detections.unit)
        except (AttributeError, ValueError):
            scale = 1e-3  # DepthAI's default unit is millimetres
        try:
            intrinsics = rgb_frame.getTransformation().getIntrinsicMatrix()
        except (AttributeError, RuntimeError):
            intrinsics = None

        objects = []
        no_depth = []
        for detection in detections.detections:
            label = self.label_name(detection)
            if detection.confidence < min_confidence:
                continue
            if not label_matches(label, target):
                continue
            coords = detection.spatialCoordinates
            depth = coords.z * scale
            if not math.isfinite(depth) or depth <= 0:
                no_depth.append(label)
                continue

            if intrinsics is not None:
                # Box centre back-projected with the colour intrinsics:
                # exact axis directions regardless of DepthAI conventions.
                u = (detection.xmin + detection.xmax) / 2 * width
                v = (detection.ymin + detection.ymax) / 2 * height
                optical = optical_from_pixel(u, v, depth, intrinsics)
            else:
                if not self.warned_axes:
                    self.get_logger().warn(
                        'No camera intrinsics on the frame; using DepthAI '
                        'spatial X/Y (assumes +Y is up)'
                    )
                    self.warned_axes = True
                optical = (coords.x * scale, -coords.y * scale, depth)

            body = body_from_optical(*optical)
            obj = DetectedObject()
            obj.label = label
            obj.confidence = float(detection.confidence)
            obj.position.x, obj.position.y, obj.position.z = body
            (obj.position_optical.x, obj.position_optical.y,
             obj.position_optical.z) = optical
            obj.distance = float(math.sqrt(sum(c * c for c in optical)))
            (obj.x_min, obj.y_min, obj.x_max, obj.y_max) = bbox_pixels(
                detection.xmin, detection.ymin,
                detection.xmax, detection.ymax, width, height,
            )
            objects.append(obj)

        objects.sort(key=lambda o: o.distance)
        return objects, no_depth

    def on_locate(self, request, response):
        target = request.target.strip()
        min_confidence = (
            float(request.min_confidence)
            if request.min_confidence > 0 else self.min_confidence
        )
        response.header.frame_id = self.frame_id

        known = {label.lower() for label in self.labels}
        if target and known and target.lower() not in known:
            response.success = False
            response.message = (
                f'"{target}" is not a class this model knows. Known classes: '
                + ', '.join(sorted(known))
            )
            return response

        try:
            detections, rgb_frame, depth_frame = self.capture()
        except (TimeoutError, RuntimeError) as exc:
            response.success = False
            response.message = str(exc)
            self.get_logger().error(response.message)
            return response

        stamp = self.get_clock().now().to_msg()
        response.header.stamp = stamp
        objects, no_depth = self.locate(
            detections, rgb_frame, target, min_confidence
        )
        response.objects = objects
        response.success = bool(objects)
        response.message = self.summary(objects, no_depth, target)

        raw, annotated, depth = self.publish_images(
            rgb_frame, depth_frame, objects, stamp
        )
        if objects and self.detections_dir is not None:
            saved = self.save_detection(raw, annotated, depth, objects)
            if saved:
                response.message += f'. Saved to {", ".join(saved)}'
        self.get_logger().info(response.message)
        return response

    def save_detection(self, raw, annotated, depth, objects):
        """Save a frame with detections under <detections_dir>/<label>/.

        Returns the folders written to. Failures are logged, not raised, so
        a full disk never breaks locating.
        """
        record = {
            'time': datetime.now().isoformat(timespec='milliseconds'),
            'frame_id': self.frame_id,
            'axes': 'x forward, y left, z up (metres, from the camera)',
            'objects': [{
                'label': o.label,
                'confidence': round(float(o.confidence), 3),
                'x': round(o.position.x, 3),
                'y': round(o.position.y, 3),
                'z': round(o.position.z, 3),
                'distance': round(float(o.distance), 3),
                'box_pixels': [o.x_min, o.y_min, o.x_max, o.y_max],
            } for o in objects],
        }
        folders = []
        for label in dict.fromkeys(o.label for o in objects):
            try:
                folder = self.detections_dir / clean_prefix(label)
            except ValueError:
                folder = self.detections_dir / 'other'
            try:
                folder.mkdir(parents=True, exist_ok=True)
                stem = photo_stem(folder, folder.name)
                files = (
                    (stem.with_name(stem.name + '.png'), annotated),
                    (stem.with_name(stem.name + '_raw.png'), raw),
                    (stem.with_name(stem.name + '_depth_mm.png'), depth),
                )
                for path, image in files:
                    if not cv2.imwrite(str(path), image):
                        raise OSError(f'could not write {path}')
                stem.with_name(stem.name + '.json').write_text(
                    json.dumps(record, indent=2) + '\n')
                folders.append(str(folder))
            except OSError as exc:
                self.get_logger().error(f'Saving detection failed: {exc}')
        return folders

    def update_live_detections(self):
        """Publish every new detector frame: objects plus an annotated view.

        Detections and the colour frame they were made on share a sequence
        number, so the boxes are always drawn on the right image.
        """
        for message in self.det_queue.tryGetAll():
            self.live_dets[message.getSequenceNum()] = message
        for frame in self.rgb_queue.tryGetAll():
            self.live_frames[frame.getSequenceNum()] = frame
        common = self.live_dets.keys() & self.live_frames.keys()
        if not common:
            # Keep the buffers small if frames ever stop pairing up.
            for buffer in (self.live_dets, self.live_frames):
                for key in sorted(buffer)[:-8]:
                    del buffer[key]
            return
        seq = max(common)
        detections, frame = self.live_dets[seq], self.live_frames[seq]
        self.live_dets = {k: v for k, v in self.live_dets.items() if k > seq}
        self.live_frames = {
            k: v for k, v in self.live_frames.items() if k > seq}

        now = time.monotonic()
        if self.live_last is not None and now > self.live_last:
            rate = 1.0 / (now - self.live_last)
            self.live_rate = rate if not self.live_rate else (
                0.8 * self.live_rate + 0.2 * rate)
        self.live_last = now

        objects, _ = self.locate(
            detections, frame, self.live_target, self.min_confidence
        )
        header = Header(stamp=self.get_clock().now().to_msg(),
                        frame_id=self.frame_id)
        self.detections_pub.publish(
            DetectedObjectArray(header=header, objects=objects))

        raw = self.live_det_pub.get_subscription_count() > 0
        jpeg = self.live_det_jpeg_pub.get_subscription_count() > 0
        browser = self.web is not None and self.web.streaming_clients > 0
        rows = [{
            'label': o.label, 'confidence': round(float(o.confidence), 3),
            'x': round(o.position.x, 3), 'y': round(o.position.y, 3),
            'z': round(o.position.z, 3), 'distance': round(float(o.distance), 3),
        } for o in objects] if self.web is not None else None
        if not (raw or jpeg or browser):
            if self.web is not None:
                self.web.update(rows, self.live_rate)
            return
        image = draw_objects(frame.getCvFrame().copy(), objects)
        what = self.live_target or 'objects'
        status = (f'{len(objects)} {what} | {self.live_rate:.1f} fps'
                  if objects else f'no {what} in view | '
                  f'{self.live_rate:.1f} fps')
        for colour, width in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.putText(image, status, (6, 16), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, colour, width, cv2.LINE_AA)
        if raw:
            self.live_det_pub.publish(image_message(image, 'bgr8', header))
        encoded = None
        if jpeg or browser:
            ok, data = cv2.imencode('.jpg', image,
                                    (cv2.IMWRITE_JPEG_QUALITY, 85))
            encoded = data.tobytes() if ok else None
        if jpeg and encoded is not None:
            self.live_det_jpeg_pub.publish(CompressedImage(
                header=header, format='jpeg', data=encoded))
        if self.web is not None:
            self.web.update(rows, self.live_rate, encoded)

    def poll_photo(self):
        """Keep the newest full-view colour frame; return True if new."""
        frame = None
        for frame in self.photo_queue.tryGetAll():
            pass
        if frame is None:
            return False
        self.latest_photo = frame.getCvFrame()
        self.latest_photo_time = time.monotonic()
        return True

    def publish_live(self):
        """Publish the live view, only while something subscribes."""
        if not self.poll_photo():
            return
        raw = self.live_pub.get_subscription_count() > 0
        jpeg = self.live_jpeg_pub.get_subscription_count() > 0
        if not (raw or jpeg):
            return
        image = self.latest_photo
        height, width = image.shape[:2]
        if 0 < self.live_width < width:
            scale = self.live_width / width
            image = cv2.resize(image, (self.live_width,
                                       int(round(height * scale))),
                               interpolation=cv2.INTER_AREA)
        header = Header(stamp=self.get_clock().now().to_msg(),
                        frame_id=self.frame_id)
        if raw:
            self.live_pub.publish(image_message(image, 'bgr8', header))
        if jpeg:
            ok, data = cv2.imencode('.jpg', image,
                                    (cv2.IMWRITE_JPEG_QUALITY, 80))
            if ok:
                self.live_jpeg_pub.publish(CompressedImage(
                    header=header, format='jpeg', data=data.tobytes()))

    def on_capture(self, request, response):
        """Save the next colour frame (and optionally depth) as PNGs."""
        try:
            prefix = clean_prefix(request.prefix)
            folder = resolve_folder(request.folder, self.photo_dir)
            folder.mkdir(parents=True, exist_ok=True)
        except (ValueError, OSError) as exc:
            response.success = False
            response.message = str(exc)
            return response

        requested = time.monotonic()
        if request.include_depth:
            self.depth_queue.tryGetAll()  # only depth taken after now
        depth = None
        deadline = requested + self.timeout
        while time.monotonic() < deadline:
            self.poll_photo()
            if request.include_depth and depth is None:
                frame = self.depth_queue.tryGet()
                if frame is not None:
                    depth = frame.getFrame()
            have_photo = (self.latest_photo is not None
                          and self.latest_photo_time > requested)
            if have_photo and (depth is not None
                               or not request.include_depth):
                break
            time.sleep(0.005)
        else:
            response.success = False
            response.message = (
                f'No camera frame within {self.timeout:.1f} s'
            )
            self.get_logger().error(response.message)
            return response

        stem = photo_stem(folder, prefix)
        files = [(stem.with_name(stem.name + '.png'), self.latest_photo)]
        if depth is not None:
            files.append(
                (stem.with_name(stem.name + '_depth_mm.png'), depth))
            files.append((stem.with_name(stem.name + '_depth_view.png'),
                          depth_colour_map(depth)))
        for path, image in files:
            if not cv2.imwrite(str(path), image):
                response.success = False
                response.message = f'Could not write {path}'
                self.get_logger().error(response.message)
                return response

        response.files = [str(path) for path, _ in files]
        response.success = True
        height, width = self.latest_photo.shape[:2]
        response.message = (
            f'Saved {width}x{height} photo {files[0][0]}'
            + (' with depth' if depth is not None else '')
        )
        self.get_logger().info(response.message)
        return response

    @staticmethod
    def summary(objects, no_depth, target):
        what = f'"{target}"' if target else 'objects'
        if not objects:
            text = f'No {what} found'
            if no_depth:
                text += (
                    f'; seen without valid depth: {", ".join(no_depth)} '
                    '(too close, too far, or a plain surface)'
                )
            return text
        parts = [
            f'{o.label} ({o.confidence:.2f}) at x={o.position.x:.2f} '
            f'y={o.position.y:+.2f} z={o.position.z:+.2f} m'
            for o in objects
        ]
        return f'Found {len(objects)}: ' + '; '.join(parts)

    def publish_images(self, rgb_frame, depth_frame, objects, stamp):
        """Publish the frames used for an answer; return (raw, annotated, depth)."""
        header = Header(stamp=stamp, frame_id=self.frame_id)
        raw = rgb_frame.getCvFrame()
        colour = draw_objects(raw.copy(), objects)
        depth = depth_frame.getFrame()  # uint16, millimetres

        self.image_pub.publish(image_message(colour, 'bgr8', header))
        self.depth_pub.publish(image_message(depth, '16UC1', header))

        if self.save_dir is not None:
            self.save_dir.mkdir(parents=True, exist_ok=True)
            name = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            cv2.imwrite(str(self.save_dir / f'{name}_annotated.png'), colour)
            cv2.imwrite(str(self.save_dir / f'{name}_depth_mm.png'), depth)
            cv2.imwrite(str(self.save_dir / f'{name}_depth_view.png'),
                        depth_colour_map(depth))
            self.get_logger().info(f'Saved images to {self.save_dir}')
        return raw, colour, depth

    def close(self):
        if getattr(self, 'web', None) is not None:
            self.web.stop()
        if getattr(self, 'pipeline', None) is not None:
            self.pipeline.stop()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = ObjectLocator()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
