"""
The arm's head camera, sent to the arm Jetson over the Ethernet link.

The arm and its two wrist cameras are on the arm Jetson
(code/arm_station/README.md); the head camera is the navigation OAK-D on this
one. Navigation already has it open, so this node takes its colour
picture and publishes it for the arm's policy. Its input is
``/oak/rgb/head/compressed`` by default: a JPEG made inside the OAK-D
driver's own process (oakd_slam.launch.py loads an image_transport
republisher there). The raw 770 KB pictures reached other processes at
5 Hz with gaps over 1 s while the driver made 28 Hz; the JPEGs do not
have that problem. An ``input_topic`` not ending in ``/compressed`` is
read as a raw ``sensor_msgs/Image``.


* ``/arm/head/image/compressed`` (``sensor_msgs/CompressedImage``): JPEG,
  ``width`` x ``height`` (640 x 480, what the policy was trained on), at
  most ``max_hz``. The middle of the picture is cut to the output's
  aspect ratio first (``crop:=true``), so it is not squeezed.

Sensor-data QoS (best effort, depth 1): an old picture is worth nothing
to the policy, and a lost one must not hold up the next.

Only while ``/arm/head/enable`` (``std_msgs/Bool``, latched, from
arm_station) is true: the policy needs the pictures only while it loads
and runs, and decoding, cutting and encoding 30 of them a second takes a
third of a core. Off, the input is not even subscribed to. ``always_on``
true ignores the switch (an arm_station that does not send it).

The training pictures came from the OAK-D's own 640 x 480 output; the
navigation driver's picture may show a different field of view. Compare
the two before trusting the policy (code/arm_station/README.md).
"""

import time

from mlkdrg_control.console_camera import to_bgr
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy, qos_profile_sensor_data, QoSProfile, ReliabilityPolicy,
)
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import Bool


def due(now, next_due, period):
    """
    Return (send it?, the next time due) for a picture arriving at ``now``.

    Pictures are sent on a schedule of one per ``period``, each up to half
    a period early: a 30 Hz camera's frames are 33 ms apart only on
    average, and checking the time since the last one sent would drop
    every early frame. Over time no more than one per period goes out.
    """
    if now < next_due - period / 2.0:
        return False, next_due
    return True, max(next_due, now) + period


def crop_box(width, height, out_width, out_height):
    """
    Return ``(x, y, w, h)``: the middle of a picture at the output's ratio.

    A picture that is already at that ratio is kept whole.
    """
    want = out_width / out_height
    if width / height > want:           # too wide: cut the sides
        w = round(height * want)
        return ((width - w) // 2, 0, w, height)
    h = round(width / want)             # too tall: cut top and bottom
    return (0, (height - h) // 2, width, h)


def pad_box(width, height, out_width, out_height):
    """
    Return ``(x, y, w, h)``: where the whole picture goes, scaled to fit the
    output without changing its ratio; the rest of the output stays black.
    """
    scale = min(out_width / width, out_height / height)
    w, h = round(width * scale), round(height * scale)
    return ((out_width - w) // 2, (out_height - h) // 2, w, h)


FITS = ('crop', 'pad', 'stretch')


def prepare(picture, out_width, out_height, crop=True, fit=None):
    """
    Return a BGR picture fitted to the output size.

    ``fit``: ``crop`` cuts the middle at the output's ratio, then scales;
    ``pad`` scales the whole picture and fills the rest with black (the
    scene keeps its scale and field of view); ``stretch`` scales to the
    output whatever the ratio. Without ``fit``, ``crop`` chooses between
    ``crop`` and ``stretch``.
    """
    import cv2
    import numpy as np
    fit = fit or ('crop' if crop else 'stretch')
    if fit not in FITS:
        raise ValueError(f'fit must be one of {FITS}, not {fit!r}')
    if fit == 'pad':
        x, y, w, h = pad_box(picture.shape[1], picture.shape[0],
                             out_width, out_height)
        if (w, h) != (picture.shape[1], picture.shape[0]):
            picture = cv2.resize(picture, (w, h),
                                 interpolation=cv2.INTER_AREA)
        out = np.zeros((out_height, out_width) + picture.shape[2:],
                       dtype=picture.dtype)
        out[y:y + h, x:x + w] = picture
        return out
    if fit == 'crop':
        x, y, w, h = crop_box(picture.shape[1], picture.shape[0],
                              out_width, out_height)
        picture = picture[y:y + h, x:x + w]
    if picture.shape[1] != out_width or picture.shape[0] != out_height:
        picture = cv2.resize(picture, (out_width, out_height),
                             interpolation=cv2.INTER_AREA)
    return picture


class ArmHeadCamera(Node):
    """Republish the navigation camera's picture for the arm Jetson."""

    def __init__(self):
        super().__init__('arm_head_camera')
        declare = self.declare_parameter
        declare('input_topic', '/oak/rgb/head/compressed')
        declare('output_topic', '/arm/head/image/compressed')
        declare('width', 640)
        declare('height', 480)
        declare('crop', True)
        declare('fit', '')                  # crop, pad or stretch; '': crop
        declare('max_hz', 30.0)
        declare('jpeg_quality', 90)
        declare('enable_topic', '/arm/head/enable')
        declare('always_on', False)

        def value(name):
            return self.get_parameter(name).value

        self.size = (int(value('width')), int(value('height')))
        self.crop = bool(value('crop'))
        self.fit = str(value('fit')) or ('crop' if self.crop else 'stretch')
        if self.fit not in FITS:
            raise ValueError(f'fit must be one of {FITS}, not {self.fit!r}')
        self.period = 1.0 / max(float(value('max_hz')), 0.1)
        self.quality = int(value('jpeg_quality'))
        self.last_sent = 0.0
        self.next_due = 0.0
        self.sent = 0
        self.warned = False
        self.publisher = self.create_publisher(
            CompressedImage, str(value('output_topic')),
            qos_profile_sensor_data,
        )
        self.topic = str(value('input_topic'))
        self.compressed_input = self.topic.rstrip('/').endswith(
            '/compressed')
        self.input = None
        self.create_timer(10.0, self._report)
        self.get_logger().info(
            f'Arm head camera: {value("input_topic")} -> '
            f'{value("output_topic")}, {self.size[0]}x{self.size[1]}, '
            f'{self.fit}, at most {1.0 / self.period:.0f} Hz')
        if bool(value('always_on')):
            self._enable(True)
        else:
            self.create_subscription(
                Bool, str(value('enable_topic')),
                lambda message: self._enable(message.data),
                QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                           durability=DurabilityPolicy.TRANSIENT_LOCAL))
            self.get_logger().info(
                f'Off until {value("enable_topic")} says on')

    def _enable(self, on):
        """Subscribe to the camera (on) or drop the subscription (off)."""
        if bool(on) == (self.input is not None):
            return
        if on:
            self.input = self.create_subscription(
                CompressedImage if self.compressed_input else Image,
                self.topic, self._on_image, qos_profile_sensor_data)
            self.sent = 0
            self.next_due = 0.0
        else:
            self.destroy_subscription(self.input)
            self.input = None
        self.get_logger().info(
            'Head pictures ' + ('on' if on else 'off (arm asleep)'))

    def _on_image(self, message):
        now = time.monotonic()
        send, next_due = due(now, self.next_due, self.period)
        if not send:
            return
        self.next_due = next_due
        import cv2
        import numpy
        if self.compressed_input:
            picture = cv2.imdecode(
                numpy.frombuffer(bytes(message.data), dtype=numpy.uint8),
                cv2.IMREAD_COLOR)
            kind = message.format
        else:
            picture = to_bgr(message.width, message.height, message.encoding,
                             message.step, message.data)
            kind = message.encoding
        if picture is None:
            if not self.warned:
                self.warned = True
                self.get_logger().error(
                    f'Cannot use {kind} pictures (or no OpenCV)')
            return
        picture = prepare(picture, *self.size, fit=self.fit)
        done, encoded = cv2.imencode(
            '.jpg', picture, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if not done:
            return
        out = CompressedImage()
        # The camera's stamp: the arm Jetson tells how old a picture is.
        out.header = message.header
        out.format = 'jpeg'
        out.data = encoded.tobytes()
        self.publisher.publish(out)
        self.last_sent = now
        self.sent += 1

    def _report(self):
        if self.input is not None and self.sent == 0:
            self.get_logger().warn(
                'No head pictures sent in 10 s: is the OAK-D driver running?')
        self.sent = 0


def main(args=None):
    """Run the head camera relay."""
    rclpy.init(args=args)
    node = ArmHeadCamera()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
