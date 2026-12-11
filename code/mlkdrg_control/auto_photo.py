"""
Take training photos of one object by driving around it on its own.

Put the object on the floor (or a table) in front of the robot, the
camera pointing at it, then::

    ros2 run mlkdrg_control auto_photo trash_bin

The node measures the distance to the object with the OAK-D depth in the
middle of the picture (or takes ``--distance``), then drives the
holonomic base through a grid of views around it:

* **angle**: an arc around the object (``--arc`` degrees each side), the
  camera always facing it, so the object is seen from different sides;
* **distance**: from the start distance outwards (``--far`` metres more,
  in ``--steps`` steps), so the object is big and small in the picture;
* **aim**: at each spot the base also turns a little left and right
  (``--aim``), so the object is not always in the middle of the picture.

At each view the base stops, waits for the picture to settle and saves
one colour photo to ``~/HCR_ws/photos/<object>/<time>.jpg``: the folder
the console's photo counter and the training tools
(``identification/object_locator/training/``) read. After a round the
robot comes back to the start and asks you to turn the object (another
side up or facing the robot, another background) for the next round.

Speeds are low (``--speed`` m/s). The commands go to ``/cmd_vel_object``
through twist_mux, so a key in the keyboard window or the console's stop
buttons override them at once; while ``/safety/stop_active`` is true the
node waits. No view is driven to that is more than ``--max-travel``
metres from the start. Ctrl+C stops the base.
"""

import argparse
import json
import math
from pathlib import Path
import sys
import threading
import time

from mlkdrg_control.base_turn import wrap

PHOTO_ROOT = '~/HCR_ws/photos'


# ---- the views ------------------------------------------------------------

def view_grid(start_distance, far, steps, arc_deg, arc_steps, aim_deg):
    """
    Return the views of one round as ``(distance, angle, aim)`` tuples.

    ``distance`` is metres from the object, ``angle`` the side the object
    is seen from (radians, + = the robot to the object's right, seen
    from the start), ``aim`` the extra turn of the camera off the object
    (radians). The order is a snake: along the arc at one distance, back
    along it at the next, so the base never crosses the whole grid.
    """
    steps = max(1, int(steps))
    distances = [start_distance + far * i / max(1, steps - 1)
                 for i in range(steps)] if steps > 1 else [start_distance]
    arc_steps = max(0, int(arc_steps))
    arc = math.radians(arc_deg)
    angles = [arc * i / arc_steps for i in range(-arc_steps, arc_steps + 1)] \
        if arc_steps else [0.0]
    aims = [0.0] if aim_deg <= 0 else [
        -math.radians(aim_deg), 0.0, math.radians(aim_deg)]
    views = []
    for row, distance in enumerate(distances):
        ordered = angles if row % 2 == 0 else list(reversed(angles))
        for angle in ordered:
            for aim in aims:
                views.append((distance, angle, aim))
    return views


def view_pose(start, object_distance, view):
    """
    Return the base pose ``(x, y, yaw)`` in the odometry frame for a view.

    ``start`` is the base pose where the round began, facing the object
    ``object_distance`` metres ahead of the base centre.
    """
    x0, y0, yaw0 = start
    ox = x0 + object_distance * math.cos(yaw0)
    oy = y0 + object_distance * math.sin(yaw0)
    distance, angle, aim = view
    heading = yaw0 + angle
    return (ox - distance * math.cos(heading),
            oy - distance * math.sin(heading),
            wrap(heading + aim))


def travel(start, pose):
    """Return how far (m) a pose is from the start position."""
    return math.hypot(pose[0] - start[0], pose[1] - start[1])


def drive_command(pose, target, speed, turn_speed, gain=1.2, turn_gain=1.5,
                  min_speed=0.03, min_turn=0.08):
    """
    Return ``(vx, vy, wz)`` in the base frame that brings pose to target.

    A proportional step on the holonomic base, capped at ``speed`` (m/s)
    and ``turn_speed`` (rad/s), with a floor so small errors still move
    the wheels through their dead band.
    """
    x, y, yaw = pose
    dx, dy = target[0] - x, target[1] - y
    ex = math.cos(yaw) * dx + math.sin(yaw) * dy
    ey = -math.sin(yaw) * dx + math.cos(yaw) * dy
    eyaw = wrap(target[2] - yaw)
    distance = math.hypot(ex, ey)
    linear = min(speed, max(min_speed, gain * distance)) if distance else 0.0
    vx, vy = ((ex / distance * linear, ey / distance * linear)
              if distance > 1e-6 else (0.0, 0.0))
    wz = turn_gain * eyaw
    if wz:
        wz = math.copysign(min(turn_speed, max(min_turn, abs(wz))), wz)
    return vx, vy, wz


def reached(pose, target, tolerance, turn_tolerance):
    """Return True when pose is within the tolerances of target."""
    return (math.hypot(target[0] - pose[0], target[1] - pose[1]) <= tolerance
            and abs(wrap(target[2] - pose[2])) <= turn_tolerance)


def centre_depth(depth, fraction=0.1):
    """
    Return the median depth (m) of the middle of a depth image, or None.

    ``depth`` is a 2-D numpy array in millimetres (0 = unknown), as the
    OAK-D publishes ``/oak/stereo/image_raw`` (16UC1).
    """
    import numpy as np
    height, width = depth.shape[:2]
    half_h = max(1, int(height * fraction / 2))
    half_w = max(1, int(width * fraction / 2))
    patch = depth[height // 2 - half_h:height // 2 + half_h,
                  width // 2 - half_w:width // 2 + half_w]
    valid = patch[patch > 0]
    if valid.size < patch.size * 0.2:
        return None
    return float(np.median(valid)) / 1000.0


# ---- the node -------------------------------------------------------------

def parse_args(argv):
    parser = argparse.ArgumentParser(
        prog='auto_photo',
        description='Drive around an object and take training photos.')
    parser.add_argument('object', help='object name = photo folder, e.g. '
                        'pill_bottle, cardboard_box, dragon_drawing, trash_bin')
    parser.add_argument('--distance', type=float, default=0.0,
                        help='camera to object at the start, m '
                        '(default: measured with the depth camera)')
    parser.add_argument('--camera-x', type=float, default=0.12,
                        help='camera ahead of the base centre, m')
    parser.add_argument('--far', type=float, default=1.0,
                        help='go this much further from the object, m')
    parser.add_argument('--steps', type=int, default=3,
                        help='distances from the start to start + far')
    parser.add_argument('--arc', type=float, default=30.0,
                        help='degrees around the object to each side')
    parser.add_argument('--arc-steps', type=int, default=2,
                        help='angles to each side of straight ahead')
    parser.add_argument('--aim', type=float, default=10.0,
                        help='turn this many degrees off the object too '
                        '(0: always face it)')
    parser.add_argument('--rounds', type=int, default=2,
                        help='rounds; turn the object between them')
    parser.add_argument('--speed', type=float, default=0.12, help='m/s')
    parser.add_argument('--turn-speed', type=float, default=0.4,
                        help='rad/s')
    parser.add_argument('--max-travel', type=float, default=1.6,
                        help='skip views further than this from the start, m')
    parser.add_argument('--settle', type=float, default=0.6,
                        help='seconds still before each photo')
    parser.add_argument('--pose-timeout', type=float, default=25.0,
                        help='seconds to reach a view before taking it as is')
    parser.add_argument('--root', default=PHOTO_ROOT,
                        help='photo folder root (default: %(default)s)')
    parser.add_argument('--dry-run', action='store_true',
                        help='print the views and exit; nothing moves')
    parser.add_argument('-y', '--yes', action='store_true',
                        help='do not wait for Enter before each round')
    return parser.parse_args(argv)


def main(args=None):
    options = parse_args(sys.argv[1:] if args is None else args)
    from mlkdrg_control.console_camera import photo_object
    try:
        name = photo_object(options.object)
    except ValueError as exc:
        sys.exit(f'auto_photo: {exc}')

    if options.dry_run:
        start = (0.0, 0.0, 0.0)
        distance = (options.distance or 1.0) + options.camera_x
        grid = view_grid(distance, options.far, options.steps, options.arc,
                         options.arc_steps, options.aim)
        for i, view in enumerate(grid, 1):
            pose = view_pose(start, distance, view)
            skip = travel(start, pose) > options.max_travel
            print(f'{i:3d}: {view[0] - options.camera_x:4.2f} m from the '
                  f'object, side {math.degrees(view[1]):+5.1f} deg, aim '
                  f'{math.degrees(view[2]):+5.1f} deg -> base x {pose[0]:+.2f}'
                  f' y {pose[1]:+.2f} yaw {math.degrees(pose[2]):+6.1f}'
                  f'{"  (too far: skipped)" if skip else ""}')
        print(f'{len(grid)} views per round, {options.rounds} rounds')
        return

    import rclpy
    rclpy.init()
    node = AutoPhoto(name, options)
    spinner = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spinner.start()
    try:
        node.run()
    except KeyboardInterrupt:
        print('\nStopped.')
    finally:
        node.stop_base()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


try:
    from rclpy.node import Node
except ImportError:  # pragma: no cover - the planning above needs no ROS
    Node = object


class AutoPhoto(Node):
    """Drive the views of each round and take a photo at each."""

    def __init__(self, name, options):
        super().__init__('auto_photo')
        from geometry_msgs.msg import Twist
        from nav_msgs.msg import Odometry
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image
        from std_msgs.msg import Bool
        self.Twist = Twist
        self.name = name
        self.options = options
        self.lock = threading.Lock()
        self.pose = None
        self.image = None           # (receipt time, Image)
        self.depth = None           # (receipt time, Image)
        self.stopped = False
        self.cmd = self.create_publisher(Twist, '/cmd_vel_object', 10)
        self.create_subscription(Odometry, '/odometry/filtered',
                                 self.on_odom, 20)
        self.create_subscription(Image, '/oak/rgb/image_raw', self.on_image,
                                 qos_profile_sensor_data)
        self.create_subscription(Image, '/oak/stereo/image_raw',
                                 self.on_depth, qos_profile_sensor_data)
        self.create_subscription(Bool, '/safety/stop_active', self.on_stop, 10)
        self.folder = Path(options.root).expanduser() / name
        self.log_path = self.folder / 'auto_photo_log.jsonl'

    # -- inputs
    def on_odom(self, msg):
        from mlkdrg_control.speaker_turn import yaw_from_quaternion
        p = msg.pose.pose
        with self.lock:
            self.pose = (p.position.x, p.position.y,
                         yaw_from_quaternion(p.orientation))

    def on_image(self, msg):
        with self.lock:
            self.image = (time.monotonic(), msg)

    def on_depth(self, msg):
        with self.lock:
            self.depth = (time.monotonic(), msg)

    def on_stop(self, msg):
        self.stopped = bool(msg.data)

    def current_pose(self):
        with self.lock:
            return self.pose

    # -- outputs
    def send(self, vx=0.0, vy=0.0, wz=0.0):
        msg = self.Twist()
        msg.linear.x, msg.linear.y, msg.angular.z = vx, vy, wz
        self.cmd.publish(msg)

    def stop_base(self):
        for _ in range(5):
            self.send()
            time.sleep(0.02)

    def say(self, text):
        print(f'[auto_photo] {text}', flush=True)

    # -- steps
    def wait_for_inputs(self, timeout=15.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self.lock:
                ready = self.pose is not None and self.image is not None
            if ready:
                return
            time.sleep(0.1)
        inputs = (('/odometry/filtered', self.pose),
                  ('/oak/rgb/image_raw', self.image))
        missing = [what for what, value in inputs if value is None]
        raise RuntimeError(f'no {" or ".join(missing)}: is start.sh running?')

    def measure_distance(self):
        """Return the camera-to-object distance at the start, m."""
        if self.options.distance > 0:
            return self.options.distance
        import numpy as np
        readings = []
        deadline = time.monotonic() + 3.0
        last = None
        while time.monotonic() < deadline and len(readings) < 10:
            with self.lock:
                depth = self.depth
            if depth and depth[0] != last:
                last = depth[0]
                msg = depth[1]
                array = np.frombuffer(msg.data, dtype=np.uint16).reshape(
                    msg.height, msg.step // 2)[:, :msg.width]
                value = centre_depth(array)
                if value:
                    readings.append(value)
            time.sleep(0.05)
        if not readings:
            raise RuntimeError(
                'no depth in the middle of the picture: point the camera at '
                'the object, or give --distance')
        return float(np.median(readings))

    def drive_to(self, target):
        """Drive to a pose; return True if reached before the timeout."""
        o = self.options
        deadline = time.monotonic() + o.pose_timeout
        while time.monotonic() < deadline:
            if self.stopped:
                self.say('safety stop active: waiting')
                while self.stopped:
                    time.sleep(0.2)
                deadline = time.monotonic() + o.pose_timeout
            pose = self.current_pose()
            if reached(pose, target, 0.03, math.radians(2.0)):
                self.stop_base()
                return True
            self.send(*drive_command(pose, target, o.speed, o.turn_speed))
            time.sleep(0.05)
        self.stop_base()
        return False

    def take_photo(self, meta):
        from mlkdrg_control.console_camera import save_photo
        still_since = time.monotonic()
        time.sleep(self.options.settle)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            with self.lock:
                image = self.image
            if image and image[0] > still_since + self.options.settle * 0.5:
                msg = image[1]
                path = save_photo(self.options.root, self.name, msg.width,
                                  msg.height, msg.encoding, msg.step,
                                  bytes(msg.data))
                if path:
                    with self.log_path.open('a') as log:
                        log.write(json.dumps({'photo': path.name, **meta})
                                  + '\n')
                return path
            time.sleep(0.05)
        return None

    def run(self):
        o = self.options
        self.wait_for_inputs()
        self.folder.mkdir(parents=True, exist_ok=True)
        before = sum(1 for _ in self.folder.glob('*.jpg'))
        self.say(f'object "{self.name}", photos in {self.folder} '
                 f'({before} already)')
        self.say('The robot will move slowly around the object. Keep the '
                 'area clear; any key in the keyboard window or the '
                 'console stop button overrides it.')
        taken = 0
        for round_number in range(1, o.rounds + 1):
            if not o.yes:
                prompt = ('Object in front of the camera? Enter to start '
                          if round_number == 1 else
                          'Turn the object (another side, another '
                          'background), then Enter ')
                input(f'[auto_photo] round {round_number}/{o.rounds}: '
                      f'{prompt}(Ctrl+C to quit) ')
            camera_distance = self.measure_distance()
            distance = camera_distance + o.camera_x
            start = self.current_pose()
            self.say(f'object {camera_distance:.2f} m from the camera')
            views = view_grid(distance, o.far, o.steps, o.arc, o.arc_steps,
                              o.aim)
            for index, view in enumerate(views, 1):
                target = view_pose(start, distance, view)
                label = (f'{view[0] - o.camera_x:.2f} m, side '
                         f'{math.degrees(view[1]):+.0f} deg, aim '
                         f'{math.degrees(view[2]):+.0f} deg')
                if travel(start, target) > o.max_travel:
                    self.say(f'[{index}/{len(views)}] {label}: too far, '
                             'skipped')
                    continue
                exact = self.drive_to(target)
                path = self.take_photo({
                    'round': round_number, 'distance_m': round(
                        view[0] - o.camera_x, 3),
                    'side_deg': round(math.degrees(view[1]), 1),
                    'aim_deg': round(math.degrees(view[2]), 1),
                    'reached': exact})
                taken += path is not None
                self.say(f'[{index}/{len(views)}] {label}: '
                         f'{path.name if path else "NO PICTURE"}'
                         f'{"" if exact else " (view not reached in time)"}')
            self.say('back to the start')
            self.drive_to(start)
        self.say(f'done: {taken} new photos, {before + taken} in '
                 f'{self.folder}')
