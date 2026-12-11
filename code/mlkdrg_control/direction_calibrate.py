"""
Line up the microphone's directions with the base's turns, by clapping.

    ros2 run mlkdrg_control direction_calibrate
    ros2 run mlkdrg_control direction_calibrate --ros-args -p mode:=follow

Run it with ``task_manager.launch.py`` already running and without
``voice:=true`` (both would read the microphone). It turns the base
through ``/navigation/move_to``, so the motors must be enabled and the
floor around the robot clear.

``mode:=calibrate`` (default). Nobody needs to be at the keyboard: stand
about 1 m in front of the robot and clap when the terminal says so (it
also rings the bell). The steps are: clap in front; the robot turns left
60 deg; clap again from the same place; the robot turns back; clap once
more. The result is saved if the checks pass. See
``direction_calibration`` for the method.

``mode:=follow``. For ``follow_seconds`` the robot turns to face each
burst of clapping. This is the check that the calibration is right.

The turn is measured with the phone compass when it is running, and
with the base's own report otherwise.

To check the base alone first (positive must turn the robot LEFT):

    ros2 action send_goal /navigation/move_to \
        xlerobot_interfaces/action/MoveTo "{target_type: TURN, yaw_degrees: 30}"
"""

import json
import math
import os
from pathlib import Path
import sys
import tempfile
import threading
import time

from mlkdrg_control import direction_calibration as calibration
from mlkdrg_control.xvf_service import default_repo_dir
import rclpy
from rclpy.action import ActionClient
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu
from xlerobot_interfaces.action import MoveTo

COMPASS_FRESH_S = 1.0
BURST_SECONDS = 1.2   # follow: how long a burst is listened to
BURST_MIN_LOUD = 10   # follow: loud readings a burst needs
MIN_FOLLOW_TURN_DEG = 10.0


def yaw_degrees(q):
    """Return the yaw of a quaternion in degrees, counter-clockwise."""
    return math.degrees(math.atan2(
        2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    ))


class SoundProbe:
    """Read the array's direction and sound energy over USB."""

    def __init__(self, sound_dir, min_energy):
        sound_dir = Path(sound_dir)
        if not (sound_dir / 'control.py').exists():
            raise RuntimeError(
                f'sound_localization not found at {sound_dir}; set the '
                'sound_dir parameter to its folder'
            )
        sys.path[:0] = [str(sound_dir), str(sound_dir / 'vendor')]
        import control
        self.device = control.XVFControl()
        self.min_energy = min_energy

    def loud_angle(self):
        """Return the device angle in degrees, or None if it is quiet."""
        azimuths = self.device.read('AEC_AZIMUTH_VALUES')
        energy = self.device.read('AEC_SPENERGY_VALUES')
        # Index 3 is the beam the array has selected.
        if energy[3] <= self.min_energy:
            return None
        return math.degrees(azimuths[3]) % 360.0

    def collect(self, seconds):
        """Return the device angles of the loud readings in ``seconds``."""
        angles, end = [], time.monotonic() + seconds
        while time.monotonic() < end:
            angle = self.loud_angle()
            if angle is not None:
                angles.append(angle)
        return angles


def announce(text):
    """Print a prompt and ring the terminal bell."""
    print(f'\n\a{text}', flush=True)


class Calibrator(Node):
    """Turn the base and read the compass for the calibration."""

    def __init__(self):
        super().__init__('direction_calibrate')
        declare = self.declare_parameter
        declare('mode', 'calibrate')
        declare('sound_dir', str(default_repo_dir() / 'sound_localization'))
        declare('turn_deg', 60.0)
        declare('clap_seconds', 8.0)
        declare('follow_seconds', 90.0)
        declare('min_energy', calibration.MIN_ENERGY)
        self.compass = None  # (arrival time, yaw in degrees)
        self.create_subscription(
            Imu, '/phone/imu', self._on_compass, qos_profile_sensor_data
        )
        self.client = ActionClient(self, MoveTo, '/navigation/move_to')

    def _on_compass(self, message):
        self.compass = (time.monotonic(), yaw_degrees(message.orientation))

    def compass_yaw(self):
        """Return the compass yaw in degrees, or None without a compass."""
        compass = self.compass
        if compass and time.monotonic() - compass[0] <= COMPASS_FRESH_S:
            return compass[1]
        return None

    def turn(self, degrees):
        """Turn in place; return the base's own measure of the turn."""
        if not self.client.wait_for_server(timeout_sec=5.0):
            raise RuntimeError(
                '/navigation/move_to is not available; start '
                'task_manager.launch.py first'
            )
        goal = MoveTo.Goal(
            target_type='TURN', yaw_degrees=float(degrees),
            command_id=f'calibrate_{time.monotonic():.0f}',
        )
        finished = threading.Event()
        outcome = {}

        def on_result(future):
            outcome['result'] = future.result().result
            finished.set()

        def on_response(future):
            handle = future.result()
            if handle is None or not handle.accepted:
                finished.set()
                return
            handle.get_result_async().add_done_callback(on_result)

        self.client.send_goal_async(goal).add_done_callback(on_response)
        if not finished.wait(60.0):
            raise RuntimeError('the turn did not finish')
        result = outcome.get('result')
        if result is None:
            raise RuntimeError('the turn was rejected (is a task running?)')
        if not result.success:
            raise RuntimeError(
                f'the turn failed: {result.error} after '
                f'{result.turned_degrees:+.0f} deg'
            )
        return result.turned_degrees

    def measured_turn(self, degrees):
        """Turn and return the turn in degrees, by compass if there is one."""
        before = self.compass_yaw()
        reported = self.turn(degrees)
        time.sleep(1.0)
        after = self.compass_yaw()
        if before is None or after is None:
            print(f'  turned {reported:+.1f} deg (reported by the base, no compass)')
            return reported, None
        by_compass = calibration.wrap_deg(after - before)
        print(f'  turned {by_compass:+.1f} deg (compass); '
              f'the base reported {reported:+.1f} deg')
        return by_compass, reported

    def measure(self, probe, prompt):
        """Ask for clapping and return the device angle it came from."""
        seconds = float(self.get_parameter('clap_seconds').value)
        for attempt in range(3):
            announce(f'{prompt}\nNow clap continuously for {seconds:.0f} s.')
            angles = probe.collect(seconds)
            if len(angles) < calibration.MIN_SAMPLES:
                print(f'  only {len(angles)} valid readings: clap louder and '
                      'closer')
                continue
            centre, inliers = calibration.main_cluster(angles)
            print(f'  directions of {len(angles)} readings (deg): '
                  f'{calibration.histogram(angles)}')
            if len(inliers) < calibration.MIN_INLIER_FRACTION * len(angles):
                print('  directions are scattered (other sounds or echo?): '
                      'try again')
                continue
            print(f'  microphone angle {centre:.1f} deg'
                  f' ({len(inliers)}/{len(angles)} readings agree)')
            return centre
        raise RuntimeError('no clear direction after three attempts')

    def calibrate(self, probe):
        """Run the three-reading calibration and save it if it is sound."""
        turn_deg = float(self.get_parameter('turn_deg').value)
        front_compass = self.compass_yaw()
        front = self.measure(probe, 'Stand about 1 m straight in front of the robot.')
        announce(f'The robot will turn left {turn_deg:.0f} deg. Stay where you are.')
        time.sleep(3.0)
        turned, reported = self.measured_turn(turn_deg)
        after = self.measure(probe, 'Stay where you are (you are now on the robot\'s right).')
        announce('The robot will turn back. Stay where you are.')
        time.sleep(3.0)
        self.turn(-(reported if reported is not None else turned))
        back = self.measure(probe, 'Stay where you are (the robot faces you again).')

        result = calibration.solve(front, turned, after, back)
        if front_compass is not None:
            result['front_compass_yaw_enu_deg'] = front_compass
            result['front_compass_bearing_deg'] = (90.0 - front_compass) % 360
        result['min_energy'] = probe.min_energy
        print(f'\nZero: microphone {front:.1f} deg is straight ahead; '
              f'sign {result["sign"]:+d}; scale {result["scale"]:.2f}; '
              f'repeat error {result["repeat_error_deg"]:+.1f} deg')
        if result['problems']:
            for problem in result['problems']:
                print(f'  problem: {problem}')
            print('Not saved. Please calibrate again.')
            return
        self.save_offset(result['offset_deg'])
        calibration.save(result)
        print(f'Saved to {calibration.CALIBRATION_FILE}')

    def save_offset(self, offset_deg):
        """Store the offset where sound_localization's server reads it."""
        folder = Path(str(self.get_parameter('sound_dir').value))
        handle, temporary = tempfile.mkstemp(dir=folder, suffix='.tmp')
        with os.fdopen(handle, 'w') as stream:
            json.dump({'offset_deg': offset_deg % 360.0}, stream)
        os.replace(temporary, folder / 'orientation.json')

    def follow(self, probe):
        """Turn to face each burst of clapping for a limited time."""
        saved = calibration.load()
        if saved is None:
            raise RuntimeError('not calibrated yet; run mode:=calibrate')
        seconds = float(self.get_parameter('follow_seconds').value)
        announce(f'Following sound for {seconds:.0f} s: move, then clap for '
                 'about 2 s. '
                 'Do not clap while the robot turns.')
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            first = probe.loud_angle()
            if first is None:
                continue
            angles = [first] + probe.collect(BURST_SECONDS)
            if len(angles) < BURST_MIN_LOUD:
                continue
            centre, inliers = calibration.main_cluster(angles)
            if len(inliers) < calibration.MIN_INLIER_FRACTION * len(angles):
                print(f'  directions are scattered: {calibration.histogram(angles)}')
                continue
            yaw = calibration.relative_yaw_deg(
                centre, saved['front_device_deg'], int(saved['sign'])
            )
            if abs(yaw) < MIN_FOLLOW_TURN_DEG:
                print(f'  sound at {yaw:+.0f} deg: already ahead, not turning')
                time.sleep(0.5)
                continue
            print(f'  sound at {yaw:+.0f} deg (microphone {centre:.0f} deg): '
                  'turning')
            try:
                self.measured_turn(yaw)
            except RuntimeError as problem:
                print(f'  {problem}')
            # The motors are heard too; let them fall silent.
            time.sleep(1.0)

    def run(self):
        """Run the mode asked for."""
        probe = SoundProbe(
            str(self.get_parameter('sound_dir').value),
            float(self.get_parameter('min_energy').value),
        )
        time.sleep(1.0)  # the first compass readings
        if self.compass_yaw() is None:
            print('No compass data (/phone/imu): turn angles are those the '
                  'base reports.')
        mode = str(self.get_parameter('mode').value)
        if mode == 'follow':
            self.follow(probe)
        elif mode == 'calibrate':
            self.calibrate(probe)
        else:
            raise ValueError(f'unknown mode {mode!r}')


def main(args=None):
    """Run the direction calibration."""
    rclpy.init(args=args)
    node = Calibrator()

    def spin():
        try:
            rclpy.spin(node)
        except (KeyboardInterrupt, ExternalShutdownException):
            pass

    spinner = threading.Thread(target=spin, daemon=True)
    spinner.start()
    try:
        node.run()
    except (KeyboardInterrupt, EOFError):
        print('\nStopped.')
    except (RuntimeError, ValueError, OSError) as problem:
        print(f'\nCalibration failed: {problem}')
    finally:
        if rclpy.ok():
            rclpy.shutdown()
        # Let the spin thread leave ROS before the interpreter exits.
        spinner.join(2.0)


if __name__ == '__main__':
    main()
