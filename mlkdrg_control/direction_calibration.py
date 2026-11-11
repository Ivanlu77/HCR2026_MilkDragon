"""
Line up the microphone's directions with the base's turns.

No ROS imports.

The mic array reports an angle in its own frame: its 0 deg is wherever
the board's 0 happens to point, and its angle may grow clockwise or
counter-clockwise depending on how it is mounted. The base turns
counter-clockwise for a positive yaw. Calibration finds the two numbers
that line them up, using the base itself as the reference:

1. The user stands in front of the robot and claps: that device angle
   becomes 0 (the offset).
2. The robot turns left by an angle measured with the compass. The user,
   who has not moved, is now on the robot's right, so their angle must
   have gone negative by the same amount. If the device angle went up
   instead, the sign is -1.
3. The robot turns back and the user claps again: this angle should
   match step 1 (repeatability check).

After that, a sound at device angle ``a`` is at
``sign * wrap(a - front)`` degrees from the robot's front, left positive
(:func:`relative_yaw_deg`), which is the turn that faces it.

Only readings taken while the array measures real sound energy are used
(:data:`MIN_ENERGY`). The array's own speech flag is not enough: in a
quiet room it is often set with no energy at all, and the angle then
jumps at random.

A new calibration is stored in :data:`CALIBRATION_FILE`, on this
machine only. The project's standard calibration is
``config/direction_calibration.json`` in the repository; it is used when
this machine has none of its own. To make a new calibration the
standard, copy the file over it and commit.
"""

from datetime import datetime
import json
import math
from pathlib import Path

CALIBRATION_FILE = (
    Path.home() / '.ros' / 'mlkdrg_direction_calibration.json'
)
TURN = math.radians(90)
MIN_SAMPLES = 5
# Readings within this of the main cluster's centre count as the user.
CLUSTER_DEG = 20
# At least this share of readings must agree; the rest is noise or echo.
MIN_INLIER_FRACTION = 0.6
SCALE_RANGE = (0.6, 1.4)  # measured angle change / base turn
MAX_REPEAT_DEG = 20
# AEC_SPENERGY_VALUES of the selected beam above which a reading counts
# as a real sound. Silence reads 0; claps at 1 m read 1e6 to 3e7.
MIN_ENERGY = 1e5
# The same for speech, which is quieter: 3e4 to 5e6 at 1 to 2 m.
MIN_SPEECH_ENERGY = 2e4
STANDARD_NAME = 'direction_calibration.json'


def wrap_deg(angle):
    """Wrap degrees to [-180, 180)."""
    return (angle + 180.0) % 360.0 - 180.0


def circular_mean_deg(angles):
    """Return the circular mean of angles in degrees, in [0, 360)."""
    s = sum(math.sin(math.radians(a)) for a in angles)
    c = sum(math.cos(math.radians(a)) for a in angles)
    return math.degrees(math.atan2(s, c)) % 360.0


def spread_deg(angles):
    """Return the largest distance of a reading from the circular mean."""
    mean = circular_mean_deg(angles)
    return max(abs(wrap_deg(a - mean)) for a in angles)


def main_cluster(angles, width=CLUSTER_DEG):
    """
    Return the largest group of readings within ``width`` of each other.

    The result is ``(centre, inliers)``; centre is the circular mean of
    the inliers. A few readings from noise, an echo or the mic briefly
    picking another source fall outside and are ignored.
    """
    best = max(
        angles,
        key=lambda a: sum(abs(wrap_deg(b - a)) <= width for b in angles),
    )
    inliers = [b for b in angles if abs(wrap_deg(b - best)) <= width]
    centre = circular_mean_deg(inliers)
    inliers = [b for b in angles if abs(wrap_deg(b - centre)) <= width]
    return circular_mean_deg(inliers), inliers


def histogram(angles, bin_deg=30):
    """Return readings per sector, e.g. ``'180-210:7 210-240:2'``."""
    counts = {}
    for a in angles:
        start = int(a % 360 // bin_deg * bin_deg)
        counts[start] = counts.get(start, 0) + 1
    return ' '.join(
        f'{s}-{s + bin_deg}:{n}' for s, n in sorted(counts.items())
    )


def solve(front_deg, turned_deg, after_turn_deg, back_deg=None):
    """
    Work out the offset and sign from the calibration readings.

    ``front_deg``, ``after_turn_deg`` and ``back_deg`` are device angles
    in degrees. ``turned_deg`` is the measured base turn in degrees,
    counter-clockwise positive. Returns ``offset_deg`` (add it to the
    device angle so the front reads 0), ``sign``, and checks.
    """
    change = wrap_deg(after_turn_deg - front_deg)
    if abs(change) < 1e-6:
        raise ValueError(
            'the direction did not change when the robot turned'
        )
    # The user should appear to move opposite to the turn.
    sign = -1 if (change > 0) == (turned_deg > 0) else 1
    scale = abs(change) / abs(turned_deg)
    result = {
        'offset_deg': (-front_deg) % 360.0,
        'sign': sign,
        'front_device_deg': front_deg,
        'after_turn_device_deg': after_turn_deg,
        'base_turn_deg': turned_deg,
        'direction_change_deg': change,
        'scale': scale,
        'problems': [],
    }
    if not SCALE_RANGE[0] <= scale <= SCALE_RANGE[1]:
        result['problems'].append(
            f'direction changed {abs(change):.0f} deg for a '
            f'{abs(turned_deg):.0f} deg turn'
        )
    if back_deg is not None:
        result['repeat_error_deg'] = wrap_deg(back_deg - front_deg)
        if abs(result['repeat_error_deg']) > MAX_REPEAT_DEG:
            result['problems'].append(
                'back at the start the direction was '
                f'{result["repeat_error_deg"]:+.0f} deg off'
            )
    return result


def relative_yaw_deg(device_deg, front_device_deg, sign):
    """Return where a sound is from the robot's front, left positive."""
    return sign * wrap_deg(device_deg - front_device_deg)


def standard_files():
    """Return where the project's standard calibration may be found."""
    # In the source tree (also what a symlink install resolves to).
    found = [Path(__file__).resolve().parents[1] / 'config' / STANDARD_NAME]
    try:
        from ament_index_python.packages import get_package_share_directory
        share = Path(get_package_share_directory('mlkdrg_control'))
        found.append(share / 'config' / STANDARD_NAME)
    except Exception:  # noqa: B902  not installed, or run without ROS
        pass
    return found


def load(path=None):
    """
    Return a calibration as a dict, or None if there is none.

    With no ``path``: this machine's own calibration if it has one, else
    the project's standard. The dict gets a ``'source'`` entry saying
    which file it came from.
    """
    paths = [path] if path else [CALIBRATION_FILE, *standard_files()]
    for candidate in paths:
        try:
            data = json.loads(Path(candidate).read_text())
            int(data['sign'])
            float(data['front_device_deg'])
            float(data['offset_deg'])
        except (OSError, ValueError, KeyError, TypeError):
            continue
        data['source'] = str(candidate)
        return data
    return None


def load_sign(path=None):
    """Return the calibrated sign, or None if not calibrated yet."""
    data = load(path)
    return None if data is None else int(data['sign'])


def save(result, path=CALIBRATION_FILE):
    """Write the calibration result as JSON."""
    data = {
        **result,
        'calibrated_at': datetime.now().isoformat(timespec='seconds'),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + '\n')
