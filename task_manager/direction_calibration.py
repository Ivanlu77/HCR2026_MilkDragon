"""Line up the microphone's directions with the base's turns.

The mic array reports an angle in its own frame: its 0 deg is wherever the board's 0 happens to point, and its angle
may grow clockwise or counter-clockwise depending on how it is mounted. The base turns counter-clockwise for a
positive yaw. Calibration finds the two numbers that line them up, using the base itself as the reference:

1. The user stands in front of the robot and speaks: that device angle becomes 0 (the offset).
2. The robot turns left by a known angle. The user, who has not moved, is now on the robot's right, so their angle
   must have gone negative by the same amount. If the device angle went up instead, the sign is -1.
3. The robot turns back and the user speaks again: this angle should match step 1 (repeatability check).

The offset is stored by sound_localization's server (orientation.json); the sign is stored here.
"""
import json
import math
from datetime import datetime
from pathlib import Path

CALIBRATION_FILE = Path(__file__).resolve().parent / "direction_calibration.json"
TURN = math.radians(90)
MIN_SAMPLES = 5
CLUSTER_DEG = 20         # readings within this of the main cluster's centre count as the user
MIN_INLIER_FRACTION = 0.6  # at least this share of readings must agree; the rest is noise or echo
SCALE_RANGE = (0.6, 1.4)  # measured angle change / base turn
MAX_REPEAT_DEG = 20


def wrap_deg(angle):
    return (angle + 180.0) % 360.0 - 180.0


def circular_mean_deg(angles):
    s = sum(math.sin(math.radians(a)) for a in angles)
    c = sum(math.cos(math.radians(a)) for a in angles)
    return math.degrees(math.atan2(s, c)) % 360.0


def spread_deg(angles):
    """Largest distance of a reading from the circular mean."""
    mean = circular_mean_deg(angles)
    return max(abs(wrap_deg(a - mean)) for a in angles)


def main_cluster(angles, width=CLUSTER_DEG):
    """The largest group of readings within width of each other.

    Returns (centre, inliers): centre is the circular mean of the inliers. A few readings from noise, an echo or
    the mic briefly picking another source fall outside and are ignored."""
    best = max(angles, key=lambda a: sum(abs(wrap_deg(b - a)) <= width for b in angles))
    inliers = [b for b in angles if abs(wrap_deg(b - best)) <= width]
    centre = circular_mean_deg(inliers)
    inliers = [b for b in angles if abs(wrap_deg(b - centre)) <= width]
    return circular_mean_deg(inliers), inliers


def histogram(angles, bin_deg=30):
    """Readings per bin_deg sector, e.g. '180-210:7 210-240:2', for showing what the mic heard."""
    counts = {}
    for a in angles:
        start = int(a % 360 // bin_deg * bin_deg)
        counts[start] = counts.get(start, 0) + 1
    return " ".join(f"{s}-{s + bin_deg}:{n}" for s, n in sorted(counts.items()))


def solve(front_deg, turned_deg, after_turn_deg, back_deg=None):
    """front_deg/after_turn_deg/back_deg: device angles (deg). turned_deg: measured base turn (deg, CCW +).

    Returns offset_deg (add to the device angle so the front reads 0), sign, and checks."""
    change = wrap_deg(after_turn_deg - front_deg)
    if abs(change) < 1e-6:
        raise ValueError("the direction did not change when the robot turned")
    sign = -1 if (change > 0) == (turned_deg > 0) else 1  # user should appear to move opposite to the turn
    scale = abs(change) / abs(turned_deg)
    result = {
        "offset_deg": (-front_deg) % 360.0,
        "sign": sign,
        "front_device_deg": front_deg,
        "after_turn_device_deg": after_turn_deg,
        "base_turn_deg": turned_deg,
        "direction_change_deg": change,
        "scale": scale,
        "problems": [],
    }
    if not SCALE_RANGE[0] <= scale <= SCALE_RANGE[1]:
        result["problems"].append(f"direction changed {abs(change):.0f} deg for a {abs(turned_deg):.0f} deg turn")
    if back_deg is not None:
        result["repeat_error_deg"] = wrap_deg(back_deg - front_deg)
        if abs(result["repeat_error_deg"]) > MAX_REPEAT_DEG:
            result["problems"].append(f"back at the start the direction was {result['repeat_error_deg']:+.0f} deg off")
    return result


def load_sign(path=CALIBRATION_FILE):
    """The calibrated sign, or None if not calibrated yet."""
    try:
        return int(json.loads(Path(path).read_text())["sign"])
    except (OSError, ValueError, KeyError):
        return None


def save(result, path=CALIBRATION_FILE):
    data = {**result, "calibrated_at": datetime.now().isoformat(timespec="seconds")}
    Path(path).write_text(json.dumps(data, indent=2) + "\n")
