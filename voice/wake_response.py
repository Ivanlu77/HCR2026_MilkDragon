"""What happens on a wake word: build the wake event, answer and turn at the same time, then allow the command."""
import math
import threading
import time
import uuid
from datetime import datetime, timezone


def build_wake_event(wake_word, direction, frame_id):
    """interaction.wake from the interface spec. direction is a xvf_client.Direction or None."""
    tag = uuid.uuid4().hex[:8]
    return {
        "type": "interaction.wake",
        "task_id": None,
        "command_id": f"wake_{tag}",
        "stamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wake_word": wake_word,
        "has_doa": direction is not None,
        "doa_yaw_rad": direction.yaw_rad if direction else None,
        "doa_frame_id": frame_id,
        "doa_confidence": direction.confidence if direction else 0.0,
        "capture_id": f"capture_{tag}",
    }


class SimulatedTurn:
    """Stands in for the base until it is connected: takes as long as the turn would, moves nothing."""

    def __init__(self, speed_deg_s=60.0):
        self.speed_deg_s = speed_deg_s

    def turn(self, yaw_rad):
        degrees = math.degrees(yaw_rad)
        print(f"  [turn] simulated: {degrees:+.0f} deg")
        time.sleep(abs(degrees) / self.speed_deg_s)
        print("  [turn] finished")


class WakeResponse:
    """Runs the turn alongside the acknowledgement. done() is true once both have finished."""

    def __init__(self, ack_end, turner=None, yaw_rad=None):
        self.ack_end = ack_end
        self.turn_finished = threading.Event()
        if turner is None or yaw_rad is None:
            self.turn_finished.set()
        else:
            threading.Thread(target=self._turn, args=(turner, yaw_rad), daemon=True).start()

    def _turn(self, turner, yaw_rad):
        try:
            turner.turn(yaw_rad)
        except Exception as e:  # a failed turn must not stop the robot listening for the command
            print(f"  [turn] failed: {e}")
        finally:
            self.turn_finished.set()

    def done(self, now):
        return now >= self.ack_end and self.turn_finished.is_set()
