"""Register the dual SO101 robot and leader before starting LeRobot teleop."""

from commands import mixed_so  # noqa: F401
from commands.mixed_entrypoint import run_with_cleanup
import lerobot.scripts.lerobot_teleoperate as app


if __name__ == "__main__":
    run_with_cleanup(app)
