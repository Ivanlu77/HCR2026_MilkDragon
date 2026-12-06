"""Keep a handle to the arms so every LeRobot exit path stops them."""

import logging
from types import ModuleType

logger = logging.getLogger(__name__)


def run_with_cleanup(app: ModuleType, *, factories: ModuleType | None = None):
    """Run a LeRobot command and close constructed devices unconditionally."""
    created = []
    # Record exposes its device factories in the script module. Rollout builds
    # its context in lerobot.rollout.context, so allow that module to be passed
    # separately while keeping record's existing call unchanged.
    factories = factories or app
    robot_factory = factories.make_robot_from_config
    teleop_factory = factories.make_teleoperator_from_config

    def make_robot(config):
        robot = robot_factory(config)
        created.append(robot)
        return robot

    def make_teleop(config):
        teleop = teleop_factory(config)
        created.append(teleop)
        return teleop

    factories.make_robot_from_config = make_robot
    factories.make_teleoperator_from_config = make_teleop
    failed = False
    try:
        return app.main()
    except BaseException:
        failed = True
        raise
    finally:
        factories.make_robot_from_config = robot_factory
        factories.make_teleoperator_from_config = teleop_factory
        errors = []
        for device in reversed(created):
            try:
                device.disconnect()
            except Exception as exc:
                logger.exception("Could not disconnect %s", device)
                errors.append(exc)
        if errors and not failed:
            raise ExceptionGroup("Could not disconnect mixed-arm devices", errors)
