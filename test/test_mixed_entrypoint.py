"""The local entrypoint must close arms even when LeRobot exits early."""

from types import SimpleNamespace
import unittest


class MixedEntrypointTest(unittest.TestCase):
    def test_disconnects_both_devices_when_application_fails(self):
        from commands.mixed_entrypoint import run_with_cleanup

        class Device:
            def __init__(self):
                self.closed = False

            def disconnect(self):
                self.closed = True

        robot = Device()
        leader = Device()
        app = SimpleNamespace()
        app.make_robot_from_config = lambda _: robot
        app.make_teleoperator_from_config = lambda _: leader
        original_robot_factory = app.make_robot_from_config
        original_teleop_factory = app.make_teleoperator_from_config

        def fail_after_connecting():
            app.make_teleoperator_from_config(None)
            app.make_robot_from_config(None)
            raise RuntimeError("recording failed")

        app.main = fail_after_connecting
        with self.assertRaisesRegex(RuntimeError, "recording failed"):
            run_with_cleanup(app)

        self.assertTrue(robot.closed)
        self.assertTrue(leader.closed)
        self.assertIs(app.make_robot_from_config, original_robot_factory)
        self.assertIs(app.make_teleoperator_from_config, original_teleop_factory)
