import unittest

from chassis.keyboard_control import drive_loop, wheel_velocities


class WheelMixTests(unittest.TestCase):
    def test_forward_and_rotation_use_all_three_wheels(self):
        self.assertEqual(wheel_velocities(0.1, 0, 0), {
            "base_left_wheel": -1129,
            "base_back_wheel": 0,
            "base_right_wheel": 1129,
        })
        self.assertEqual(wheel_velocities(0, 0, 30), {
            "base_left_wheel": 853,
            "base_back_wheel": 853,
            "base_right_wheel": 853,
        })

    def test_combined_motion_scales_without_changing_ratios(self):
        commands = wheel_velocities(0.3, 0.2, 90, max_raw=1500)
        self.assertEqual(max(abs(value) for value in commands.values()), 1500)
        self.assertEqual(set(commands), {
            "base_left_wheel", "base_back_wheel", "base_right_wheel"
        })


class FakeBus:
    def __init__(self):
        self.writes = []

    def sync_write(self, register, values, normalize=False):
        self.writes.append((register, values.copy(), normalize))


class DriveLoopTests(unittest.TestCase):
    def test_terminal_eof_exits_after_stopping(self):
        bus = FakeBus()
        keys = iter(["i", ""])
        drive_loop(bus, lambda _: next(keys), clock=lambda: 0.0)
        self.assertEqual(bus.writes[-1][1], {
            "base_left_wheel": 0, "base_back_wheel": 0, "base_right_wheel": 0
        })

    def test_quit_stops_all_wheels(self):
        bus = FakeBus()
        keys = iter(["i", "q"])
        drive_loop(bus, lambda _: next(keys), clock=lambda: 0.0)
        self.assertNotEqual(bus.writes[0][1], dict.fromkeys(bus.writes[0][1], 0))
        self.assertEqual(bus.writes[-1], (
            "Goal_Velocity",
            {"base_left_wheel": 0, "base_back_wheel": 0, "base_right_wheel": 0},
            False,
        ))

    def test_inactivity_and_input_error_both_stop(self):
        bus = FakeBus()
        moments = iter([0.0, 0.3])
        events = iter(["j", None, KeyboardInterrupt()])

        def read_key(_):
            event = next(events)
            if isinstance(event, BaseException):
                raise event
            return event

        with self.assertRaises(KeyboardInterrupt):
            drive_loop(bus, read_key, clock=lambda: next(moments), pulse_seconds=0.2)
        zeros = {"base_left_wheel": 0, "base_back_wheel": 0, "base_right_wheel": 0}
        self.assertEqual(bus.writes[-2][1], zeros)
        self.assertEqual(bus.writes[-1][1], zeros)


if __name__ == "__main__":
    unittest.main()
