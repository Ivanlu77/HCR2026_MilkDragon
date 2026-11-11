"""Run from task_manager/: python -m unittest discover -s tests"""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent.parent / "voice")]

import base_turn  # noqa: E402
import direction_calibration as cal  # noqa: E402
from task_manager import TaskManager  # noqa: E402


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds


def simulated_turner(rate_scale=1.0, start=0.0):
    clock = FakeClock()
    controller = base_turn.SimulatedController(clock=clock, rate_scale=rate_scale)
    controller.theta = start
    return base_turn.BaseTurner(controller, clock=clock, sleep=clock.sleep), controller, clock


class TurnRateTests(unittest.TestCase):
    def test_capped_at_max_and_floored_at_min(self):
        self.assertAlmostEqual(base_turn.turn_rate(math.pi), base_turn.MAX_RATE)
        self.assertAlmostEqual(base_turn.turn_rate(-0.01), -base_turn.MIN_RATE)

    def test_sign_follows_the_error(self):
        self.assertGreater(base_turn.turn_rate(0.2), 0)
        self.assertLess(base_turn.turn_rate(-0.2), 0)


class BaseTurnerTests(unittest.TestCase):
    def test_left_turn_reaches_the_target_and_stops(self):
        turner, controller, _ = simulated_turner()
        turned = turner.turn(math.radians(90))
        self.assertLess(abs(math.degrees(turned) - 90), math.degrees(base_turn.TOLERANCE) + 1)
        self.assertEqual(controller.w, 0.0)

    def test_right_turn_across_plus_minus_180(self):
        turner, controller, _ = simulated_turner(start=math.radians(-170))
        turned = turner.turn(math.radians(-60))
        self.assertLess(abs(math.degrees(turned) + 60), math.degrees(base_turn.TOLERANCE) + 1)
        self.assertAlmostEqual(math.degrees(controller.theta) % 360, 130, delta=4)

    def test_slow_base_still_gets_there(self):
        turner, _, _ = simulated_turner(rate_scale=0.5)
        self.assertAlmostEqual(math.degrees(turner.turn(math.radians(45))), 45, delta=4)

    def test_stuck_base_times_out_and_stops_the_wheels(self):
        turner, controller, clock = simulated_turner(rate_scale=0.0)
        with self.assertRaises(base_turn.TurnTimeout):
            turner.turn(math.radians(90))
        self.assertEqual(controller.w, 0.0)
        self.assertLess(clock.t, math.radians(90) / base_turn.MAX_RATE + base_turn.TIMEOUT_MARGIN + 1)


class CalibrationTests(unittest.TestCase):
    def test_counter_clockwise_device(self):
        # Robot turns left 90: the user moves to the robot's right, so a CCW device angle drops by 90.
        result = cal.solve(front_deg=200, turned_deg=90, after_turn_deg=110, back_deg=201)
        self.assertEqual(result["sign"], 1)
        self.assertAlmostEqual(result["offset_deg"], 160)
        self.assertAlmostEqual(result["scale"], 1.0)
        self.assertEqual(result["problems"], [])

    def test_clockwise_device_gets_sign_minus_one(self):
        result = cal.solve(front_deg=200, turned_deg=90, after_turn_deg=290)
        self.assertEqual(result["sign"], -1)

    def test_change_across_zero(self):
        result = cal.solve(front_deg=10, turned_deg=88, after_turn_deg=280)
        self.assertEqual(result["sign"], 1)
        self.assertAlmostEqual(result["direction_change_deg"], -90)

    def test_calibrated_angles_match_the_robot_frame(self):
        result = cal.solve(front_deg=200, turned_deg=90, after_turn_deg=290)
        to_robot = lambda device: result["sign"] * cal.wrap_deg(device + result["offset_deg"])
        self.assertAlmostEqual(to_robot(200), 0)
        self.assertAlmostEqual(to_robot(290), -90)  # user on the robot's right

    def test_wrong_size_change_and_poor_repeat_are_reported(self):
        result = cal.solve(front_deg=200, turned_deg=90, after_turn_deg=170, back_deg=240)
        self.assertEqual(len(result["problems"]), 2)

    def test_no_change_is_an_error(self):
        with self.assertRaises(ValueError):
            cal.solve(front_deg=200, turned_deg=90, after_turn_deg=200)

    def test_circular_mean_and_spread_across_zero(self):
        self.assertAlmostEqual(cal.wrap_deg(cal.circular_mean_deg([350, 10])), 0, places=6)
        self.assertAlmostEqual(cal.spread_deg([350, 10]), 10, places=6)

    def test_main_cluster_ignores_a_few_outliers(self):
        readings = [198, 202, 205, 199, 201, 203, 20, 95]   # two stray readings, as in a noisy lab
        centre, inliers = cal.main_cluster(readings)
        self.assertAlmostEqual(centre, 201, delta=2)
        self.assertEqual(len(inliers), 6)

    def test_main_cluster_across_zero(self):
        centre, inliers = cal.main_cluster([355, 358, 2, 5, 180])
        self.assertAlmostEqual(cal.wrap_deg(centre), 0, delta=1)
        self.assertEqual(len(inliers), 4)

    def test_two_equal_clusters_do_not_pass_the_agreement_check(self):
        readings = [10, 12, 14, 190, 192, 194]
        _, inliers = cal.main_cluster(readings)
        self.assertLess(len(inliers) / len(readings), cal.MIN_INLIER_FRACTION)

    def test_histogram(self):
        self.assertEqual(cal.histogram([185, 200, 359, 0]), "0-30:1 180-210:2 330-360:1")

    def test_save_and_load_sign(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "c.json"
            self.assertIsNone(cal.load_sign(path))
            cal.save(cal.solve(200, 90, 290), path)
            self.assertEqual(cal.load_sign(path), -1)


class RecordingTurner:
    def __init__(self, error=None):
        self.calls, self.error = [], error

    def turn(self, yaw):
        self.calls.append(yaw)
        if self.error:
            raise self.error
        return yaw


def plan(*actions, understood=True):
    steps = [SimpleNamespace(action=a) for a in actions]
    return SimpleNamespace(understood=understood, steps=steps,
                           model_dump=lambda: {"understood": understood, "steps": list(actions)})


class TaskManagerTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.log = Path(self.dir.name) / "run.jsonl"
        self.stops = []
        self.turner = RecordingTurner()
        self.manager = TaskManager(self.turner, lambda: self.stops.append(1), self.log)

    def tearDown(self):
        self.dir.cleanup()

    def records(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def test_full_task_is_logged_with_the_alignment_check(self):
        m = self.manager
        m.on_event("wake", event={"has_doa": True}, turn_to=math.radians(60))
        m.turn(math.radians(60))
        m.on_event("listening")
        m.on_event("command", text="turn off the light", plan=plan("go_to_table"),
                   user_direction=SimpleNamespace(yaw_rad=math.radians(-4), confidence=0.9))
        events = [r["event"] for r in self.records()]
        self.assertEqual(events, ["wake", "turn_start", "turn_done", "listening", "command", "execute"])
        command = next(r for r in self.records() if r["event"] == "command")
        self.assertAlmostEqual(command["user_after_turn_deg"], -4.0)
        self.assertEqual(m.state, "IDLE")
        self.assertEqual(m.task, 1)

    def test_small_turn_is_skipped(self):
        self.assertEqual(self.manager.turn(math.radians(5)), 0.0)
        self.assertEqual(self.turner.calls, [])
        self.assertEqual(self.records()[-1]["event"], "turn_skipped")

    def test_stop_stops_the_base(self):
        self.manager.on_event("command", text="stop", plan=plan("stop"), user_direction=None)
        self.assertEqual(self.stops, [1])
        self.assertIn("stopped", [r["event"] for r in self.records()])

    def test_failed_turn_is_logged_and_raised(self):
        manager = TaskManager(RecordingTurner(base_turn.TurnTimeout("stuck")), lambda: None, self.log)
        with self.assertRaises(base_turn.TurnTimeout):
            manager.turn(math.radians(90))
        self.assertEqual(self.records()[-1]["event"], "turn_failed")

    def test_no_command_returns_to_idle(self):
        self.manager.on_event("wake", event={}, turn_to=None)
        self.manager.on_event("no_command")
        self.assertEqual(self.manager.state, "IDLE")


if __name__ == "__main__":
    unittest.main()
