"""Hardware-free checks for closed-loop pan takeover and synchronous handoff."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from commands.act_multi_alignment import (
    AlignmentConfig, PanGuardController, StopAlignmentController, make_alignment_engine,
)


class AlignmentControllerTests(unittest.TestCase):
    def config(self, **overrides):
        return AlignmentConfig(image_sign=overrides.pop("image_sign", 1), stop_seconds=.2,
                               stop_epsilon=.01, **overrides)

    def run_to_pause(self, controller, act, predict, reset):
        for now in (0., .1, .2, .31):
            result = controller.step([10, 20, 30], act, predict, reset, now=now)
        return result

    def test_holds_other_targets_and_uses_only_predictor_until_centered(self):
        events, calls = [], {"act": 0, "head": 0, "reset": 0}
        detections = iter([(.75, .95), (.60, .95), (.51, .95)])
        def act():
            calls["act"] += 1
            return [10, 20, 30] if calls["reset"] == 0 else [11, 22, 33]
        def predict():
            calls["head"] += 1
            return next(detections)
        def reset(): calls["reset"] += 1
        controller = StopAlignmentController(self.config(), 1, 3, lambda event, **kw: events.append(event))
        result = self.run_to_pause(controller, act, predict, reset)
        self.assertEqual(calls, {"act": 3, "head": 1, "reset": 1})
        self.assertEqual(result[0::2], [10, 30])
        self.assertAlmostEqual(result[1], 17.0)
        held = controller.step([10, 17.0, 30], act, predict, reset, now=.4)
        self.assertEqual(held, result)
        self.assertEqual(calls["head"], 1)
        result = controller.step([10, 17.0, 30], act, predict, reset, now=.52)
        self.assertAlmostEqual(result[1], 14.0)
        self.assertEqual(calls["act"], 3)
        result = controller.step([10, 14.0, 30], act, predict, reset, now=.73)
        self.assertEqual(result, [11, 22, 33])
        self.assertEqual(calls, {"act": 4, "head": 3, "reset": 2})
        self.assertIn("alignment_complete", events)

    def test_pan_sign_is_image_response_not_arm_direction(self):
        for sign, expected in ((1, 17.0), (-1, 23.0)):
            controller = StopAlignmentController(self.config(image_sign=sign), 1, 3)
            result = self.run_to_pause(controller, lambda: [10, 20, 30], lambda: (.75, .99), lambda: None)
            self.assertAlmostEqual(result[1], expected)

    def test_absence_does_not_take_over_and_predictor_is_rate_limited(self):
        calls = []
        controller = StopAlignmentController(self.config(), 1, 3)
        predict = lambda: (calls.append(1) or (.8, .2))
        self.run_to_pause(controller, lambda: [10, 20, 30], predict, lambda: self.fail("unexpected reset"))
        controller.step([10, 20, 30], lambda: [10, 20, 30], predict, lambda: None, now=.4)
        self.assertEqual(controller.mode, "act")
        self.assertEqual(len(calls), 1)

    def test_moving_measurements_or_commands_prevent_stop_trigger(self):
        for moving_state in (True, False):
            controller = StopAlignmentController(self.config(), 1, 3)
            for i in range(20):
                state = [10, 20+i*.009 if moving_state else 20, 30]
                command = [10, 20 if moving_state else 20+i*.009, 30]
                controller.step(state, lambda: command, lambda: self.fail("motion incorrectly classified as stop"), lambda: None, now=i*.1)

    def test_centered_pause_is_handled_once_until_act_moves(self):
        calls = []
        controller = StopAlignmentController(self.config(), 1, 3)
        predict = lambda: (calls.append(1) or (.5+5/224, .99))
        self.run_to_pause(controller, lambda: [10, 20, 30], predict, lambda: None)
        for now in (.4, .7, 1., 1.5):
            controller.step([10, 20, 30], lambda: [10, 20, 30], predict, lambda: None, now=now)
        self.assertEqual(len(calls), 1)
        self.assertFalse(controller.armed)
        controller.step([10, 22, 30], lambda: [10, 22, 30], predict, lambda: None, now=1.6)
        self.assertTrue(controller.armed)

    def test_loss_timeout_and_offset_faults_do_not_resume_act(self):
        for options, expected in (({"lost_seconds": .2}, "lost"),
                                  ({"max_seconds": .2}, "timed out"),
                                  ({"max_offset": .1}, "offset")):
            controller = StopAlignmentController(self.config(**options), 1, 3)
            self.run_to_pause(controller, lambda: [10, 20, 30], lambda: (.75, .99), lambda: None)
            result = controller.step([10, 17.0, 30], lambda: self.fail("ACT resumed on fault"),
                                     lambda: (.75, .1), lambda: None, now=.6)
            self.assertIsNone(result)
            self.assertIn(expected, controller.fault.lower())

    def test_sign_is_required_only_when_alignment_is_enabled(self):
        with patch.dict(os.environ, {"ALIGN_ON_STOP": "0"}, clear=True):
            self.assertIsNone(AlignmentConfig.from_environment())
        with patch.dict(os.environ, {"ALIGN_ON_STOP": "1"}, clear=True):
            with self.assertRaisesRegex(ValueError, "ALIGN_IMAGE_SIGN"):
                AlignmentConfig.from_environment()


class AlignmentEngineTests(unittest.TestCase):
    def test_head_only_takeover_and_fresh_act_forward_on_handoff(self):
        import commands
        import numpy as np
        import torch
        class Policy:
            name = "act_multi"
            config = SimpleNamespace(use_amp=False, task_names=["Pick the vial"], task_indices=[2], default_task_index=2)
            _object_box_head = SimpleNamespace(camera="observation.images.right_wrist")
            _object_task_mapping = {2: "vial"}
            def __init__(self): self.queue = []; self.forwards = 0; self.heads = 0
            def reset(self): self.queue.clear()
            def select_action(self, observation):
                if not self.queue:
                    self.forwards += 1
                    self.queue = [torch.tensor([[0., 2.]])] * 100
                return self.queue.pop(0)
            def predict_object(self, observation, object_name):
                self.heads += 1
                assert set(observation) == {"observation.images.right_wrist", "task", "robot_type"}
                return {"bbox_xywh": torch.tensor([[.75 if self.heads == 1 else .5, .5, .1, .1]]),
                        "presence_probability": torch.tensor([.99])}
        class Processor:
            def reset(self): pass
            def __call__(self, value): return value
        robot = SimpleNamespace(supports_position_hold=True, configure_position_hold=lambda: None, robot_type="fake")
        policy = Policy()
        keys = ["right_shoulder_pan.pos", "other.pos"]
        fake_trace_module = SimpleNamespace(_action_trace=None)
        with patch.object(commands, "mixed_rollout", fake_trace_module, create=True):
            engine = make_alignment_engine(AlignmentConfig(1, stop_seconds=.2), policy=policy, robot_wrapper=robot,
                preprocessor=Processor(), postprocessor=Processor(), ordered_action_keys=keys,
                dataset_features={"observation.state": {"names": list(reversed(keys))}},
                task="Pick the vial", device="cpu", fps=30)
            frame = {"observation.state": np.array([2., 0.], dtype=np.float32),
                     "observation.images.right_wrist": np.zeros((28, 28, 3), dtype=np.uint8)}
            for now in (0., .1, .2, .31):
                with patch("commands.act_multi_alignment.time.monotonic", return_value=now):
                    action = engine.get_action(frame)
            self.assertEqual(policy.forwards, 1)
            self.assertEqual(policy.heads, 1)
            self.assertEqual(action[1], 2)
            self.assertAlmostEqual(float(action[0]), -3., places=6)
            frame["observation.state"][1] = -3.
            with patch("commands.act_multi_alignment.time.monotonic", return_value=.52):
                action = engine.get_action(frame)
            self.assertEqual(policy.forwards, 2)  # a fresh forward, not an old queued action
            self.assertEqual(policy.heads, 2)
            self.assertEqual(action.tolist(), [0., 2.])


class PanGuardControllerTests(unittest.TestCase):
    def controller(self, **overrides):
        config = AlignmentConfig(image_sign=overrides.pop("image_sign", 1), mode="pan_guard", **overrides)
        return PanGuardController(config, 1, 3)

    def test_adjusts_only_fresh_act_pan_without_resets_or_accumulation(self):
        controller = self.controller()
        calls = {"act": 0, "head": 0}
        detections = iter([None, (.75, .99), (.5, .99)])
        def act():
            calls["act"] += 1
            return [calls["act"], 98+calls["act"], -calls["act"]]
        def predict():
            calls["head"] += 1
            return next(detections)
        def reset(): self.fail("The output guard must not reset ACT")
        self.assertEqual(controller.step([10, 20, 30], act, predict, reset, now=0), [1, 99, -1])
        result = controller.step([11, 20, 31], act, predict, reset, now=.21)
        self.assertEqual(result[0::2], [2, -2])
        self.assertAlmostEqual(result[1], 97.0)  # fresh ACT pan 100 minus visual adjustment 3
        result = controller.step([12, 19.9, 32], act, predict, reset, now=.25)
        self.assertEqual(result[0::2], [3, -3])
        self.assertAlmostEqual(result[1], 98.0)  # ACT pan advances even between detector updates
        self.assertEqual(calls, {"act": 3, "head": 2})
        result = controller.step([13, 17.0, 33], act, predict, reset, now=.42)
        self.assertEqual(result, [4, 102.0, -4])  # centered: unmodified current ACT target
        self.assertEqual(calls, {"act": 4, "head": 3})

    def test_launcher_scale_adjustment_stays_small_relative_to_each_act_output(self):
        controller = self.controller(image_sign=-1, max_step=.3, max_speed=1.5, max_offset=5.)
        for index in range(10):
            policy_action = [1., -20.-index, 2.]
            original = policy_action.copy()
            output = controller.step([10, 40, 30], lambda: policy_action, lambda: (.75, .99),
                                     lambda: self.fail("unexpected reset"), now=index*.01)
            self.assertAlmostEqual(output[1] - policy_action[1], .3)
            self.assertEqual(output[0::2], policy_action[0::2])
            self.assertEqual(policy_action, original)

    def test_pixel_gain_sign_reference_width_and_step_speed_limits(self):
        cases = (
            ({}, .5+6/224, 96.75),  # ACT pan 99 plus reference correction -2.25
            ({"image_sign": -1}, .5+6/224, 101.25),
            ({"pixel_width": 640}, .5+6/640, 96.75),
            ({"max_step": .1}, .75, 98.9),
            ({"max_speed": .25}, .75, 98.95),
            ({"max_offset": .1}, .75, 98.9),
        )
        for options, x, expected in cases:
            with self.subTest(options=options):
                controller = self.controller(**options)
                result = controller.step([10, 20, 30], lambda: [40, 99, 60],
                                         lambda: (x, .99), lambda: self.fail("unexpected reset"), now=0)
                self.assertAlmostEqual(result[1], expected)
                self.assertEqual(result[0::2], [40, 60])

    def test_reference_80_pixel_error_converges_in_bounded_steps_in_both_modes(self):
        # Idealized camera response follows the user's approximate 80 px / 30 deg reference.
        # This checks controller integration and bounds, not physical robot behavior.
        for controller_class, mode in ((PanGuardController, "pan_guard"), (StopAlignmentController, "stop")):
            with self.subTest(mode=mode):
                config = AlignmentConfig(1, mode=mode)
                controller = controller_class(config, 1, 3)
                pan, desired_pan = -20., -50.
                observed_errors = []
                def predict():
                    error_px = (pan - desired_pan) / (30 / 80)
                    observed_errors.append(error_px)
                    return (.5 + error_px / 224, .99)
                for tick in range(80):
                    action = controller.step([1, pan, 2], lambda: [100, pan, -100],
                                             predict, lambda: None, now=tick*.21)
                    self.assertIsNone(controller.fault)
                    self.assertIsNotNone(action)
                    self.assertLessEqual(abs(action[1] - pan), 3. + 1e-6)
                    self.assertEqual(action[0::2], [100, -100])
                    pan = action[1]
                    if observed_errors and abs(observed_errors[-1]) <= config.tolerance_px:
                        break
                else:
                    self.fail("Reference correction did not converge")
                self.assertEqual(observed_errors[0], 80.)
                self.assertLessEqual(abs(pan - desired_pan), 5 * (30 / 80))
                self.assertLess(tick*.21, config.max_seconds)
                if mode == "stop":
                    self.assertEqual(controller.mode, "act")

    def test_no_detection_or_low_confidence_passes_act_through_before_activation(self):
        for detection in (None, (.75, .79)):
            controller = self.controller()
            for now in (0, .21, 10.):
                result = controller.step([10, 20, 30], lambda: [40, 99, 60],
                                         lambda: detection, lambda: self.fail("unexpected reset"), now=now)
                self.assertEqual(result, [40, 99, 60])
                self.assertIsNone(controller.fault)

    def test_centered_detection_passes_act_pan_and_guard_has_no_alignment_timeout(self):
        controller = self.controller(max_seconds=.1)
        for now in (0, .21, .42):
            result = controller.step([10, 20, 30], lambda: [40, 99, 60], lambda: (.5+5/224, .99),
                                     lambda: self.fail("unexpected reset"), now=now)
            self.assertEqual(result, [40, 99, 60])
        self.assertIsNone(controller.fault)

    def test_detection_loss_passes_current_act_through_and_reacquisition_adjusts_act(self):
        for lost_detection in (None, (.75, .2)):
            with self.subTest(detection=lost_detection):
                controller = self.controller()
                events = []
                controller.emit = lambda event, **fields: events.append(event)
                reset = lambda: self.fail("Detection loss must not reset ACT")
                controller.step([10, 20, 30], lambda: [40, 99, 60], lambda: (.75, .99), reset, now=0)
                # ACT may move far from the measured pose when detection first started.
                for index, now in enumerate((.21, .5, 1.01, 10., 20.)):
                    expected = [41+index, 99+index, 61+index]
                    result = controller.step([10, 80, 30], lambda: expected,
                                             lambda: lost_detection, reset, now=now)
                    self.assertEqual(result, expected)
                    self.assertIsNone(controller.fault)
                    self.assertEqual(controller.pan_adjustment, 0.)
                    self.assertEqual(controller.mode, "act")
                self.assertEqual(events.count("pan_guard_released"), 1)
                result = controller.step([10, 80, 30], lambda: [50, 120, 70], lambda: (.75, .99), reset, now=20.21)
                self.assertEqual(result, [50, 117., 70])  # current ACT pan 120 minus 3
                self.assertEqual(controller.pan_adjustment, -3.)
                self.assertIsNone(controller.fault)
                self.assertEqual(events.count("pan_guard_start"), 2)

    def test_invalid_predictions_fault_but_offset_clamps_deviation_from_act(self):
        for detection in ((float("nan"), .99), (.5, float("inf")), (1.1, .99), (.5, -1)):
            with self.subTest(detection=detection):
                controller = self.controller()
                self.assertIsNone(controller.step([10, 20, 30], lambda: self.fail("ACT on invalid detection"),
                                                 lambda: detection, lambda: None, now=0))
                self.assertIn("Invalid", controller.fault)
        controller = self.controller(max_offset=.1)
        result = controller.step([10, 20, 30], lambda: [10, 120, 30],
                                 lambda: (.75, .99), lambda: None, now=0)
        self.assertAlmostEqual(result[1], 119.9)
        self.assertIsNone(controller.fault)
        controller = self.controller()
        controller.step([10, 20, 30], lambda: [10, 20, 30], lambda: (.5, .99), lambda: None, now=0)
        self.assertEqual(controller.step([10, 56, 30], lambda: [10, 123, 30],
                                         lambda: self.fail("unexpected head"), lambda: None, now=.01), [10, 123, 30])
        self.assertIsNone(controller.fault)


class PanGuardEngineTests(unittest.TestCase):
    def test_guard_is_applied_after_action_postprocessing_and_keeps_act_queue(self):
        import commands
        import numpy as np
        import torch
        class Policy:
            name = "act_multi"
            config = SimpleNamespace(use_amp=False, task_names=["Pick the vial"], task_indices=[2], default_task_index=2)
            _object_box_head = SimpleNamespace(camera="observation.images.right_wrist")
            _object_task_mapping = {2: "vial"}
            def __init__(self): self.actions = 0; self.heads = 0; self.resets = 0; self.presence = .99
            def reset(self): self.resets += 1
            def select_action(self, observation):
                self.actions += 1
                return torch.tensor([[99., float(self.actions)]])
            def predict_object(self, observation, object_name):
                self.heads += 1
                assert object_name == "vial"
                return {"bbox_xywh": torch.tensor([[.75, .5, .1, .1]]),
                        "presence_probability": torch.tensor([self.presence])}
        class Processor:
            def reset(self): pass
            def __call__(self, value): return value
        class Postprocessor(Processor):
            def __call__(self, value): return value * 10  # simulate conversion to driver units
        policy = Policy()
        keys = ["right_shoulder_pan.pos", "other.pos"]
        robot = SimpleNamespace(supports_position_hold=True, configure_position_hold=lambda: None, robot_type="fake")
        with patch.object(commands, "mixed_rollout", SimpleNamespace(_action_trace=None), create=True):
            engine = make_alignment_engine(AlignmentConfig(1, mode="pan_guard"), policy=policy,
                robot_wrapper=robot, preprocessor=Processor(), postprocessor=Postprocessor(),
                ordered_action_keys=keys, dataset_features={"observation.state": {"names": list(reversed(keys))}},
                task="Pick the vial", device="cpu", fps=30)
            self.assertIsInstance(engine.controller, PanGuardController)
            frame = {"observation.state": np.array([2., 20.], dtype=np.float32),
                     "observation.images.right_wrist": np.zeros((28, 28, 3), dtype=np.uint8)}
            for now, other in ((0, 10.), (.1, 20.), (.21, 30.)):
                with patch("commands.act_multi_alignment.time.monotonic", return_value=now):
                    action = engine.get_action(frame)
                self.assertAlmostEqual(float(action[0]), 987.0, places=5)  # postprocessed ACT 990 minus 3
                self.assertEqual(float(action[1]), other)
            self.assertEqual((policy.actions, policy.heads, policy.resets), (3, 2, 0))
            self.assertTrue(engine.dispatch_allowed())
            policy.presence = .1
            frame["observation.state"][1] = 60
            for now, other in ((.42, 40.), (2., 50.)):
                with patch("commands.act_multi_alignment.time.monotonic", return_value=now):
                    action = engine.get_action(frame)
                self.assertEqual(action.tolist(), [990., other])
                self.assertFalse(engine.failed)
                self.assertTrue(engine.dispatch_allowed())
            policy.presence = .99
            with patch("commands.act_multi_alignment.time.monotonic", return_value=2.21):
                action = engine.get_action(frame)
            self.assertEqual(action.tolist(), [987., 60.])
            self.assertEqual(engine.controller.pan_adjustment, -3.)
            self.assertEqual(policy.resets, 0)
            frame["observation.state"][1] = 96
            with patch("commands.act_multi_alignment.time.monotonic", return_value=2.22):
                action = engine.get_action(frame)
            self.assertEqual(action.tolist(), [987., 70.])
            self.assertFalse(engine.failed)
            policy.presence = 1.1  # invalid prediction still blocks dispatch
            with patch("commands.act_multi_alignment.time.monotonic", return_value=2.42):
                self.assertIsNone(engine.get_action(frame))
            self.assertTrue(engine.failed)
            self.assertFalse(engine.dispatch_allowed())


class AlignmentLauncherTests(unittest.TestCase):
    def test_alignment_dry_run_defaults_image_sign_and_rejects_invalid_override(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps({"type": "act_multi", "num_tasks": 1,
                "task_indices": [2], "task_names": ["Pick the vial"]}))
            (root / "model.safetensors").touch()
            head = root / "head.pt"
            head.touch()
            launcher = Path(__file__).resolve().parents[1] / "infer_dual_act_multi.sh"
            env = {key: value for key, value in os.environ.items() if not key.startswith("ALIGN_")}
            env.update(PYTHON_BIN=sys.executable, OBJECT_HEAD_PATH=str(head))
            command = ["bash", str(launcher), str(root), "2", "--align-on-stop", "--dry-run"]
            invalid = subprocess.run(command, env={**env, "ALIGN_IMAGE_SIGN": "0"}, capture_output=True, text=True)
            self.assertNotEqual(invalid.returncode, 0)
            self.assertIn("ALIGN_IMAGE_SIGN", invalid.stderr)
            valid = subprocess.run(command, env=env, capture_output=True, text=True)
            self.assertEqual(valid.returncode, 0, valid.stderr)
            self.assertIn("image response sign=-1", valid.stdout)
            self.assertIn("--interpolation_multiplier=1", valid.stdout)
            self.assertIn("--policy.object_head_path=", valid.stdout)

    def test_pan_guard_selection_and_validation_without_hardware(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps({"type": "act_multi", "num_tasks": 1,
                "task_indices": [2], "task_names": ["Pick the vial"]}))
            (root / "model.safetensors").touch()
            head = root / "head.pt"
            head.touch()
            launcher = Path(__file__).resolve().parents[1] / "infer_dual_act_multi.sh"
            env = {key: value for key, value in os.environ.items()
                   if not key.startswith("ALIGN_") and key not in ("VISUAL_PAN_GUARD", "OBJECT_HEAD_PATH")}
            env.update(PYTHON_BIN=sys.executable)
            command = ["bash", str(launcher), str(root), "2", "--dry-run"]
            def launch(*args, **overrides):
                return subprocess.run([*command, *args], env={**env, **overrides}, capture_output=True, text=True)
            default_sign = launch("--visual-pan-guard", OBJECT_HEAD_PATH=str(head))
            self.assertEqual(default_sign.returncode, 0, default_sign.stderr)
            self.assertIn("image response sign=-1", default_sign.stdout)
            bundled_head = launch("--visual-pan-guard", ALIGN_IMAGE_SIGN="1")
            self.assertEqual(bundled_head.returncode, 0, bundled_head.stderr)
            self.assertIn("commands/weights/act_multi_object_head.pt", bundled_head.stdout)
            missing_head = launch("--visual-pan-guard", ALIGN_IMAGE_SIGN="1", OBJECT_HEAD_PATH="/missing/object_head.pt")
            self.assertNotEqual(missing_head.returncode, 0)
            self.assertIn("OBJECT_HEAD_PATH", missing_head.stderr)
            valid = launch("--visual-pan-guard", ALIGN_IMAGE_SIGN="-1", OBJECT_HEAD_PATH=str(head))
            self.assertEqual(valid.returncode, 0, valid.stderr)
            self.assertIn("Visual pan guard enabled", valid.stdout)
            self.assertIn("--interpolation_multiplier=1", valid.stdout)
            self.assertIn("gain=0.375 units/px, max step=0.3, max speed=5 units/s, max offset=5", valid.stdout)
            by_env = launch(VISUAL_PAN_GUARD="true", ALIGN_IMAGE_SIGN="1", OBJECT_HEAD_PATH=str(head),
                            ALIGN_PAN_KP="0.1", ALIGN_MAX_STEP="0.4", ALIGN_MAX_SPEED="2", ALIGN_MAX_OFFSET="10")
            self.assertEqual(by_env.returncode, 0, by_env.stderr)
            self.assertIn("Visual pan guard enabled", by_env.stdout)
            self.assertIn("image response sign=1", by_env.stdout)
            self.assertIn("gain=0.1 units/px, max step=0.4, max speed=2 units/s, max offset=10", by_env.stdout)
            conflict = launch("--visual-pan-guard", "--align-on-stop", ALIGN_IMAGE_SIGN="1", OBJECT_HEAD_PATH=str(head))
            self.assertNotEqual(conflict.returncode, 0)
            self.assertIn("Choose only one", conflict.stderr)
            disabled = launch()
            self.assertEqual(disabled.returncode, 0, disabled.stderr)
            self.assertNotIn("--interpolation_multiplier=1", disabled.stdout)

    def test_guard_configuration_rejects_bad_sign_rate_or_enable_value(self):
        cases = (
            ({"VISUAL_PAN_GUARD": "maybe"}, "VISUAL_PAN_GUARD"),
            ({"VISUAL_PAN_GUARD": "1", "ALIGN_IMAGE_SIGN": "0"}, "ALIGN_IMAGE_SIGN"),
        )
        for env, message in cases:
            with patch.dict(os.environ, env, clear=True), self.assertRaisesRegex(ValueError, message):
                AlignmentConfig.from_environment()
        with patch.dict(os.environ, {"VISUAL_PAN_GUARD": "1", "ALIGN_IMAGE_SIGN": "1", "ALIGN_HZ": "31"}, clear=True):
            config = AlignmentConfig.from_environment()
            self.assertEqual(config.mode, "pan_guard")
            with self.assertRaisesRegex(ValueError, "FPS"):
                config.validate(30)


if __name__ == "__main__":
    unittest.main()
