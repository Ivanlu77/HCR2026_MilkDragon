"""Hardware-free dataset endpoint summaries and completion/dispatch integration checks."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from commands.act_multi_completion import CompletionConfig, CompletionEndController, completion_inference
from commands.act_multi_end_states import EndStateRanges, EndStateTarget

NAMES = ("right_shoulder_pan.pos", "right_gripper.pos")


def write_ranges(directory):
    path = Path(directory) / "end_ranges.json"
    path.write_text(json.dumps({
        "format": "act_multi_end_state_ranges_v1", "runtime_feature": "observation.state", "state_names": NAMES,
        "tasks": {"2": {"task_index": 2, "task_name": "Pick", "episode_count": 2,
                         "state": {"min": [20., 48.], "max": [22., 52.]}},
                  "3": {"task_index": 3, "task_name": "Other", "episode_count": 1,
                         "state": {"min": [100., 48.], "max": [102., 52.]}}},
    }))
    return path


class EndStateSummaryTests(unittest.TestCase):
    def test_summary_uses_last_frame_of_every_episode_and_keeps_tasks_and_features_separate(self):
        import pandas as pd
        from commands.summarize_act_multi_end_states import summarize, write_report
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "meta").mkdir()
            (root / "data/chunk-000").mkdir(parents=True)
            info = {"total_episodes": 3, "total_frames": 6, "fps": 30,
                    "features": {key: {"names": list(NAMES)} for key in ("action", "observation.state")}}
            (root / "meta/info.json").write_text(json.dumps(info))
            pd.DataFrame({"task_index": [2, 3]}, index=pd.Index(["Pick", "Other"], name="task")).to_parquet(root / "meta/tasks.parquet")
            rows = []
            for episode, task, end in ((0, 2, [20., 48.]), (1, 2, [22., 52.]), (2, 3, [100., 50.])):
                for frame in (0, 1):
                    state = [0., 0.] if frame == 0 else end
                    rows.append({"episode_index": episode, "frame_index": frame, "index": episode*2+frame,
                                 "task_index": task, "task_complete": frame == 0, "stage_index": frame,
                                 "observation.state": state, "action": [value+10 for value in state]})
            # Episodes straddle files and input ordering is intentionally shuffled.
            pd.DataFrame(rows[::2]).to_parquet(root / "data/chunk-000/file-000.parquet")
            pd.DataFrame(list(reversed(rows[1::2]))).to_parquet(root / "data/chunk-000/file-001.parquet")
            summary = summarize(root)
            self.assertEqual(summary["total_episodes"], 3)
            self.assertEqual(summary["tasks"]["2"]["state"]["min"], [20., 48.])
            self.assertEqual(summary["tasks"]["2"]["state"]["max"], [22., 52.])
            self.assertEqual(summary["tasks"]["2"]["action"]["min"], [30., 58.])
            self.assertEqual(summary["tasks"]["3"]["state"]["min"], [100., 50.])
            self.assertEqual(summary["tasks"]["2"]["endpoints_task_complete_true"], 0)
            self.assertEqual(summary["tasks"]["2"]["episodes_with_completion_label"], 2)
            self.assertEqual([row["frame_index"] for row in summary["episode_endpoints"]], [1, 1, 1])
            report = root / "report.html"
            write_report(summary, report)
            self.assertIn("Task 2: Pick", report.read_text())
            self.assertTrue(all(len(item["sha256"]) == 64 for item in summary["source_files"]))

    def test_range_loader_reorders_names_and_rejects_missing_mismatched_or_corrupt_ranges(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_ranges(directory)
            ranges = EndStateRanges(path)
            self.assertEqual(ranges.for_task(2, NAMES[::-1], "Pick").lower, (48., 20.))
            for index, names, task in ((5, NAMES, ""), (2, ["bad.pos"], ""), (2, NAMES, "Other")):
                with self.assertRaises(ValueError):
                    ranges.for_task(index, names, task)
            saved = json.loads(path.read_text())
            saved["tasks"]["2"]["state"]["min"] = [30., 48.]
            path.write_text(json.dumps(saved))
            with self.assertRaisesRegex(ValueError, "min <= max"):
                EndStateRanges(path)


class CompletionControllerTests(unittest.TestCase):
    def controller(self, **options):
        target = EndStateTarget(2, "Pick", NAMES, (20., 48.), (22., 52.), 2)
        return CompletionEndController(CompletionConfig(**options), NAMES, target)

    def test_initial_pose_is_not_the_stop_reference_and_range_alone_cannot_stop(self):
        controller = self.controller()
        for now in (0., .21, .42, .95):
            self.assertFalse(controller.step([20, 50], lambda: .1, now=now))
        self.assertFalse(controller.confirmed)
        controller.reset()
        controller.step([0, 50], lambda: .1, now=0)
        for now in (.21, .42, .63):
            self.assertFalse(controller.step([4, 50], lambda: .9, now=now))
        self.assertTrue(controller.confirmed)
        # Returning to the first observed state cannot satisfy the dataset end test.
        self.assertFalse(controller.step([0, 50], lambda: .1, now=1.5))
        self.assertIsNone(controller.near_since)
        controller.step([20, 50], lambda: .1, now=1.71)
        self.assertTrue(controller.step([20, 50], lambda: .1, now=2.22))
        self.assertEqual(controller.outcome, "complete_in_end_range")

    def test_three_fresh_positives_latch_and_stop_after_end_hold_between_head_samples(self):
        controller = self.controller()
        statuses = []
        controller.emit = lambda event, **fields: statuses.append((event, fields))
        controller.step([0, 50], lambda: .1, now=0)
        controller.step([4, 50], lambda: .9, now=.21)
        self.assertEqual(controller.consecutive, 1)
        controller.step([4, 50], lambda: self.fail("head ran faster than configured frequency"), now=.22)
        controller.step([4, 50], lambda: .1, now=.42)
        self.assertEqual(controller.consecutive, 0)
        for now in (.63, .84):
            self.assertFalse(controller.step([4, 50], lambda: .8, now=now))
            self.assertFalse(controller.confirmed)
        controller.step([4, 50], lambda: .8, now=1.05)
        self.assertTrue(controller.confirmed)
        self.assertEqual(controller.outcome, "confirmed_end_not_reached")
        for now in (1.10, 1.31, 1.52):
            self.assertFalse(controller.step([20, 50], lambda: .1, now=now))
        self.assertTrue(controller.step([20, 50], lambda: self.fail("unexpected head update"), now=1.60))
        self.assertEqual(statuses[-1][0], "completion_status")
        self.assertTrue(statuses[-1][1]["end_trigger"])
        self.assertTrue(statuses[-1][1]["in_end_range"])
        self.assertEqual(statuses[-1][1]["consecutive"], 3)
        self.assertEqual(statuses[-1][1]["required_count"], 3)
        self.assertTrue(controller.step([0, 0], lambda: self.fail("head ran after success"), now=2))

    def test_already_at_dataset_end_still_requires_confirmation_and_hold_not_departure(self):
        controller = self.controller()
        for now in (0., .21, .42, .63):
            self.assertFalse(controller.step([20, 50], lambda: .9, now=now))
        self.assertTrue(controller.confirmed)
        self.assertTrue(controller.step([20, 50], lambda: .9, now=.95))

    def test_all_actuators_margins_and_continuous_hold_are_required(self):
        controller = self.controller(count=1)
        controller.step([0, 50], lambda: .1, now=0)
        controller.step([4, 50], lambda: .9, now=.21)
        controller.step([20, 58], lambda: .1, now=.42)
        self.assertIsNone(controller.near_since)  # gripper > max 52 plus margin 5
        controller.step([20, 54], lambda: .1, now=.63)
        self.assertEqual(controller.near_since, .63)
        controller.step([25.1, 54], lambda: .1, now=.84)  # pan > max 22 plus margin 3
        self.assertIsNone(controller.near_since)
        controller.step([20, 54], lambda: .1, now=1.05)
        self.assertFalse(controller.step([20, 54], lambda: .1, now=1.45))
        self.assertTrue(controller.step([20, 54], lambda: .1, now=1.56))
        exact = self.controller(count=1, joint_margin=0, gripper_margin=0)
        self.assertFalse(exact.step([22.1, 50], lambda: .9, now=0))
        self.assertIsNone(exact.near_since)
        exact.step([22, 52], lambda: .9, now=.21)
        self.assertTrue(exact.step([20, 48], lambda: .9, now=.72))

    def test_reset_and_task_range_change_clear_old_confirmation(self):
        controller = self.controller(count=1)
        controller.step([0, 50], lambda: .9, now=0)
        self.assertTrue(controller.confirmed)
        controller.reset()
        self.assertEqual(controller.outcome, "completion_not_confirmed")
        other = EndStateTarget(3, "Other", NAMES, (100., 48.), (102., 52.), 1)
        controller.set_target(other)
        controller.step([20, 50], lambda: .9, now=1)
        self.assertTrue(controller.confirmed)
        self.assertIsNone(controller.near_since)  # previous task's end pose does not match new task

    def test_invalid_measurements_predictions_and_configuration_are_rejected(self):
        for state in ([0], [float("nan"), 50]):
            with self.assertRaises(ValueError):
                self.controller().step(state, lambda: .9, now=0)
        for value in (float("nan"), float("inf"), -1, 1.1):
            with self.assertRaises(ValueError):
                self.controller().step([0, 50], lambda: value, now=0)
        for options in ({"count": 0}, {"count": 2.5}, {"threshold": 0}, {"hz": 0},
                        {"joint_margin": -1}, {"end_seconds": float("inf")}):
            with self.assertRaises(ValueError):
                CompletionConfig(**options).validate()
        with self.assertRaisesRegex(ValueError, "FPS"):
            CompletionConfig(hz=31).validate(30)
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(CompletionConfig.from_environment())
        with patch.dict(os.environ, {"STOP_ON_COMPLETE_END": "yes", "COMPLETE_COUNT": "3", "COMPLETE_END_JOINT_MARGIN": "0"}, clear=True):
            self.assertEqual(CompletionConfig.from_environment().joint_margin, 0)
        with patch.dict(os.environ, {"STOP_ON_COMPLETE_RETURN": "1", "COMPLETE_RETURN_TOL": "2"}, clear=True):
            self.assertEqual(CompletionConfig.from_environment().joint_margin, 2)


class CompletionEngineTests(unittest.TestCase):
    def make_inputs(self):
        import numpy as np
        import torch
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        config = CompletionConfig(end_ranges_path=str(write_ranges(directory.name)))
        cameras = ["observation.images.left_wrist", "observation.images.head", "observation.images.right_wrist"]
        class Policy:
            name = "act_multi"
            config = SimpleNamespace(use_amp=False, use_task_complete_head=True, image_features=cameras,
                                     task_names=["Pick", "Other"], task_indices=[2, 3], default_task_index=2)
            _object_box_head = SimpleNamespace(camera=cameras[-1])
            _object_task_mapping = {2: "vial", 3: "vial"}
            def __init__(self):
                self.queue = []
                self.forwards = self.actions = self.heads = self.resets = 0
                self.probability = .1
            def reset(self): self.queue.clear(); self.resets += 1
            def select_action(self, observation):
                self.actions += 1
                if not self.queue:
                    self.forwards += 1
                    # Predicting an end-range action must not stop before the measured robot arrives.
                    self.queue = [torch.tensor([[20., 50.]])] * 100
                return self.queue.pop(0)
            def predict_task_completion(self, observation):
                self.heads += 1
                assert set(cameras).issubset(observation)
                assert "observation.state" not in observation
                return torch.tensor([self.probability])
            def predict_object(self, observation, object_name):
                return {"bbox_xywh": torch.tensor([[.5, .5, .1, .1]]), "presence_probability": torch.tensor([.99])}
        class Processor:
            def reset(self): pass
            def __call__(self, value): return value
        policy = Policy()
        robot = SimpleNamespace(supports_position_hold=True, configure_position_hold=lambda: None, robot_type="fake")
        kwargs = dict(policy=policy, robot_wrapper=robot, preprocessor=Processor(), postprocessor=Processor(),
                      ordered_action_keys=list(NAMES), dataset_features={"observation.state": {"names": list(reversed(NAMES))}},
                      task="Pick", device="cpu", fps=30, shutdown_event=Event())
        frame = {key: np.zeros((28, 28, 3), dtype=np.uint8) for key in cameras}
        frame["observation.state"] = np.array([50., 0.], dtype=np.float32)
        return policy, kwargs, frame, config

    def test_dispatch_uses_measured_end_state_not_initial_pose_or_action_prediction(self):
        import commands
        from lerobot.inference.dispatch import dispatch_tick
        from lerobot.inference.factory import SyncInferenceConfig
        import lerobot.rollout.context as context
        from lerobot.utils import ActionInterpolator
        policy, kwargs, frame, config = self.make_inputs()
        events, sent, holds = [], [], []
        trace = SimpleNamespace(write=lambda event, **fields: events.append((event, fields)))
        original = context.create_inference_engine
        with patch.object(commands, "mixed_rollout", SimpleNamespace(_action_trace=trace), create=True), \
             completion_inference(config), self.assertLogs("commands.act_multi_completion", level="INFO") as printed:
            engine = context.create_inference_engine(SyncInferenceConfig(), **kwargs)
            interpolator = ActionInterpolator(multiplier=1)
            for now, pan in ((0., 0.), (.21, 4.), (.42, 4.), (.63, 4.), (.70, 20.), (.95, 20.), (1.21, 20.)):
                frame["observation.state"][1] = pan
                policy.probability = .9 if 0 < now <= .63 else .1
                with patch("commands.act_multi_completion.time.monotonic", return_value=now):
                    result = dispatch_tick(engine, interpolator, frame, send=lambda action: sent.append(action), hold=lambda: holds.append(True))
            self.assertIsNone(result)
            self.assertEqual(len(sent), 6)
            self.assertEqual(policy.forwards, 1)
            self.assertEqual(policy.resets, 0)
            self.assertEqual(policy.heads, 6)
            self.assertTrue(kwargs["shutdown_event"].is_set())
            self.assertFalse(engine.dispatch_allowed())
            self.assertFalse(engine.failed)
            self.assertTrue(holds)
            self.assertTrue(interpolator.needs_new_action())
            engine.stop()
            first = next(fields for event, fields in events if event == "completion_run_start")
            self.assertEqual(first["positions"], {NAMES[0]: 0., NAMES[1]: 50.})
            self.assertEqual(events[-1][1]["outcome"], "complete_in_end_range")
        self.assertTrue(any("stacked_complete=0/3" in line and "end_trigger=OFF" in line for line in printed.output))
        self.assertTrue(any("stacked_complete=3/3" in line and "in_end_range=OFF" in line for line in printed.output))
        self.assertTrue(any("in_end_range=ON" in line and "end_trigger=ON" in line for line in printed.output))
        self.assertIs(context.create_inference_engine, original)

    def test_pan_mode_composition_preserves_confirmation_and_switches_task_bounds(self):
        import commands
        from commands.act_multi_alignment import AlignmentConfig, alignment_inference
        from lerobot.inference.factory import SyncInferenceConfig
        import lerobot.rollout.context as context
        for mode in ("pan_guard", "stop"):
            with self.subTest(mode=mode):
                policy, kwargs, frame, config = self.make_inputs()
                with patch.object(commands, "mixed_rollout", SimpleNamespace(_action_trace=None), create=True), \
                     alignment_inference(AlignmentConfig(1, mode=mode)), completion_inference(config):
                    engine = context.create_inference_engine(SyncInferenceConfig(), **kwargs)
                    for now, pan in ((0., 0.), (.21, 4.), (.42, 4.), (.63, 4.)):
                        frame["observation.state"][1] = pan
                        policy.probability = .1 if now == 0 else .9
                        with patch("commands.act_multi_completion.time.monotonic", return_value=now):
                            self.assertIsNotNone(engine.get_action(frame))
                    self.assertTrue(engine.completion_controller.confirmed)
                    engine._reset_act()
                    self.assertTrue(engine.completion_controller.confirmed)
                    engine.set_task("Other")
                    frame["observation.state"][1] = 20.
                    with patch("commands.act_multi_completion.time.monotonic", return_value=.84):
                        self.assertIsNotNone(engine.get_action(frame))
                    self.assertEqual(engine.completion_controller.target.task_index, 3)
                    self.assertEqual(engine.completion_controller.lower[0], 97.)
                    self.assertFalse(engine.completion_controller.confirmed)
                    self.assertEqual(engine.completion_controller.consecutive, 1)
                    self.assertIsNone(engine.completion_controller.near_since)
                    self.assertFalse(kwargs["shutdown_event"].is_set())


class CompletionLauncherTests(unittest.TestCase):
    def test_opt_in_aliases_and_pre_hardware_range_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = {"type": "act_multi", "num_tasks": 1, "task_indices": [2], "task_names": ["Pick"],
                      "use_task_complete_head": True, "action_feature_names": list(NAMES)}
            path = root / "config.json"
            path.write_text(json.dumps(config))
            (root / "model.safetensors").touch()
            launcher = Path(__file__).resolve().parents[1] / "infer_dual_act_multi.sh"
            env = {key: value for key, value in os.environ.items() if not key.startswith(("ALIGN_", "COMPLETE_", "STOP_ON_COMPLETE", "VISUAL_PAN"))}
            env.update(PYTHON_BIN=sys.executable, COMPLETE_END_RANGES_PATH=str(write_ranges(root)),
                       LEFT_ARM_PORT="/missing", RIGHT_ARM_PORT="/missing")
            def launch(*args, selector="2", **overrides):
                return subprocess.run(["bash", str(launcher), str(root), selector, "--dry-run", *args],
                                      env={**env, **overrides}, capture_output=True, text=True)
            disabled = launch()
            self.assertEqual(disabled.returncode, 0, disabled.stderr)
            self.assertNotIn("--interpolation_multiplier=1", disabled.stdout)
            enabled = launch("--stop-on-complete-end")
            self.assertEqual(enabled.returncode, 0, enabled.stderr)
            self.assertIn("3 consecutive predictions >=0.8 at 5 Hz", enabled.stdout)
            self.assertIn("End-state ranges:", enabled.stdout)
            self.assertEqual(enabled.stdout.count("--interpolation_multiplier=1"), 1)
            self.assertNotIn("--policy.object_head_path=", enabled.stdout)
            alias = launch("--stop-on-complete-return")
            self.assertEqual(alias.returncode, 0, alias.stderr)
            by_env = launch(STOP_ON_COMPLETE_RETURN="true", COMPLETE_COUNT="5")
            self.assertEqual(by_env.returncode, 0, by_env.stderr)
            self.assertIn("5 consecutive predictions", by_env.stdout)
            for overrides in ({"COMPLETE_COUNT": "0"}, {"COMPLETE_HZ": "31"}, {"COMPLETE_END_JOINT_MARGIN": "-1"},
                              {"COMPLETE_END_RANGES_PATH": "/missing/ranges.json"}):
                self.assertNotEqual(launch("--stop-on-complete-end", **overrides).returncode, 0)
            self.assertNotEqual(launch(STOP_ON_COMPLETE_END="maybe").returncode, 0)
            config["task_names"] = ["Wrong task"]
            path.write_text(json.dumps(config))
            self.assertIn("task name", launch("--stop-on-complete-end").stderr)
            config["task_names"] = ["Pick"]
            config["action_feature_names"] = ["bad.pos"]
            path.write_text(json.dumps(config))
            self.assertIn("joint names", launch("--stop-on-complete-end").stderr)
            config["use_task_complete_head"] = False
            path.write_text(json.dumps(config))
            self.assertIn("use_task_complete_head", launch("--stop-on-complete-end").stderr)


if __name__ == "__main__":
    unittest.main()
