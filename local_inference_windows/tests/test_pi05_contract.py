import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from local_inference_windows.policy import Pi05Policy, load_dataset_features, validate_pi05_contract


class Pi05ContractTests(unittest.TestCase):
    def setUp(self):
        self.base = {
            "type": "pi05",
            "input_features": {
                "observation.images.base_0_rgb": {"type": "VISUAL", "shape": [3, 224, 224]},
                "observation.images.left_wrist_0_rgb": {"type": "VISUAL", "shape": [3, 224, 224]},
                "observation.images.right_wrist_0_rgb": {"type": "VISUAL", "shape": [3, 224, 224]},
                "observation.state": {"type": "STATE", "shape": [32]},
            },
            "output_features": {"action": {"type": "ACTION", "shape": [32]}},
        }
        self.pre = {"steps": [{"registry_name": "normalizer_processor", "config": {"features": {}}}]}
        self.post = {"steps": [{"registry_name": "unnormalizer_processor", "config": {"features": {}}}]}
        self.features = {
            "observation.state": {"shape": [6], "names": [
                "shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
                "wrist_flex.pos", "wrist_roll.pos", "gripper.pos",
            ]},
            "action": {"shape": [6], "names": [
                "shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
                "wrist_flex.pos", "wrist_roll.pos", "gripper.pos",
            ]},
            "observation.images.head": {"shape": [480, 640, 3]},
            "observation.images.wrist": {"shape": [480, 640, 3]},
        }

    def test_base_model_is_rejected_before_robot_control(self):
        with self.assertRaisesRegex(ValueError, "six.*action|action.*six"):
            validate_pi05_contract(self.base, self.features, self.pre, self.post)

    def test_matching_finetuned_contract_is_accepted(self):
        config = copy.deepcopy(self.base)
        config["input_features"] = {
            "observation.images.head": {"type": "VISUAL", "shape": [3, 480, 640]},
            "observation.images.wrist": {"type": "VISUAL", "shape": [3, 480, 640]},
            "observation.state": {"type": "STATE", "shape": [6]},
        }
        config["output_features"]["action"]["shape"] = [6]
        pre = copy.deepcopy(self.pre)
        post = copy.deepcopy(self.post)
        next(s for s in pre["steps"] if s["registry_name"] == "normalizer_processor")["config"]["features"] = {
            "observation.state": {"q01": [0] * 6}
        }
        next(s for s in post["steps"] if s["registry_name"] == "unnormalizer_processor")["config"]["features"] = {
            "action": {"q01": [0] * 6}
        }
        validate_pi05_contract(config, self.features, pre, post)

    def test_missing_action_statistics_is_rejected(self):
        config = copy.deepcopy(self.base)
        config["input_features"] = {
            "observation.images.head": {"type": "VISUAL", "shape": [3, 480, 640]},
            "observation.images.wrist": {"type": "VISUAL", "shape": [3, 480, 640]},
            "observation.state": {"type": "STATE", "shape": [6]},
        }
        config["output_features"]["action"]["shape"] = [6]
        with self.assertRaisesRegex(ValueError, "statistics"):
            validate_pi05_contract(config, self.features, self.pre, self.post)

    def test_padded_dataset_joint_vector_is_rejected(self):
        config = copy.deepcopy(self.base)
        config["input_features"] = {
            "observation.images.head": {"type": "VISUAL", "shape": [3, 480, 640]},
            "observation.images.wrist": {"type": "VISUAL", "shape": [3, 480, 640]},
            "observation.state": {"type": "STATE", "shape": [6]},
        }
        config["output_features"]["action"]["shape"] = [6]
        padded = copy.deepcopy(self.features)
        padded["action"]["shape"] = [12]
        with self.assertRaisesRegex(ValueError, "six SO-101 joints"):
            validate_pi05_contract(config, padded, self.pre, self.post)

    def test_loads_only_local_dataset_feature_metadata(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            meta = Path(directory) / "meta"
            meta.mkdir()
            (meta / "info.json").write_text(json.dumps({"features": self.features}), encoding="utf-8")
            self.assertEqual(load_dataset_features(directory), self.features)

    def test_predict_chunk_passes_two_rgb_images_state_and_task(self):
        class Model:
            def predict_action_chunk(self, batch):
                self.batch = batch
                return torch.ones(1, 50, 6)

        adapter = Pi05Policy.__new__(Pi05Policy)
        adapter.model = Model()
        adapter.preprocess = lambda frame: frame
        adapter.postprocess = lambda chunk: chunk
        image = np.zeros((2, 3, 3), dtype=np.uint8)
        actions = adapter.predict_chunk(image, image, [0.0] * 6, "pick up the vial", 15)
        self.assertEqual(len(actions), 15)
        self.assertEqual(actions[0], [1.0] * 6)
        self.assertEqual(adapter.model.batch["task"], "pick up the vial")
        self.assertEqual(tuple(adapter.model.batch["observation.images.head"].shape), (3, 2, 3))
        self.assertEqual(tuple(adapter.model.batch["observation.state"].shape), (6,))

    def _padded_config(self):
        joints = list(self.features["action"]["names"])
        config = copy.deepcopy(self.base)
        config["input_features"] = {
            "observation.images.head": {"type": "VISUAL", "shape": [3, 480, 640]},
            "observation.images.wrist": {"type": "VISUAL", "shape": [3, 480, 640]},
            "observation.state": {"type": "STATE", "shape": [12]},
        }
        config["output_features"]["action"]["shape"] = [12]
        config["action_feature_names"] = joints + [f"padding_{i}" for i in range(6, 12)]
        pre = copy.deepcopy(self.pre)
        post = copy.deepcopy(self.post)
        pre["steps"][0]["config"]["features"] = {"observation.state": {}}
        post["steps"][0]["config"]["features"] = {"action": {}}
        return config, pre, post

    def test_named_zero_padded_checkpoint_is_accepted_without_dataset(self):
        config, pre, post = self._padded_config()
        self.assertEqual(validate_pi05_contract(config, None, pre, post), (12, 12))

    def test_unnamed_wide_checkpoint_is_rejected(self):
        config, pre, post = self._padded_config()
        del config["action_feature_names"]
        with self.assertRaisesRegex(ValueError, "six SO-101 joints"):
            validate_pi05_contract(config, None, pre, post)
        config, pre, post = self._padded_config()
        config["action_feature_names"][6] = "elbow_extra.pos"
        with self.assertRaisesRegex(ValueError, "six SO-101 joints"):
            validate_pi05_contract(config, None, pre, post)

    def test_rtc_chunk_pads_state_crops_action_and_passes_prefix(self):
        class Model:
            def predict_action_chunk(self, batch, **kwargs):
                self.batch, self.kwargs = batch, kwargs
                return torch.arange(40 * 12, dtype=torch.float32).reshape(1, 40, 12)

        adapter = Pi05Policy.__new__(Pi05Policy)
        adapter.model = Model()
        adapter.state_dim = 12
        adapter.preprocess = lambda frame: frame
        adapter.postprocess = lambda chunk: chunk * 2  # stands in for unnormalization
        image = np.zeros((2, 3, 3), dtype=np.uint8)
        prefix = torch.ones(25, 12)
        model, targets = adapter.predict_rtc_chunk(
            image, image, [1.0] * 6, "pick up the vial", 40, prefix=prefix, delay=7)
        self.assertEqual(adapter.model.batch["observation.state"].tolist(), [1.0] * 6 + [0.0] * 6)
        self.assertEqual(adapter.model.kwargs["inference_delay"], 7)
        self.assertIs(adapter.model.kwargs["prev_chunk_left_over"], prefix)
        self.assertEqual(tuple(model.shape), (40, 12))  # model space, before postprocessing
        self.assertEqual(model[0, 1].item(), 1.0)
        self.assertEqual(len(targets), 40)
        self.assertEqual(targets[0], [0.0, 2.0, 4.0, 6.0, 8.0, 10.0])
        with self.assertRaisesRegex(ValueError, "prefix"):
            adapter.predict_rtc_chunk(image, image, [1.0] * 6, "task", 40, prefix=None, delay=3)


if __name__ == "__main__":
    unittest.main()
