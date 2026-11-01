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


if __name__ == "__main__":
    unittest.main()
