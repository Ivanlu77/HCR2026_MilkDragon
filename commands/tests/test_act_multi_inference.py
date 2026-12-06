"""Hardware-free checks for ACT Multi rollout selection and complete expert loading."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from commands.act_multi_rollout import adapted_act_multi_policy, select_task

LAUNCHER = Path(__file__).resolve().parents[1] / "infer_dual_act_multi.sh"


class ACTMultiInferenceTests(unittest.TestCase):
    def test_selects_dataset_indices_instead_of_expert_slots(self):
        config = {
            "type": "act_multi",
            "num_tasks": 2,
            "task_indices": [2, 5],
            "task_names": ["Second.", "Fifth."],
        }
        self.assertEqual(select_task(config, "5"), (5, "Fifth."))
        self.assertEqual(select_task(config, "Fifth."), (5, "Fifth."))
        self.assertEqual(select_task(config), (2, "Second."))
        self.assertEqual(
            select_task({**config, "default_task_index": 5}), (5, "Fifth.")
        )
        self.assertEqual(select_task({"type": "act_multi", "num_tasks": 2}), (0, ""))
        for selector in ("0", "1", "-1", "unknown"):
            with self.subTest(selector=selector), self.assertRaises(ValueError):
                select_task(config, selector)
        with self.assertRaises(ValueError):
            select_task({**config, "type": "act_extra"})

    def test_launcher_dry_run_and_prompt_selection_without_hardware(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint with spaces"
            checkpoint.mkdir()
            config = {
                "type": "act_multi",
                "num_tasks": 2,
                "task_indices": [2, 5],
                "task_names": ["Second.", "Fifth."],
                "n_action_steps": 1,
            }
            (checkpoint / "config.json").write_text(json.dumps(config))
            (checkpoint / "model.safetensors").touch()
            env = {
                **os.environ,
                "PYTHON_BIN": sys.executable,
                "LEFT_ARM_PORT": "/does/not/exist",
                "RIGHT_ARM_PORT": "/does/not/exist",
            }

            def launch(*args, **overrides):
                return subprocess.run(
                    ["bash", str(LAUNCHER), str(checkpoint), *args],
                    env={**env, **overrides},
                    capture_output=True,
                    text=True,
                    check=False,
                )

            chosen = launch("5", "--dry-run")
            self.assertEqual(chosen.returncode, 0, chosen.stderr)
            self.assertIn("Task index 5: Fifth.", chosen.stdout)
            self.assertIn("--policy.default_task_index=5", chosen.stdout)
            self.assertIn("--policy.n_action_steps=1", chosen.stdout)
            self.assertNotIn("default_binary_inputs", chosen.stdout)
            self.assertNotIn("default_task_id=", chosen.stdout)
            by_name = launch("Fifth.", "--dry-run")
            self.assertEqual(by_name.returncode, 0, by_name.stderr)
            by_env = launch("--dry-run", TASK_INDEX="5", TASK="")
            self.assertEqual(by_env.returncode, 0, by_env.stderr)
            self.assertIn("Task index 5: Fifth.", by_env.stdout)
            listing = launch("--list-tasks")
            self.assertEqual(listing.returncode, 0, listing.stderr)
            self.assertIn("task_index=5 (expert 1): Fifth.", listing.stdout)
            self.assertNotEqual(launch("1", "--dry-run").returncode, 0)
            self.assertNotEqual(launch("5", "0", "0", "--dry-run").returncode, 0)
            # Index-only checkpoints still pass an empty prompt and the explicit fallback index.
            config["task_names"] = []
            (checkpoint / "config.json").write_text(json.dumps(config))
            unnamed = launch("5", "--dry-run")
            self.assertEqual(unnamed.returncode, 0, unnamed.stderr)
            self.assertIn("--policy.default_task_index=5", unnamed.stdout)

    def test_strict_cross_version_load_routing_and_adapter_cleanup(self):
        import torch
        from lerobot.configs import FeatureType, PolicyFeature
        from lerobot.policies.act_multi.configuration_act_multi import ACTMultiConfig
        from lerobot.policies.act_multi.modeling_act_multi import ACTMultiPolicy
        from lerobot.policies.chunk import FeatureSpec
        from safetensors.torch import save_file

        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            config = ACTMultiConfig(
                device="cpu",
                num_tasks=2,
                task_indices=[2, 5],
                task_names=["Second.", "Fifth."],
                pretrained_backbone_weights=None,
                backbone_image_size=28,
                backbone_config={
                    "hidden_size": 24,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 3,
                },
                dim_model=16,
                n_heads=4,
                dim_feedforward=32,
                n_encoder_layers=2,
                n_shared_layers=1,
                n_decoder_layers=1,
                n_vae_encoder_layers=1,
                latent_dim=4,
                chunk_size=3,
                n_action_steps=2,
                input_features={
                    "observation.images.front": PolicyFeature(
                        FeatureType.VISUAL, (3, 28, 28)
                    ),
                    "observation.state": PolicyFeature(FeatureType.STATE, (4,)),
                },
                output_features={"action": PolicyFeature(FeatureType.ACTION, (3,))},
            )
            source = ACTMultiPolicy(config)
            batch = {
                "observation.images.front": torch.rand(1, 3, 80, 100),
                "observation.state": torch.zeros(1, 4),
                "task_index": torch.tensor([2]),
            }
            expected = source.predict_action_chunk(batch)
            # Produce the newer DINOv2 spelling even under the older HCR runtime.
            state = {}
            pairs = (
                ("attention.attention.query", "attention.q_proj"),
                ("attention.attention.key", "attention.k_proj"),
                ("attention.attention.value", "attention.v_proj"),
                ("attention.output.dense", "attention.o_proj"),
            )
            for key, tensor in source.state_dict().items():
                if key.startswith("model.backbone.vit.encoder.layer."):
                    for older, newer in pairs:
                        key = key.replace(older, newer)
                state[key] = tensor.contiguous()
            config.pretrained_backbone_weights = "must-not-be-downloaded"
            original_attributes = dict(ACTMultiPolicy.__dict__)
            with tempfile.TemporaryDirectory() as directory:
                config.save_pretrained(directory)
                path = str(Path(directory) / "model.safetensors")
                save_file(state, path)
                with adapted_act_multi_policy() as policy_class:
                    restored = policy_class.from_pretrained(
                        directory, strict=True, local_files_only=True
                    )
                    features = (
                        FeatureSpec(
                            "observation.images.front",
                            (80, 100, 3),
                            "uint8",
                            "rgb",
                            semantics="rgb",
                        ),
                        FeatureSpec(
                            "observation.state", (4,), "float32", semantics="positions"
                        ),
                    )
                    restored.validate_chunk_input_features(features)
                    torch.testing.assert_close(
                        restored.predict_action_chunk(batch), expected
                    )
                    # Queued actions must be discarded when selecting a different saved expert.
                    with torch.no_grad():
                        for i, expert in enumerate(restored.model.experts):
                            expert.action_head.weight.zero_()
                            expert.action_head.bias.fill_(i)
                    torch.testing.assert_close(
                        restored.select_action(batch), torch.zeros(1, 3)
                    )
                    batch["task_index"].fill_(5)
                    torch.testing.assert_close(
                        restored.select_action(batch), torch.ones(1, 3)
                    )
                # Missing weights in any expert must fail, even with the base loader's strict=False default.
                state.pop("model.experts.1.action_head.weight")
                save_file(state, path)
                with (
                    self.assertRaises(RuntimeError),
                    adapted_act_multi_policy() as policy_class,
                ):
                    policy_class.from_pretrained(directory, local_files_only=True)
            self.assertEqual(dict(ACTMultiPolicy.__dict__), original_attributes)
        finally:
            torch.set_num_threads(previous_threads)


if __name__ == "__main__":
    unittest.main()
