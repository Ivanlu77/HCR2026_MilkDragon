"""Check ACT Multi inference dependencies/checkpoints without opening hardware.

--load-model optionally loads all action weights on CPU and validates an optional
object-head fingerprint. It never connects to robots, cameras or OAK streaming.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
from importlib.metadata import version
import json
from pathlib import Path
import sys


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
if (PROJECT / "lerobot/src").is_dir():
    sys.path.insert(0, str(PROJECT / "lerobot/src"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--object-head", type=Path)
    parser.add_argument("--load-model", action="store_true")
    args = parser.parse_args()
    try:
        for module, distribution in (
            ("torch", "torch"),
            ("torchvision", "torchvision"),
            ("transformers", "transformers"),
            ("safetensors", "safetensors"),
            ("cv2", "opencv-python"),
            ("zmq", "pyzmq"),
            ("depthai", "depthai"),
        ):
            importlib.import_module(module)
            print(f"{distribution}: {version(distribution)}")
        from lerobot.policies.act_multi.configuration_act_multi import ACTMultiConfig
        from lerobot.policies.act_multi.modeling_act_multi import ACTMultiPolicy
        from lerobot.policies.factory import get_policy_class
        from lerobot.inference.sync import SyncInferenceEngine
        from lerobot.rollout import context
        from commands.act_multi_rollout import adapted_act_multi_policy, select_task
        from commands import mixed_so  # Register the rig without constructing it.
        from commands.act_multi_end_states import (
            DEFAULT_END_RANGES_PATH,
            EndStateRanges,
        )

        assert get_policy_class("act_multi") is ACTMultiPolicy
        assert hasattr(SyncInferenceEngine, "get_action")
        assert hasattr(context, "create_inference_engine")
        assert mixed_so.MixedSOFollower.name == "mixed_so_follower"
        manifest = json.loads(
            Path(__file__).with_name("act_multi_bundle_manifest.json").read_text()
        )
        model_module = importlib.import_module(ACTMultiPolicy.__module__)
        expected = manifest["files"][
            "extra_dependnecies/lerobot/src/lerobot/policies/act_multi/modeling_act_multi.py"
        ]["sha256"]
        if (
            hashlib.sha256(Path(model_module.__file__).read_bytes()).hexdigest()
            != expected
        ):
            raise ValueError(
                "Imported ACT Multi is not the bundled implementation. Apply the overlay to this environment's LeRobot checkout."
            )
        print(f"ACT Multi imported from: {model_module.__file__}")
        ranges = EndStateRanges(DEFAULT_END_RANGES_PATH)
        print(f"Bundled completion ranges: {len(ranges.targets)} tasks")
        if args.load_model and args.checkpoint is None:
            raise ValueError("--load-model requires --checkpoint")
        if args.checkpoint:
            checkpoint = args.checkpoint.expanduser().resolve()
            saved = json.loads((checkpoint / "config.json").read_text())
            select_task(saved)
            if not (checkpoint / "model.safetensors").is_file():
                raise ValueError("Checkpoint has no model.safetensors")
            print(
                f"Checkpoint: {saved.get('num_tasks')} experts; tasks={saved.get('task_names', [])}"
            )
            if args.load_model:
                config = ACTMultiConfig.from_pretrained(checkpoint)
                config.device = "cpu"
                config.pretrained_backbone_weights = None
                config.object_head_path = (
                    str(args.object_head.expanduser().resolve())
                    if args.object_head
                    else None
                )
                with adapted_act_multi_policy() as policy_class:
                    policy = policy_class.from_pretrained(
                        checkpoint, config=config, strict=True, local_files_only=True
                    )
                policy.eval()
                print(
                    f"Loaded {len(policy.model.experts)} experts on CPU; object head loaded={getattr(policy, '_object_box_head', None) is not None}"
                )
        print("Checks passed. No robot/camera connections were opened.")
        return 0
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
