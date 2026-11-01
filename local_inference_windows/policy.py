"""π₀.₅ adapter for a fine-tuned, six-joint SO-101 checkpoint."""

import io
import json
import logging
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch

from .protocol import JOINT_NAMES, validate_action_chunk

IMAGE_KEYS = {"observation.images.head", "observation.images.wrist"}


def load_dataset_features(dataset_root):
    info_path = Path(dataset_root) / "meta" / "info.json"
    if not info_path.is_file():
        raise ValueError(f"dataset feature metadata not found: {info_path}")
    return json.loads(info_path.read_text(encoding="utf-8"))["features"]


def _processor_features(definition, step_name):
    for step in definition.get("steps", []):
        if step.get("registry_name") == step_name:
            return step.get("config", {}).get("features", {})
    return {}


def validate_pi05_contract(config, dataset_features, preprocessor, postprocessor):
    """Reject checkpoints that cannot produce calibrated six-joint targets."""
    if config.get("type") != "pi05":
        raise ValueError("checkpoint is not a LeRobot pi05 policy")
    if config.get("output_features", {}).get("action", {}).get("shape") != [6]:
        raise ValueError("pi05 checkpoint must have a six-joint action feature; base model is not deployable")
    inputs = config.get("input_features", {})
    if inputs.get("observation.state", {}).get("shape") != [6]:
        raise ValueError("pi05 checkpoint must have a six-joint state feature")
    image_keys = {key for key, value in inputs.items() if value.get("type") == "VISUAL"}
    if image_keys != IMAGE_KEYS:
        raise ValueError(f"pi05 checkpoint camera features must be {sorted(IMAGE_KEYS)}; got {sorted(image_keys)}")
    if not (IMAGE_KEYS | {"observation.state", "action"}).issubset(dataset_features):
        raise ValueError("dataset metadata lacks head, wrist, state, or action features")
    for key in ("observation.state", "action"):
        feature = dataset_features[key]
        if feature.get("shape") != [6] or feature.get("names") != list(JOINT_NAMES):
            raise ValueError(f"dataset {key} must contain the six SO-101 joints in canonical order")
    if "observation.state" not in _processor_features(preprocessor, "normalizer_processor"):
        raise ValueError("checkpoint is missing state normalization statistics")
    if "action" not in _processor_features(postprocessor, "unnormalizer_processor"):
        raise ValueError("checkpoint is missing action unnormalization statistics")


class Pi05Policy:
    def __init__(self, checkpoint: str, dataset_root: str, device: str):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.pi05 import PI05Policy

        self.device = torch.device(device)
        checkpoint_path = Path(checkpoint)
        if not checkpoint_path.is_dir():
            raise ValueError("deployment requires a local fine-tuned checkpoint directory")
        files = ("config.json", "model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json")
        missing = [name for name in files if not (checkpoint_path / name).is_file()]
        if missing:
            raise ValueError(f"checkpoint is missing files: {missing}")

        dataset_features = load_dataset_features(dataset_root)
        config_json = json.loads((checkpoint_path / "config.json").read_text(encoding="utf-8"))
        pre_json = json.loads((checkpoint_path / "policy_preprocessor.json").read_text(encoding="utf-8"))
        post_json = json.loads((checkpoint_path / "policy_postprocessor.json").read_text(encoding="utf-8"))
        validate_pi05_contract(config_json, dataset_features, pre_json, post_json)

        config = PreTrainedConfig.from_pretrained(checkpoint_path)
        config.device = device
        config.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        load_log = io.StringIO()
        with redirect_stdout(load_log):
            self.model = PI05Policy.from_pretrained(checkpoint_path, config=config).eval()
        logging.info(load_log.getvalue().encode("ascii", "backslashreplace").decode("ascii"))
        if "All keys loaded successfully!" not in load_log.getvalue():
            raise RuntimeError("pi05 weights were not confirmed loaded; refusing robot control")

        self.preprocess, self.postprocess = make_pre_post_processors(
            self.model.config,
            checkpoint_path,
            preprocessor_overrides={"device_processor": {"device": device}},
        )
        self.model.reset()

    def reset(self):
        self.model.reset()

    def predict_chunk(self, head_rgb: np.ndarray, wrist_rgb: np.ndarray,
                      positions: list[float], task: str, count: int):
        if not task.strip():
            raise ValueError("pi05 inference requires a task description")
        if len(positions) != len(JOINT_NAMES):
            raise ValueError("expected six joint positions")
        frame = {"observation.state": torch.tensor(positions, dtype=torch.float32), "task": task}
        for key, image in (("head", head_rgb), ("wrist", wrist_rgb)):
            if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
                raise ValueError(f"{key} image must be HWC uint8 RGB")
            frame[f"observation.images.{key}"] = (
                torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float() / 255.0
            )
        with torch.inference_mode():
            chunk = self.postprocess(self.model.predict_action_chunk(self.preprocess(frame)))
        if chunk.ndim != 3 or chunk.shape[0] != 1 or chunk.shape[2] != len(JOINT_NAMES):
            raise ValueError(f"pi05 returned unexpected action chunk shape: {tuple(chunk.shape)}")
        return validate_action_chunk(chunk[0].detach().cpu().tolist(), count)
