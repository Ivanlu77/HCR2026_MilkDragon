"""π₀.₅ adapter for a fine-tuned SO-101 checkpoint (six joints, optionally zero-padded)."""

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


def _is_padded_joint_vector(names, width):
    """Six canonical joints first, then only zero-padding slots."""
    return (
        names is not None
        and len(names) == width
        and list(names[:6]) == list(JOINT_NAMES)
        and all(str(name).startswith("padding") for name in names[6:])
    )


def validate_pi05_contract(config, dataset_features, preprocessor, postprocessor):
    """Reject checkpoints that cannot produce calibrated six-joint targets.

    A wider (e.g. 12-dim) state/action is accepted only when the checkpoint names
    the first six slots as the SO-101 joints and the rest as padding.
    Returns the (state_dim, action_dim) the model expects.
    """
    if config.get("type") != "pi05":
        raise ValueError("checkpoint is not a LeRobot pi05 policy")
    action_shape = config.get("output_features", {}).get("action", {}).get("shape")
    inputs = config.get("input_features", {})
    state_shape = inputs.get("observation.state", {}).get("shape")
    names = config.get("action_feature_names")
    for key, shape in (("action", action_shape), ("state", state_shape)):
        if not shape or len(shape) != 1:
            raise ValueError(f"pi05 checkpoint {key} feature must be the six SO-101 joints")
        if shape != [6] and not _is_padded_joint_vector(names, shape[0]):
            raise ValueError(
                f"pi05 checkpoint {key} feature must be the six SO-101 joints (optionally "
                f"zero-padded with named padding slots); got shape {shape}; base model is not deployable"
            )
    if names is not None and list(names[:6]) != list(JOINT_NAMES):
        raise ValueError("checkpoint action_feature_names must start with the six SO-101 joints in order")
    image_keys = {key for key, value in inputs.items() if value.get("type") == "VISUAL"}
    if image_keys != IMAGE_KEYS:
        raise ValueError(f"pi05 checkpoint camera features must be {sorted(IMAGE_KEYS)}; got {sorted(image_keys)}")
    if dataset_features is not None:
        if not (IMAGE_KEYS | {"observation.state", "action"}).issubset(dataset_features):
            raise ValueError("dataset metadata lacks head, wrist, state, or action features")
        for key, shape in (("observation.state", state_shape), ("action", action_shape)):
            feature = dataset_features[key]
            feature_names = feature.get("names")
            if feature.get("shape") != shape or not (
                feature_names == list(JOINT_NAMES) or _is_padded_joint_vector(feature_names, shape[0])
            ):
                raise ValueError(f"dataset {key} must contain the six SO-101 joints in canonical order")
    if "observation.state" not in _processor_features(preprocessor, "normalizer_processor"):
        raise ValueError("checkpoint is missing state normalization statistics")
    if "action" not in _processor_features(postprocessor, "unnormalizer_processor"):
        raise ValueError("checkpoint is missing action unnormalization statistics")
    return state_shape[0], action_shape[0]


class Pi05Policy:
    def __init__(self, checkpoint: str, dataset_root: str | None, device: str, rtc: bool = True):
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

        if not (checkpoint_path / "tokenizer").is_dir():
            hint = (" tokenizer.json/tokenizer_config.json sit at the top level; move or copy them into "
                    "a 'tokenizer' subfolder" if (checkpoint_path / "tokenizer.json").is_file() else "")
            raise ValueError(f"checkpoint is missing its 'tokenizer' processor folder.{hint}")
        dataset_features = load_dataset_features(dataset_root) if dataset_root else None
        config_json = json.loads((checkpoint_path / "config.json").read_text(encoding="utf-8"))
        pre_json = json.loads((checkpoint_path / "policy_preprocessor.json").read_text(encoding="utf-8"))
        post_json = json.loads((checkpoint_path / "policy_postprocessor.json").read_text(encoding="utf-8"))
        self.state_dim, self.action_dim = validate_pi05_contract(config_json, dataset_features, pre_json, post_json)

        config = PreTrainedConfig.from_pretrained(checkpoint_path)
        config.device = device
        config.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.chunk_size = int(config.chunk_size)
        self.max_delay = int(getattr(config, "rtc_training_max_delay", 0) or 0)
        self.rtc = rtc
        if rtc:
            from lerobot.policies import RTCConfig

            if self.max_delay <= 0:
                raise ValueError(
                    "checkpoint was not trained with rtc_training_max_delay > 0; run with --no-rtc"
                )
            if self.chunk_size <= self.max_delay:
                raise ValueError("trained RTC needs chunk_size > rtc_training_max_delay")
            # "trained" hard-inpaints the first `inference_delay` actions with the
            # previous chunk's unexecuted actions (training-time RTC).
            config.rtc_config = RTCConfig(enabled=True, mode="trained", execution_horizon=self.max_delay)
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

    def _frame(self, head_rgb, wrist_rgb, positions, task):
        if not task.strip():
            raise ValueError("pi05 inference requires a task description")
        if len(positions) != len(JOINT_NAMES):
            raise ValueError("expected six joint positions")
        state_dim = getattr(self, "state_dim", len(JOINT_NAMES))
        # Padding slots were constant zero in the training data.
        state = list(positions) + [0.0] * (state_dim - len(JOINT_NAMES))
        frame = {"observation.state": torch.tensor(state, dtype=torch.float32), "task": task}
        for key, image in (("head", head_rgb), ("wrist", wrist_rgb)):
            if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
                raise ValueError(f"{key} image must be HWC uint8 RGB")
            frame[f"observation.images.{key}"] = (
                torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float() / 255.0
            )
        return frame

    def predict_rtc_chunk(self, head_rgb: np.ndarray, wrist_rgb: np.ndarray, positions: list[float],
                          task: str, count: int, prefix: torch.Tensor | None = None, delay: int = 0):
        """Return (model-space actions [count, action_dim], six-joint targets [count]).

        ``prefix`` is a previous chunk's model-space continuation aligned to this
        observation; its first ``delay`` steps are hard-inpainted.
        """
        frame = self._frame(head_rgb, wrist_rgb, positions, task)
        kwargs = {}
        if delay > 0:
            if prefix is None or len(prefix) < delay:
                raise ValueError("RTC delay requires a prefix at least that long")
            kwargs = {"inference_delay": int(delay), "prev_chunk_left_over": prefix}
        with torch.inference_mode():
            model_actions = self.model.predict_action_chunk(self.preprocess(frame), **kwargs)
            model_actions = model_actions.detach().clone()
            chunk = self.postprocess(model_actions.clone())
        if chunk.ndim != 3 or chunk.shape[0] != 1 or chunk.shape[2] < len(JOINT_NAMES):
            raise ValueError(f"pi05 returned unexpected action chunk shape: {tuple(chunk.shape)}")
        # Drop the zero-padding action slots; the robot only has six joints.
        targets = validate_action_chunk(chunk[0, :, : len(JOINT_NAMES)].detach().cpu().tolist(), count)
        return model_actions[0, :count], targets

    def predict_chunk(self, head_rgb: np.ndarray, wrist_rgb: np.ndarray,
                      positions: list[float], task: str, count: int):
        """Legacy, unconditioned chunk of six-joint targets."""
        return self.predict_rtc_chunk(head_rgb, wrist_rgb, positions, task, count)[1]
