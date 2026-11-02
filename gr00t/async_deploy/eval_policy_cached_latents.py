#!/usr/bin/env python3
"""Evaluate only the GR00T action head using parquet state/actions and Eagle latents."""

from __future__ import annotations

import copy
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import numpy as np
import torch
import tyro
import yaml
from safetensors import safe_open
from transformers.feature_extraction_utils import BatchFeature

from gr00t.data.dataset import LeRobotSingleDataset
from gr00t.data.embodiment_tags import EMBODIMENT_TAG_MAPPING
from gr00t.data.schema import DatasetMetadata
from gr00t.experiment.data_config import build_data_config, load_data_config, _resolve_valid_index
from gr00t.model.action_head.flow_matching_action_head import (
    FlowmatchingActionHead,
    FlowmatchingActionHeadConfig,
)
from gr00t.utils.eval import calc_mse_for_single_trajectory


@dataclass
class Args:
    model_path: str = "/workspace/checkpoint/ckpt_1029"
    dataset_path: str = "/workspace/datasets/Lerobot_1028_12_dim"
    data_config: str = "unified_data_config"
    data_config_yaml: str = "data_config.yaml"
    metadata_name: str = "metadata.json"
    steps: int = 300
    trajs: int = 1
    start_traj: int = 0
    action_horizon: int | None = None
    modality_keys: List[str] = field(default_factory=lambda: ["joints"])
    eval_valid_names: List[str] = field(default_factory=lambda: ["arm"])
    embodiment_tag: str = "new_embodiment"
    denoising_steps: int = 4
    plot: bool = True
    plot_state: bool = False
    save_plot_path: str = "./ckpt1_eval_cached_latents.png"
    async_frames_num: int = 9
    num_terminal_frames: int = 5
    latent_dirname: str = "labels"
    seed: int = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _episode_latent_dir(dataset: LeRobotSingleDataset, dataset_path: Path,
                        episode_id: int, labels_dir: str) -> Path:
    parquet_rel = Path(dataset.data_path_pattern.format(
        episode_chunk=dataset.get_episode_chunk(episode_id), episode_index=episode_id
    ))
    return dataset_path / labels_dir / parquet_rel.parent.name / parquet_rel.stem


def _load_action_head(checkpoint: Path, device: torch.device, expected_horizon: int,
                      expected_dim: int, expected_state_dim: int,
                      denoising_steps: int) -> FlowmatchingActionHead:
    """Instantiate and populate only action_head tensors from checkpoint shards."""
    cfg_path = checkpoint / "config.json"
    index_path = checkpoint / "model.safetensors.index.json"
    if not cfg_path.is_file() or not index_path.is_file():
        raise FileNotFoundError(
            f"Expected config.json and model.safetensors.index.json under {checkpoint}"
        )
    model_cfg = json.loads(cfg_path.read_text())
    head_cfg_data = model_cfg.get("action_head_cfg")
    if not isinstance(head_cfg_data, dict):
        raise ValueError(f"No action_head_cfg found in {cfg_path}")

    original_cfg = FlowmatchingActionHeadConfig(**head_cfg_data)
    head_cfg_data = copy.deepcopy(head_cfg_data)
    head_cfg_data["action_horizon"] = expected_horizon
    head_cfg_data["action_dim"] = expected_dim
    head_cfg_data["max_action_dim"] = expected_dim
    head_cfg_data["max_state_dim"] = expected_state_dim
    head_cfg = FlowmatchingActionHeadConfig(**head_cfg_data)
    head = FlowmatchingActionHead(head_cfg)
    target_state = head.state_dict()

    weight_map = json.loads(index_path.read_text()).get("weight_map", {})
    shards = sorted({shard for key, shard in weight_map.items() if key.startswith("action_head.")})
    if not shards:
        raise ValueError(f"No action_head.* tensors listed in {index_path}")

    loaded = 0
    with torch.no_grad():
        for shard_name in shards:
            shard_path = checkpoint / shard_name
            with safe_open(str(shard_path), framework="pt", device="cpu") as shard:
                for full_key in shard.keys():
                    if not full_key.startswith("action_head."):
                        continue
                    key = full_key.removeprefix("action_head.")
                    if key not in target_state:
                        continue
                    source = shard.get_tensor(full_key)
                    target = target_state[key]
                    if source.ndim != target.ndim or any(t > s for t, s in zip(target.shape, source.shape)):
                        raise ValueError(
                            f"Cannot adapt checkpoint tensor {full_key}: {tuple(source.shape)} "
                            f"to action-head tensor {tuple(target.shape)}"
                        )
                    slices = tuple(slice(0, size) for size in target.shape)
                    target.copy_(source[slices].to(dtype=target.dtype))
                    loaded += 1
    if loaded == 0:
        raise RuntimeError(f"No action-head weights were loaded from {checkpoint}")
    print(
        f"Loaded {loaded} action-head tensors only; checkpoint head dimensions="
        f"(state={original_cfg.max_state_dim}, action={original_cfg.action_dim}, "
        f"horizon={original_cfg.action_horizon}), evaluation dimensions="
        f"(state={expected_state_dim}, action={expected_dim}, horizon={expected_horizon})"
    )
    head.num_inference_timesteps = denoising_steps
    head.eval().to(device=device, dtype=torch.bfloat16)
    return head


class ActionHeadPolicy:
    """Adapter matching eval.py's get_action interface, without video processing."""

    def __init__(self, head, state_transform, action_transform, valid_index,
                 full_action_dim, embodiment_id, device):
        self.head = head
        self.state_transform = state_transform
        self.action_transform = action_transform
        self.valid_index = valid_index
        self.full_action_dim = full_action_dim
        self.embodiment_id = embodiment_id
        self.device = device
        self.action_horizon = head.config.action_horizon
        self.frame_index = 0
        self.latents = None
        self.masks = None
        self.metadata = None
        self.episode_id = None
        self._dataset = None

    @property
    def modality_transform(self):
        # The evaluator only queries this for optional relative-EE transforms.
        return self.action_transform

    def get_modality_config(self):
        return {}

    def set_episode(self, episode_id: int) -> None:
        latent_dir = _episode_latent_dir(
            self._dataset, self.dataset_path, episode_id, self.labels_dir
        )
        metadata_path = latent_dir / "metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Missing cached Eagle metadata: {metadata_path}")
        self.metadata = json.loads(metadata_path.read_text())
        if self.metadata.get("format") != "gr00t_eagle_backbone_features_v1":
            raise ValueError(f"Unsupported latent format in {metadata_path}")
        self.latents = np.load(
            latent_dir / self.metadata.get("features_file", "backbone_features.npy"), mmap_mode="r"
        )
        self.masks = np.load(
            latent_dir / self.metadata.get("attention_mask_file", "backbone_attention_mask.npy"), mmap_mode="r"
        )
        if len(self.latents) != len(self.masks):
            raise ValueError(f"Feature/mask count mismatch in {latent_dir}")
        self.episode_id = episode_id
        self.frame_index = 0
        print(f"Episode {episode_id}: loaded {len(self.latents)} cached Eagle outputs from {latent_dir}")

    def get_action(self, observations: dict) -> dict:
        if self.metadata is None or self.latents is None or self.masks is None:
            raise RuntimeError("set_episode() must be called before get_action()")
        frame_map = self.metadata["frame_to_latent_indices"]
        if self.frame_index >= len(frame_map):
            raise IndexError(f"Frame {self.frame_index} is outside the cached episode")
        latent_index = int(frame_map[self.frame_index])
        feature = torch.as_tensor(
            np.array(self.latents[latent_index], copy=True), dtype=torch.bfloat16, device=self.device
        ).unsqueeze(0)
        mask = torch.as_tensor(
            np.array(self.masks[latent_index], copy=True), dtype=torch.long, device=self.device
        ).unsqueeze(0)

        # Only state keys are passed through normalization/concatenation. No video,
        # annotation, or action-target transform is executed here.
        state_keys = self.state_transform.transforms[0].apply_to
        state_data = {key: np.asarray(observations[key]) for key in state_keys}
        normalized = self.state_transform(state_data)
        state = normalized["state"]
        if self.valid_index is not None:
            state = state[..., self.valid_index]
        head_dtype = next(self.head.parameters()).dtype
        head_input = BatchFeature(data={
            "state": state.unsqueeze(0).to(device=self.device, dtype=head_dtype),
            "embodiment_id": torch.tensor([self.embodiment_id], dtype=torch.long, device=self.device),
        })
        with torch.inference_mode():
            prediction = self.head.get_action(
                BatchFeature(data={"backbone_features": feature, "backbone_attention_mask": mask}),
                dino_feature=None,
                action_input=head_input,
            )["action_pred"].float().cpu()

        # GR00TTransform.unapply normally expands valid dimensions before the
        # normalization inverse, so mirror that behavior for the evaluation MSE.
        if self.valid_index is not None:
            expanded = prediction.new_zeros((*prediction.shape[:-1], self.full_action_dim))
            expanded[..., self.valid_index] = prediction
            prediction = expanded
        unnormalized = self.action_transform.unapply({"action": prediction})
        result = {key: value.squeeze(0).numpy() if isinstance(value, torch.Tensor)
                  else np.asarray(value).squeeze(0) for key, value in unnormalized.items()
                  if key.startswith("action.")}
        self.frame_index += self.action_horizon
        return result


def main(args: Args) -> None:
    set_seed(args.seed)
    checkpoint = Path(args.model_path)
    if args.data_config == "unified_data_config":
        with open(args.data_config_yaml, "r", encoding="utf-8") as stream:
            cfg = yaml.safe_load(stream)
        data_cfg = copy.deepcopy(cfg["data"])
        eval_valid_index = _resolve_valid_index(
            args.eval_valid_names, data_cfg["robot_body_type"]
        ) if args.eval_valid_names else None
        # Drop all video and Eagle transforms at construction. The remaining
        # transforms perform the checkpoint's state/action normalization only.
        data_cfg["transform"] = [
            item for item in data_cfg["transform"]
            if not item["name"].startswith("Video") and item["name"] != "GR00TTransform"
        ]
        data_config = build_data_config(args.data_config, cfg=data_cfg)
        metadata_path = checkpoint / "experiment_cfg" / args.metadata_name
        modality_configs = data_config.modality_config()
    else:
        data_config = load_data_config(args.data_config)
        eval_valid_index = None
        raise ValueError("Action-head-only evaluation currently requires unified_data_config YAML")

    action_horizon = args.action_horizon or len(data_config.action_indices)
    transform = data_config.transform()
    transform.eval()
    with metadata_path.open("r", encoding="utf-8") as stream:
        all_metadata = json.load(stream)
    metadata_dict = all_metadata.get(args.embodiment_tag)
    if metadata_dict is None:
        raise ValueError(f"No {args.embodiment_tag!r} metadata in {metadata_path}")
    dataset_metadata = DatasetMetadata.model_validate(metadata_dict)
    transform.set_metadata(dataset_metadata)

    # The filtered transform sequence is: state tensor/normalizer, action
    # tensor/normalizer, and concatenation. Split it into state apply and action
    # inverse paths while preserving its metadata-backed stats.
    from gr00t.data.transform.base import ComposedModalityTransform
    transforms = transform.transforms
    state_transforms = [t for t in transforms if "state." in " ".join(getattr(t, "apply_to", []))]
    action_transforms = [t for t in transforms if "action." in " ".join(getattr(t, "apply_to", []))]
    concat = next(t for t in transforms if t.__class__.__name__ == "ConcatTransform")
    state_transform = ComposedModalityTransform(transforms=state_transforms + [concat])
    action_transform = ComposedModalityTransform(transforms=action_transforms + [concat])
    state_transform.eval()
    action_transform.eval()
    full_action_dim = sum(concat.action_dims[key] for key in concat.action_concat_order)

    expected_action_dim = len(eval_valid_index) if eval_valid_index is not None else full_action_dim
    expected_state_dim = len(eval_valid_index) if eval_valid_index is not None else sum(
        concat.state_dims[key] for key in concat.state_concat_order
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    head = _load_action_head(
        checkpoint, device, action_horizon, expected_action_dim, expected_state_dim,
        args.denoising_steps,
    )

    dataset_modality = {k: v for k, v in modality_configs.items() if k in ("state", "action")}
    dataset = LeRobotSingleDataset(
        dataset_path=args.dataset_path,
        modality_configs=dataset_modality,
        video_backend="torchvision_av",  # not used because video modality is omitted
        transforms=None,
        embodiment_tag=args.embodiment_tag,
        async_frames_num=args.async_frames_num,
        num_terminal_frames=args.num_terminal_frames,
        randomize_async_frames=False,
    )

    # Attach lightweight runtime fields without involving a GR00TPolicy/model wrapper.
    policy = ActionHeadPolicy.__new__(ActionHeadPolicy)
    policy.head = head
    policy.state_transform = state_transform
    policy.action_transform = action_transform
    policy.valid_index = eval_valid_index
    policy.full_action_dim = full_action_dim
    policy.embodiment_id = EMBODIMENT_TAG_MAPPING[args.embodiment_tag]
    policy.device = device
    policy.action_horizon = action_horizon
    policy._dataset = dataset
    policy.dataset_path = Path(args.dataset_path)
    policy.labels_dir = args.latent_dirname
    policy.frame_index = 0
    policy.latents = policy.masks = policy.metadata = policy.episode_id = None

    print(
        f"Trajectory count: {len(dataset.trajectory_lengths)}; action horizon={action_horizon}; "
        f"device={device}. Dataset reads parquet state/actions only."
    )
    all_mse = []
    for traj_id in range(args.start_traj, args.start_traj + args.trajs):
        trajectory_index = dataset.get_trajectory_index(traj_id)
        episode_id = int(dataset.trajectory_ids[trajectory_index])
        policy.set_episode(episode_id)
        print(f"Evaluating trajectory {traj_id} (dataset episode {episode_id})")
        mse = calc_mse_for_single_trajectory(
            policy,
            dataset,
            traj_id,
            modality_keys=args.modality_keys,
            eval_valid_index=eval_valid_index,
            steps=args.steps,
            action_horizon=action_horizon,
            plot=args.plot,
            plot_state=args.plot_state,
            save_plot_path=args.save_plot_path,
        )
        print("MSE:", mse)
        all_mse.append(mse)
    print("Average MSE across evaluated trajectories:", float(np.mean(all_mse)))


if __name__ == "__main__":
    main(tyro.cli(Args))
