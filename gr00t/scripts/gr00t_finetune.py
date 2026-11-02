# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import math
import os
import random
import subprocess
import sys
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import List, Literal

import torch
import tyro
import yaml
from torch.utils.data import ConcatDataset
from transformers import TrainingArguments

from gr00t.data.dataset import (
    LE_ROBOT_EPISODE_FILENAME,
    LeRobotMixtureDataset,
    LeRobotSingleDataset,
)
from gr00t.data.schema import EmbodimentTag
from gr00t.experiment.data_config import load_data_config, build_data_config
from gr00t.experiment.runner import TrainRunner
from gr00t.model.gr00t_n1 import GR00T_N1_5
from gr00t.model.transforms import EMBODIMENT_TAG_MAPPING, GR00TTransform
from gr00t.utils.peft import get_lora_model

torch.multiprocessing.set_sharing_strategy('file_system')


@dataclass
class ArgsConfig:
    """Configuration for GR00T model fine-tuning."""

    # Dataset parameters
    dataset_path: List[str]
    """Path to the dataset directory or directories, we assume all datasets have the same data config"""

    output_dir: str = "/tmp/gr00t"
    """Directory to save model checkpoints."""

    data_config: str = "fourier_gr1_arms_only"
    """
    Data configuration to use for training.
    Options:
    - Built-in configs: Use predefined config names like 'so100', 'fourier_gr1_arms_only', 'unitree_g1'.
    - External configs: Use 'module:ClassName' format to load custom configs from external files. e.g. 'my_dir.my_configs:RobotConfig'
    See gr00t/experiment/data_config.py for more details.
    """

    # Training parameters
    batch_size: int = 32
    """Batch size per GPU for training."""

    max_steps: int = 10000
    """Maximum number of training steps."""

    num_gpus: int = 1
    """Number of GPUs to use for training."""

    save_steps: int = 20000
    """Number of steps between saving checkpoints."""

    val_steps: int = 0
    """Additional validation interval. Set to 0 to validate only at save steps."""

    val_ratio: float = 0.0
    """Fraction of episodes reserved for validation. Set to 0 to disable validation."""

    val_seed: int = 42
    """Random seed used for the deterministic episode-level train/validation split."""

    # Model parameters
    base_model_path: str = "nvidia/GR00T-N1.5-3B"
    """Path or HuggingFace model ID for the base model."""

    tune_llm: bool = False
    """Whether to fine-tune the language model backbone."""

    tune_visual: bool = False
    """Whether to fine-tune the vision tower."""

    tune_projector: bool = True
    """Whether to fine-tune the projector."""

    tune_diffusion_model: bool = True
    """Whether to fine-tune the diffusion model."""

    resume: bool = False
    """Whether to resume from a checkpoint."""

    # Advanced training parameters
    learning_rate: float = 1e-4
    """Learning rate for training."""

    weight_decay: float = 1e-5
    """Weight decay for AdamW optimizer."""

    lr_scheduler: Literal["cosine", "warmup_multistep"] = "cosine"
    """Learning rate scheduler to use."""

    warmup_ratio: float = 0.05
    """Ratio of total training steps used for warmup."""

    multi_step: List[int] = field(default_factory=list)
    """Optimizer steps where warmup_multistep decays the learning rate."""

    decay: List[float] = field(default_factory=list)
    """Per-milestone warmup_multistep decay factors. Must have the same length as multi_step."""

    lora_rank: int = 0
    """Rank for the LORA model. If 0, no LORA will be used."""

    lora_alpha: int = 16
    """Alpha value for the LORA model."""

    lora_dropout: float = 0.1
    """Dropout rate for the LORA model."""

    lora_full_model: bool = False
    """Whether to use the full model for LORA. If False, only the action head will be trained."""

    dataloader_num_workers: int = 12
    """Number of workers for data loading per GPU."""

    gradient_accumulation_steps: int = 1
    """Gradient accumulation steps for training."""

    dataloader_prefetch_factor: int = 4
    """Prefetch factor for data loading."""

    report_to: Literal["wandb", "tensorboard", "azure_ml"] = "wandb"
    """Where to report training metrics (e.g., 'wandb', 'tensorboard', 'azure_ml')."""

    # Data loading parameters
    embodiment_tag: Literal[tuple(EMBODIMENT_TAG_MAPPING.keys())] = "new_embodiment"
    """Embodiment tag to use for training. e.g. 'new_embodiment', 'gr1'"""

    video_backend: Literal["torchcodec", "decord", "torchvision_av"] = "torchcodec"
    """Video backend to use for training. [torchcodec, decord, torchvision_av]"""

    # Mixture dataset parameters
    balance_dataset_weights: bool = True
    """Used in LeRobotMixtureDataset. If True, we will balance the dataset weights, by multiplying the total trajectory to each dataset"""

    # Mixture dataset parameters
    balance_trajectory_weights: bool = True
    """Used in LeRobotMixtureDataset. If True, sample trajectories within a dataset weighted by their length; otherwise, equal weighting."""

    # absolute 
    absolute: bool = True
    """Whether to use absolute action for training. If False, model will be trained to predict Relative (Delta) actions."""
    
    # Number of asynchronous frames
    async_frames_num: int = 9

    # Whether to use DINO features
    use_dino_feature: bool = False

    # Path to the DINO mode
    dino_model_path: str = "../../huggingface/facebook/dinov2-small"

    # Number of terminal frames to label as 1
    num_terminal_frames: int = 5
    
    # Whether to use learnable status_embed for task status prediction
    use_status_embed: bool = False

    # Weight of flag loss in total loss
    flag_loss_weight: float = 0.1

    # Whether to use action smooth
    use_action_smooth: bool = False

    # Weight of action smooth loss in total loss
    smooth_loss_weight: float = 0.1
    
    # unified_data_config's yaml
    data_config_yaml: str = 'data_config.yaml'

    language_augmentation: bool = False
    """Whether to sample prompt variants from dataset meta/language_augmentations.json."""

    language_augmentation_seed: int = 42
    """Random seed used for deterministic language prompt augmentation."""

    use_step_weighted_sample: bool = False
    """Whether to use step-level weights for sampling data."""

    use_step_weighted_loss: bool = False
    """Whether to pass step-level weights into the dataset for loss computation."""
    
    # speedup/downsampling options
    speedup: float = 1.0
    """Downsampling factor applied to each trajectory. Values >1 shorten sequences."""

    speedup_strategy: str = "uniform"
    """Sampling strategy when speedup >1. One of 'uniform', 'nonuniform', or 'adaptive'."""

    speedup_seed: int = 42
    """Random seed used for nonuniform/adaptive sampling. Recombined with epoch."""


#####################################################################################
# Helper functions
#####################################################################################

def save_full_config(config, save_dir, data_cfg=None):
    os.makedirs(save_dir, exist_ok=True)

    # ArgsConfig -> dict
    if hasattr(config, "__dataclass_fields__"):
        config_dict = asdict(config)
    else:
        config_dict = vars(config)
    config_dict["embodiment_id"] = EMBODIMENT_TAG_MAPPING[config.embodiment_tag]
    version_info = get_model_version_info()

    print("\n" + "=" * 80)
    print("GR00T MODEL VERSION")
    print("=" * 80)

    for k, v in version_info.items():
        print(f"{k:16}: {v}")

    config_dict["version"] = version_info

    full_cfg = {
        "train_config": config_dict,
    }
    if data_cfg is not None:
        full_cfg["data_config"] = data_cfg

    save_path = os.path.join(save_dir, "full_config.yaml")

    with open(save_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(
            full_cfg,
            f,
            allow_unicode=True,
            sort_keys=False,
        )

    print(f"Saved merged config to: {save_path}")

def get_model_version_info():
    return {"model_version": "v0.0.4"}


def load_or_create_validation_splits(
    dataset_paths: list[str],
    output_dir: str,
    val_ratio: float,
    seed: int,
) -> tuple[list[list[int]], list[list[int]]]:
    """Create deterministic per-dataset episode splits and persist them for resumes."""
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    resolved_paths = [Path(dataset_path).resolve() for dataset_path in dataset_paths]
    all_episode_ids: list[list[int]] = []
    for dataset_path in resolved_paths:
        episode_path = dataset_path / LE_ROBOT_EPISODE_FILENAME
        with open(episode_path, "r", encoding="utf-8") as f:
            episode_ids = [int(json.loads(line)["episode_index"]) for line in f if line.strip()]
        if len(episode_ids) < 2:
            raise ValueError(
                f"At least two episodes are required in {dataset_path} when val_ratio > 0"
            )
        if len(set(episode_ids)) != len(episode_ids):
            raise ValueError(f"Duplicate episode_index values found in {episode_path}")
        all_episode_ids.append(episode_ids)

    split_path = Path(output_dir) / "experiment_cfg" / "data_split.json"
    if split_path.exists():
        with open(split_path, "r", encoding="utf-8") as f:
            split = json.load(f)
        stored_ratio = float(split["val_ratio"])
        stored_seed = int(split["seed"])
        if abs(stored_ratio - val_ratio) > 1e-12 or stored_seed != seed:
            raise ValueError(
                "Existing data_split.json uses a different val_ratio or val_seed. "
                "Use a new output_dir or restore the original split settings."
            )

        if "datasets" in split:
            split_datasets = split["datasets"]
        elif len(resolved_paths) == 1 and "dataset_path" in split:
            # Backward compatibility with the original single-dataset split format.
            split_datasets = [split]
        else:
            raise ValueError(
                f"Existing {split_path} uses the legacy single-dataset format"
            )

        stored_paths = [Path(item["dataset_path"]).resolve() for item in split_datasets]
        if stored_paths != resolved_paths:
            raise ValueError(
                "Existing data_split.json uses different dataset paths or path ordering. "
                "Use a new output_dir or restore the original dataset_path list."
            )
        train_episode_ids_by_dataset = [
            [int(x) for x in item["train_episode_ids"]] for item in split_datasets
        ]
        val_episode_ids_by_dataset = [
            [int(x) for x in item["val_episode_ids"]] for item in split_datasets
        ]
    else:
        train_episode_ids_by_dataset = []
        val_episode_ids_by_dataset = []
        split_datasets = []
        for dataset_index, (dataset_path, episode_ids) in enumerate(
            zip(resolved_paths, all_episode_ids)
        ):
            permutation = list(range(len(episode_ids)))
            random.Random(seed + dataset_index).shuffle(permutation)
            val_count = min(
                len(episode_ids) - 1,
                max(1, int(round(len(episode_ids) * val_ratio))),
            )
            val_id_set = {episode_ids[i] for i in permutation[:val_count]}
            train_episode_ids = [
                episode_id for episode_id in episode_ids if episode_id not in val_id_set
            ]
            val_episode_ids = [
                episode_id for episode_id in episode_ids if episode_id in val_id_set
            ]
            train_episode_ids_by_dataset.append(train_episode_ids)
            val_episode_ids_by_dataset.append(val_episode_ids)
            split_datasets.append(
                {
                    "dataset_path": str(dataset_path),
                    "train_episode_ids": train_episode_ids,
                    "val_episode_ids": val_episode_ids,
                }
            )
        split = {
            "version": 2,
            "val_ratio": val_ratio,
            "seed": seed,
            "datasets": split_datasets,
        }
        # Every rank computes the same split; only rank 0 persists it atomically.
        if int(os.environ.get("RANK", 0)) == 0:
            split_path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path = split_path.with_name(f"{split_path.name}.tmp.{os.getpid()}")
            with open(temporary_path, "w", encoding="utf-8") as f:
                json.dump(split, f, indent=2)
            os.replace(temporary_path, split_path)

    if len(train_episode_ids_by_dataset) != len(resolved_paths):
        raise ValueError(f"Dataset count mismatch in {split_path}")
    for dataset_path, episode_ids, train_episode_ids, val_episode_ids in zip(
        resolved_paths,
        all_episode_ids,
        train_episode_ids_by_dataset,
        val_episode_ids_by_dataset,
    ):
        train_id_set = set(train_episode_ids)
        val_id_set = set(val_episode_ids)
        all_id_set = set(episode_ids)
        if train_id_set & val_id_set or train_id_set | val_id_set != all_id_set:
            raise ValueError(f"Invalid or stale episode split for {dataset_path}")
        if not train_episode_ids or not val_episode_ids:
            raise ValueError(
                f"Both splits must contain at least one episode for {dataset_path}"
            )

    return train_episode_ids_by_dataset, val_episode_ids_by_dataset


def build_transforms(data_config_cls, absolute: bool):
    """Build an independent transform pipeline for either training or validation."""
    transforms = data_config_cls.transform()
    if absolute:
        return transforms

    from gr00t.data.transform.concat import ConcatTransform
    from gr00t.data.transform.state_action import RelativeChunkTransform

    new_transforms = []
    for transform in transforms.transforms:
        if isinstance(transform, ConcatTransform):
            new_transforms.append(
                RelativeChunkTransform(
                    apply_to=data_config_cls.action_keys,
                    action_keys=data_config_cls.action_keys,
                    state_keys=data_config_cls.state_keys,
                )
            )
        new_transforms.append(transform)
    transforms.transforms = new_transforms
    return transforms


def _copy_partial_action_expert_weights(old_dict, new_dict, old_dim, new_dim):
    """
    Copy weights with partial dimension matching for action_dim changes.
    NOTE(Youliang): this is a very experimental implementation to handle action_dim changes. TODO: improve this.
    """
    total_params = copied_params = random_params = 0

    for key, old_tensor in old_dict.items():
        if key not in new_dict:
            continue

        new_tensor = new_dict[key]
        total_params += new_tensor.numel()

        if old_tensor.shape == new_tensor.shape:
            # Same shape: direct copy
            new_tensor.copy_(old_tensor)
            copied_params += new_tensor.numel()
        elif "action_encoder" in key and "W1.weight" in key:
            # Input dimension change: copy [:, :old_dim]
            new_tensor[:, :old_dim] = old_tensor
            copied_params += old_tensor.numel()
            random_params += new_tensor.numel() - old_tensor.numel()
        elif "action_decoder" in key and ("weight" in key or "bias" in key):
            # Output dimension change: copy first old_dim elements of last dimension
            if old_tensor.dim() == 1:
                new_tensor[:old_dim] = old_tensor
            elif old_tensor.dim() == 2:
                new_tensor[:, :old_dim] = old_tensor
            elif old_tensor.dim() == 3:
                new_tensor[:, :, :old_dim] = old_tensor
            copied_params += old_tensor.numel()
            random_params += new_tensor.numel() - old_tensor.numel()
        else:
            # Incompatible shape: keep random initialization
            random_params += new_tensor.numel()

    assert total_params == copied_params + random_params, "Parameter count mismatch"
    random_percentage = (random_params / total_params) * 100 if total_params > 0 else 0
    print(
        f"Weight copy stats: {copied_params:,} copied, {random_params:,} random ({random_percentage:.1f}% randomly initialized)"
    )
    print(f"Action dimensions {old_dim+1}-{new_dim} will be learned from scratch")
    return new_dict


#####################################################################################
# main training function
#####################################################################################


def main(config: ArgsConfig):
    """Main training function."""
    # ------------ step 1: load dataset ------------
    embodiment_tag = EmbodimentTag(config.embodiment_tag)

    # 1.1 modality configs and transforms
    if config.data_config == "unified_data_config":
        with open(config.data_config_yaml, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        data_config_cls = build_data_config(config.data_config, cfg=cfg['data'])
        save_full_config(config=config, save_dir=config.output_dir, data_cfg=cfg)
    else:
        data_config_cls = load_data_config(config.data_config)
        save_full_config(config=config, save_dir=config.output_dir)
    
    if not 0.0 <= config.val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in [0, 1), got {config.val_ratio}")
    if config.val_steps < 0:
        raise ValueError(f"val_steps must be >= 0, got {config.val_steps}")
    warmup_steps = int(math.ceil(config.max_steps * config.warmup_ratio))
    if len(config.multi_step) != len(config.decay):
        raise ValueError(
            f"multi_step and decay must have the same length, got "
            f"{len(config.multi_step)} and {len(config.decay)}"
        )

    modality_configs = data_config_cls.modality_config()
    transforms = build_transforms(data_config_cls, config.absolute)
    if not config.absolute:
        print("Training with RELATIVE (Delta) Actions!")

    train_episode_ids_by_dataset = None
    val_episode_ids_by_dataset = None
    eval_dataset = None
    if config.val_ratio > 0:
        train_episode_ids_by_dataset, val_episode_ids_by_dataset = (
            load_or_create_validation_splits(
                dataset_paths=config.dataset_path,
                output_dir=config.output_dir,
                val_ratio=config.val_ratio,
                seed=config.val_seed,
            )
        )
        for dataset_path, train_episode_ids, val_episode_ids in zip(
            config.dataset_path,
            train_episode_ids_by_dataset,
            val_episode_ids_by_dataset,
        ):
            print(
                f"Episode split for {dataset_path}: {len(train_episode_ids)} train / "
                f"{len(val_episode_ids)} validation"
            )
        
    # 1.2 data loader: we will use either single dataset or mixture dataset
    if len(config.dataset_path) == 1:
        train_dataset = LeRobotSingleDataset(
            dataset_path=config.dataset_path[0],
            modality_configs=modality_configs,
            transforms=transforms,
            embodiment_tag=embodiment_tag,  # This will override the dataset's embodiment tag to "new_embodiment"
            video_backend=config.video_backend,
            num_terminal_frames = config.num_terminal_frames,
            async_frames_num=config.async_frames_num,
            speedup=config.speedup,
            speedup_strategy=config.speedup_strategy,
            seed=config.speedup_seed,
            language_augmentation=config.language_augmentation,
            language_augmentation_seed=config.language_augmentation_seed,
            episode_ids=(
                train_episode_ids_by_dataset[0]
                if train_episode_ids_by_dataset is not None
                else None
            ),
            dataset_index=0,
            use_step_weights=config.use_step_weighted_loss,
        )
        if val_episode_ids_by_dataset is not None:
            eval_transforms = build_transforms(data_config_cls, config.absolute)
            eval_transforms.eval()
            eval_last_transform = eval_transforms.transforms[-1]
            if not isinstance(eval_last_transform, GR00TTransform):
                raise ValueError("Last validation transform must be GR00TTransform")
            eval_last_transform.include_actions = True

            eval_dataset = LeRobotSingleDataset(
                dataset_path=config.dataset_path[0],
                modality_configs=modality_configs,
                transforms=eval_transforms,
                embodiment_tag=embodiment_tag,
                video_backend=config.video_backend,
                num_terminal_frames=config.num_terminal_frames,
                async_frames_num=config.async_frames_num,
                speedup=config.speedup,
                speedup_strategy=config.speedup_strategy,
                seed=config.speedup_seed,
                language_augmentation=False,
                language_augmentation_seed=config.language_augmentation_seed,
                episode_ids=val_episode_ids_by_dataset[0],
                randomize_async_frames=False,
                dataset_index=0,
                use_step_weights=config.use_step_weighted_loss,
            )
    else:
        single_datasets = []
        eval_datasets = []
        for dataset_index, p in enumerate(config.dataset_path):
            assert os.path.exists(p), f"Dataset path {p} does not exist"
            ## We use the same transforms, modality configs, and embodiment tag for all datasets here,
            ## in reality, you can use dataset from different modalities and embodiment tags
            dataset_transforms = (
                transforms
                if dataset_index == 0
                else build_transforms(data_config_cls, config.absolute)
            )
            dataset = LeRobotSingleDataset(
                dataset_path=p,
                modality_configs=modality_configs,
                transforms=dataset_transforms,
                embodiment_tag=embodiment_tag,
                video_backend=config.video_backend,
                num_terminal_frames=config.num_terminal_frames,
                async_frames_num=config.async_frames_num,
                speedup=config.speedup,
                speedup_strategy=config.speedup_strategy,
                seed=config.speedup_seed,
                language_augmentation=config.language_augmentation,
                language_augmentation_seed=config.language_augmentation_seed,
                episode_ids=(
                    train_episode_ids_by_dataset[dataset_index]
                    if train_episode_ids_by_dataset is not None
                    else None
                ),
                dataset_index=dataset_index,
                use_step_weights=config.use_step_weighted_loss,
            )
            single_datasets.append(dataset)

            if val_episode_ids_by_dataset is not None:
                eval_transforms = build_transforms(data_config_cls, config.absolute)
                eval_transforms.eval()
                eval_last_transform = eval_transforms.transforms[-1]
                if not isinstance(eval_last_transform, GR00TTransform):
                    raise ValueError("Last validation transform must be GR00TTransform")
                eval_last_transform.include_actions = True
                eval_datasets.append(
                    LeRobotSingleDataset(
                        dataset_path=p,
                        modality_configs=modality_configs,
                        transforms=eval_transforms,
                        embodiment_tag=embodiment_tag,
                        video_backend=config.video_backend,
                        num_terminal_frames=config.num_terminal_frames,
                        async_frames_num=config.async_frames_num,
                        speedup=config.speedup,
                        speedup_strategy=config.speedup_strategy,
                        seed=config.speedup_seed,
                        language_augmentation=False,
                        language_augmentation_seed=config.language_augmentation_seed,
                        episode_ids=val_episode_ids_by_dataset[dataset_index],
                        randomize_async_frames=False,
                        dataset_index=dataset_index,
                        use_step_weights=config.use_step_weighted_loss,
                    )
                )

        train_dataset = LeRobotMixtureDataset(
            data_mixture=[
                (dataset, 1.0)  # we will use equal weights for all datasets
                for dataset in single_datasets
            ],
            mode="train",
            balance_dataset_weights=config.balance_dataset_weights,
            balance_trajectory_weights=config.balance_trajectory_weights,
            seed=42,
            metadata_config={
                "percentile_mixing_method": "weighted_average",
            },
        )
        if eval_datasets:
            for dataset in eval_datasets:
                if dataset.tag not in train_dataset.common_state_action_dims_by_tag:
                    raise ValueError(
                        f"Validation dataset tag {dataset.tag!r} was not found in "
                        "the training mixture metadata"
                    )
                dataset.align_state_action_dims(
                    train_dataset.common_state_action_dims_by_tag[dataset.tag]
                )
                dataset.set_transforms_metadata(
                    train_dataset.merged_metadata[dataset.tag]
                )
            eval_dataset = ConcatDataset(eval_datasets)
        print(f"Loaded {len(single_datasets)} datasets, with {config.dataset_path} ")

    # ------------ step 2: load model ------------
    # First, get the data config to determine action horizon
    data_action_horizon = len(data_config_cls.action_indices)

    # Assert that the last transform is a GR00TTransform and has max_action_dim
    assert (
        hasattr(transforms, "transforms") and len(transforms.transforms) > 0
    ), "No transforms found"
    last_transform = transforms.transforms[-1]
    assert isinstance(last_transform, GR00TTransform), "Last transform must be GR00TTransform"
    assert hasattr(last_transform, "max_action_dim"), "GR00TTransform must have max_action_dim"
    valid_index = getattr(last_transform, "valid_index", None)
    data_max_action_dim = len(valid_index) if valid_index is not None else last_transform.max_action_dim
    data_max_state_dim = len(valid_index) if valid_index is not None else last_transform.max_state_dim

    # Load model
    model = GR00T_N1_5.from_pretrained(
        pretrained_model_name_or_path=config.base_model_path,
        tune_llm=config.tune_llm,  # backbone's LLM
        tune_visual=config.tune_visual,  # backbone's vision tower
        tune_projector=config.tune_projector,  # action head's projector
        tune_diffusion_model=config.tune_diffusion_model,  # action head's DiT
        async_frames_num=config.async_frames_num,
        use_dino_feature=config.use_dino_feature,
        dino_model_path=config.dino_model_path,
        use_status_embed=config.use_status_embed,
        flag_loss_weight=config.flag_loss_weight,
        use_action_smooth=config.use_action_smooth,
        smooth_loss_weight=config.smooth_loss_weight
    )

    # Update action_horizon and max_action_dim to match data config
    # Need to recreate action head with correct config since it was initialized with old config
    action_horizon_mismatch = data_action_horizon != model.action_head.config.action_horizon
    action_dim_mismatch = data_max_action_dim != model.action_head.config.action_dim
    state_dim_mismatch = data_max_state_dim != model.config.action_head_cfg['max_state_dim']

    if action_horizon_mismatch or action_dim_mismatch or state_dim_mismatch:
        # Store old values for logging
        old_action_horizon = model.action_head.config.action_horizon
        old_action_dim = model.action_head.config.action_dim
        old_state_sim = model.config.action_head_cfg['max_state_dim']
        model.config.action_head_cfg['max_state_dim'] = data_max_state_dim
        model.config.action_head_cfg['max_action_dim'] = data_max_action_dim
        print(
            f"Recreating action head with action_horizon {data_action_horizon} (was {old_action_horizon})"
        )
        if action_dim_mismatch:
            print(f"Updating max_action_dim {data_max_action_dim} (was {old_action_dim})")
        if state_dim_mismatch:
            print(f"Updating max_state_dim {data_max_state_dim} (was {old_state_sim})")

        # Update the action head config (need to copy to avoid modifying original)
        import copy

        new_action_head_config = copy.deepcopy(model.action_head.config)
        new_action_head_config.action_horizon = data_action_horizon
        new_action_head_config.action_dim = data_max_action_dim
        new_action_head_config.max_state_dim = data_max_state_dim

        # Import the FlowmatchingActionHead class
        from gr00t.model.action_head.flow_matching_action_head import (
            FlowmatchingActionHead,
        )

        # Create new action head with updated config
        new_action_head = FlowmatchingActionHead(new_action_head_config)

        # Copy the weights from the old action head to the new one
        if not action_dim_mismatch:
            print("Copying weights from old action head (compatible dimensions)")
            new_action_head.load_state_dict(model.action_head.state_dict(), strict=False)
        else:
            print(
                f"Partial weight copy: copying first {old_action_dim} dimensions, initializing last {data_max_action_dim - old_action_dim} dimensions randomly"
            )
            new_action_head.state_dict().update(
                _copy_partial_action_expert_weights(
                    model.action_head.state_dict(),
                    new_action_head.state_dict(),
                    old_action_dim,
                    data_max_action_dim,
                )
            )

        # Replace the action head
        model.action_head = new_action_head

        # Update model config AND the action_head_cfg dictionary that gets saved
        model.config.action_horizon = data_action_horizon
        model.action_horizon = data_action_horizon
        model.config.action_head_cfg["action_horizon"] = data_action_horizon
        model.config.action_head_cfg["action_dim"] = data_max_action_dim

        # Update the main model's action_dim for validation (critical for validate_inputs)
        model.config.action_dim = data_max_action_dim
        model.action_dim = data_max_action_dim

        # Set trainable parameters for the new action head
        model.action_head.set_trainable_parameters(
            tune_projector=config.tune_projector, tune_diffusion_model=config.tune_diffusion_model
        )

    # Set the model's compute_dtype to bfloat16
    model.compute_dtype = "bfloat16"
    model.config.compute_dtype = "bfloat16"
    

    if config.lora_rank > 0:
        model = get_lora_model(
            model,
            rank=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            action_head_only=not config.lora_full_model,
        )

    # 2.1 modify training args
    training_args = TrainingArguments(
        output_dir=config.output_dir,
        run_name=None,
        remove_unused_columns=False,
        deepspeed="",
        gradient_checkpointing=False,
        bf16=True,
        tf32=True,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        dataloader_num_workers=config.dataloader_num_workers,
        dataloader_pin_memory=False,
        # dataloader_prefetch_factor=None,
        dataloader_prefetch_factor=config.dataloader_prefetch_factor,
        dataloader_persistent_workers=config.dataloader_num_workers > 0,
        optim="adamw_torch",
        adam_beta1=0.95,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_steps=warmup_steps if config.lr_scheduler == "warmup_multistep" else 0,
        warmup_ratio=0.0 if config.lr_scheduler == "warmup_multistep" else config.warmup_ratio,
        lr_scheduler_type="constant" if config.lr_scheduler == "warmup_multistep" else "cosine",
        logging_steps=10.0,
        num_train_epochs=300,
        max_steps=config.max_steps,
        save_strategy="steps",
        save_steps=config.save_steps,
        eval_strategy="steps" if eval_dataset is not None else "no",
        eval_steps=(
            (config.val_steps or config.save_steps) if eval_dataset is not None else None
        ),
        save_total_limit=5,
        report_to=config.report_to,
        seed=42,
        do_eval=eval_dataset is not None,
        ddp_find_unused_parameters=False,
        ddp_bucket_cap_mb=100,
        torch_compile_mode=None,
    )
    training_args.use_warmup_multistep_lr = config.lr_scheduler == "warmup_multistep"
    training_args.multi_steps = config.multi_step
    training_args.decays = config.decay

    # 2.2 run experiment
    experiment = TrainRunner(
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        model=model,
        training_args=training_args,
        resume_from_checkpoint=config.resume,
        eval_seed=config.val_seed,
        use_step_weights=config.use_step_weighted_sample,
        step_weights_path=os.path.join(config.dataset_path[0], "meta/sampling_frequency.json")
    )

    # 2.3 run experiment
    experiment.train()


if __name__ == "__main__":
    # Parse arguments using tyro
    config = tyro.cli(ArgsConfig)

    # Print the tyro config
    print("\n" + "=" * 50)
    print("GR00T FINE-TUNING CONFIGURATION:")
    print("=" * 50)
    for key, value in vars(config).items():
        print(f"{key}: {value}")
    print("=" * 50 + "\n")

    available_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1

    # Validate GPU configuration
    assert (
        config.num_gpus <= available_gpus
    ), f"Number of GPUs requested ({config.num_gpus}) is greater than the available GPUs ({available_gpus})"
    assert config.num_gpus > 0, "Number of GPUs must be greater than 0"
    print(f"Using {config.num_gpus} GPUs")

    if config.num_gpus == 1:
        # Single GPU mode - set CUDA_VISIBLE_DEVICES=0
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        # Run the script normally
        main(config)
    else:
        if os.environ.get("IS_TORCHRUN", "0") == "1":
            main(config)
        else:
            # Multi-GPU mode - use torchrun
            script_path = Path(__file__).absolute()
            # Remove any existing CUDA_VISIBLE_DEVICES from environment
            if "CUDA_VISIBLE_DEVICES" in os.environ:
                del os.environ["CUDA_VISIBLE_DEVICES"]

            script_path = Path(__file__).absolute()

            # Use subprocess.run instead of os.system
            raw_args_list = sys.argv[1:]
            cmd = [
                "torchrun",
                "--standalone",
                f"--nproc_per_node={config.num_gpus}",
                "--nnodes=1",  # default to 1 node for now
                str(script_path),
                *raw_args_list,
            ]

            print("Running torchrun command: ", cmd)
            env = os.environ.copy()
            env["IS_TORCHRUN"] = "1"
            sys.exit(subprocess.run(cmd, env=env).returncode)
