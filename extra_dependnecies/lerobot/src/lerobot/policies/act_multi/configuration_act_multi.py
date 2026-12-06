"""Configuration for independent task-index-routed ACT experts."""

import math
from dataclasses import dataclass, field
from typing import Any

from lerobot.configs import NormalizationMode, PreTrainedConfig
from lerobot.optim import AdamWConfig


@PreTrainedConfig.register_subclass("act_multi")
@dataclass
class ACTMultiConfig(PreTrainedConfig):
    """One ordinary ACT expert per dataset task; only DINOv2 is shared by default.

    Dataset task indices are zero-based labels, not learned embeddings. Optional
    ``n_shared_layers`` shares the first N ACT encoder layers between experts.
    VAE encoders, decoders, projections and output heads always remain private.
    """

    n_obs_steps: int = 1
    chunk_size: int = 100
    n_action_steps: int = 100
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MEAN_STD,
        }
    )
    vision_backbone: str = "dinov2_vits14"
    pretrained_backbone_weights: str | None = "facebook/dinov2-small"
    backbone_config: dict = field(default_factory=dict)
    backbone_image_size: int = 224
    freeze_backbone: bool = True
    # Optional external box/presence weights, loaded after the action checkpoint.
    object_head_path: str | None = None
    # Automatically populated from dataset metadata by the policy constructor.
    num_tasks: int | None = None
    task_indices: list[int] = field(default_factory=list)
    task_names: list[str] = field(default_factory=list)
    default_task_index: int | None = None
    n_shared_layers: int = 0
    pre_norm: bool = False
    dim_model: int = 512
    n_heads: int = 8
    dim_feedforward: int = 3200
    feedforward_activation: str = "relu"
    n_encoder_layers: int = 4
    n_decoder_layers: int = 1
    use_vae: bool = True
    latent_dim: int = 32
    n_vae_encoder_layers: int = 4
    temporal_ensemble_coeff: float | None = None
    dropout: float = 0.1
    kl_weight: float = 10.0
    # Auxiliary current-frame completion classification directly from visual features.
    # Off in bare configs so existing checkpoints retain their original architecture;
    # the training launcher enables it for annotated datasets.
    use_task_complete_head: bool = False
    task_complete_embedding_dim: int = 128
    task_complete_loss_weight: float = 1.0
    # Applied per target timestep, independently of the observation's label.
    turning_point_loss_weight: float = 1.0
    # Compatibility name with ACT; in ACT Multi this applies throughout the dataset.
    stationary_pan_loss_weight: float = 1.0
    stationary_pan_joint_names: list[str] = field(
        default_factory=lambda: [
            "left_shoulder_pan.pos",
            "right_shoulder_pan.pos",
        ]
    )
    # Filled by the policy factory from dataset action metadata, then saved in checkpoints.
    action_feature_names: list[str] | None = None
    optimizer_lr: float = 1e-5
    optimizer_weight_decay: float = 1e-4
    optimizer_lr_backbone: float = 1e-5
    optimizer_fused: bool | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.vision_backbone != "dinov2_vits14":
            raise ValueError("act_multi supports vision_backbone='dinov2_vits14'")
        if self.n_obs_steps != 1 or not 1 <= self.n_action_steps <= self.chunk_size:
            raise ValueError("Require n_obs_steps=1 and 1 <= n_action_steps <= chunk_size")
        if self.temporal_ensemble_coeff is not None and self.n_action_steps != 1:
            raise ValueError("Temporal ensembling requires n_action_steps=1")
        if not 0 <= self.n_shared_layers <= self.n_encoder_layers:
            raise ValueError("n_shared_layers must be in 0..n_encoder_layers")
        if self.n_heads < 1 or self.dim_model < 4 or self.dim_model % 4 or self.dim_model % self.n_heads:
            raise ValueError("dim_model must be positive and divisible by 4 and n_heads")
        if min(self.n_encoder_layers, self.n_decoder_layers, self.n_vae_encoder_layers, self.latent_dim) < 1:
            raise ValueError("Transformer layer counts and latent_dim must be positive")
        if self.backbone_image_size < 14 or self.backbone_image_size % 14:
            raise ValueError("backbone_image_size must be a positive multiple of 14")
        if self.kl_weight < 0:
            raise ValueError("kl_weight must be nonnegative")
        if type(self.task_complete_embedding_dim) is not int or self.task_complete_embedding_dim < 1:
            raise ValueError("task_complete_embedding_dim must be a positive integer")
        if not math.isfinite(self.task_complete_loss_weight) or self.task_complete_loss_weight < 0:
            raise ValueError("task_complete_loss_weight must be finite and nonnegative")
        if not math.isfinite(self.turning_point_loss_weight) or self.turning_point_loss_weight < 1:
            raise ValueError("turning_point_loss_weight must be finite and >= 1.0")
        if not math.isfinite(self.stationary_pan_loss_weight) or self.stationary_pan_loss_weight < 1:
            raise ValueError("stationary_pan_loss_weight must be finite and >= 1.0")
        if not self.stationary_pan_joint_names or len(set(self.stationary_pan_joint_names)) != len(
            self.stationary_pan_joint_names
        ):
            raise ValueError("stationary_pan_joint_names must contain unique joint names")
        if self.normalization_mapping.get("VISUAL") != NormalizationMode.IDENTITY:
            raise ValueError("VISUAL normalization must be IDENTITY; DINOv2 normalizes images internally")
        self.validate_tasks()

    def validate_tasks(self, *, require_configured: bool = False) -> None:
        """Validate and persist the mapping from dataset task indices to expert slots."""
        if self.num_tasks is None:
            self.num_tasks = len(self.task_indices) or len(self.task_names) or None
        if self.num_tasks is None:
            if require_configured:
                raise ValueError("Supply dataset_meta to infer tasks, or configure num_tasks/task_indices")
            return
        if type(self.num_tasks) is not int or self.num_tasks < 1:
            raise ValueError("num_tasks must be a positive integer")
        if not self.task_indices:
            self.task_indices = list(range(self.num_tasks))
        if len(self.task_indices) != self.num_tasks or any(
            type(i) is not int or i < 0 for i in self.task_indices
        ):
            raise ValueError("task_indices must contain num_tasks nonnegative integer dataset labels")
        if len(set(self.task_indices)) != self.num_tasks:
            raise ValueError("task_indices must be unique")
        if self.task_names and (
            len(self.task_names) != self.num_tasks
            or any(not isinstance(name, str) or not name.strip() for name in self.task_names)
            or len(set(self.task_names)) != self.num_tasks
        ):
            raise ValueError("task_names must contain one unique nonempty name per task")
        if self.default_task_index is not None and self.default_task_index not in self.task_indices:
            raise ValueError("default_task_index must be one of the saved dataset task_indices")

    def configure_tasks(self, dataset_meta: Any) -> None:
        """Use the complete metadata task table, preserving existing checkpoint routing."""
        table = getattr(dataset_meta, "tasks", None)
        if table is None:
            count = int(dataset_meta.total_tasks)
            indices, names = list(range(count)), []
        else:
            rows = table.reset_index().to_dict("records")
            pairs = sorted(
                (int(row.get("task_index", i)), str(row.get("task", row.get("index", ""))))
                for i, row in enumerate(rows)
            )
            indices = [index for index, _ in pairs]
            names = [name for _, name in pairs]
        if not indices:
            raise ValueError("Dataset metadata has no tasks")
        if self.num_tasks is not None and self.num_tasks != len(indices):
            raise ValueError("num_tasks must equal the number of tasks in dataset metadata")
        if self.task_indices and self.task_indices != indices:
            raise ValueError("Dataset task indices differ from saved/configured expert routing")
        if self.task_names and names and self.task_names != names:
            raise ValueError("Dataset task names/order differ from saved/configured expert routing")
        self.num_tasks, self.task_indices = len(indices), indices
        if names:
            self.task_names = names
        self.validate_tasks(require_configured=True)

    def validate_features(self) -> None:
        if not self.image_features or any(
            len(f.shape) != 3 or f.shape[0] != 3 for f in self.image_features.values()
        ):
            raise ValueError("act_multi requires RGB image inputs")
        if self.action_feature is None:
            raise ValueError("act_multi requires an action output feature")

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr, weight_decay=self.optimizer_weight_decay, fused=self.optimizer_fused
        )

    def get_scheduler_preset(self) -> None:
        return None

    @property
    def observation_delta_indices(self) -> None:
        return None

    @property
    def action_delta_indices(self) -> list[int]:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None
