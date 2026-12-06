"""One shared DINOv2, task-index routing, and independent full-size ACT experts."""

from copy import copy
from itertools import chain
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from lerobot.policies.act.modeling_act import (
    ACTDecoder,
    ACTEncoder,
    ACTPolicy,
    ACTSinusoidalPositionEmbedding2d,
    ACTTemporalEnsembler,
    create_sinusoidal_pos_embedding,
)
from .vision_backbone import ACTExtraAttention, DINOv2Backbone
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE

from .configuration_act_multi import ACTMultiConfig
from .object_head import load_object_head as load_external_object_head


def _efficient_attention(module: nn.Module, config: ACTMultiConfig) -> None:
    """Retain parameter names and initialization while omitting unused attention matrices."""
    for parent in list(module.modules()):
        for name, attention in list(parent.named_children()):
            if isinstance(attention, nn.MultiheadAttention):
                replacement = ACTExtraAttention(config.dim_model, config.n_heads, dropout=config.dropout)
                replacement.load_state_dict(attention.state_dict())
                parent.add_module(name, replacement)


def _binary_targets(batch: dict[str, Any], key: str, shape: tuple[int, ...], device: torch.device) -> Tensor:
    """Validate annotation coordinates without broadcasting a frame across a chunk."""
    if key not in batch:
        raise ValueError(f"Enabled ACT Multi loss requires batch[{key!r}] from the annotated dataset")
    labels = torch.as_tensor(batch[key], device=device)
    if labels.shape == (*shape, 1):
        labels = labels.squeeze(-1)
    if labels.ndim == 0 and shape == (1,):
        labels = labels.reshape(1)
    if len(shape) == 2 and shape[1] == 1 and labels.shape == (shape[0],):
        labels = labels.unsqueeze(-1)
    if tuple(labels.shape) != shape:
        raise ValueError(
            f"{key} must have shape {shape} (optionally with a trailing singleton); "
            f"got {tuple(labels.shape)}. Turning-point labels must align with every action target frame."
        )
    if labels.is_complex() or not torch.all((labels == 0) | (labels == 1)):
        raise ValueError(f"{key} must contain only boolean or 0/1 labels")
    return labels.bool()


class ACTTaskExpert(nn.Module):
    """Ordinary ACT expert, excluding its external ViT and optional shared encoder prefix."""

    def __init__(self, config: ACTMultiConfig, vision_dim: int) -> None:
        super().__init__()
        self.config = config
        dim = config.dim_model
        action_dim = config.action_feature.shape[0]
        private_config = copy(config)
        private_config.n_encoder_layers -= config.n_shared_layers
        self.encoder = ACTEncoder(private_config)
        self.decoder = ACTDecoder(config)
        self.encoder_latent_input_proj = nn.Linear(config.latent_dim, dim)
        if config.robot_state_feature:
            self.encoder_robot_state_input_proj = nn.Linear(config.robot_state_feature.shape[0], dim)
        if config.env_state_feature:
            self.encoder_env_state_input_proj = nn.Linear(config.env_state_feature.shape[0], dim)
        self.encoder_img_feat_input_proj = nn.Conv2d(vision_dim, dim, 1)
        self.encoder_cam_feat_pos_embed = ACTSinusoidalPositionEmbedding2d(dim // 2)
        self.camera_embed = nn.Embedding(len(config.image_features), dim)
        num_prefix_tokens = 1 + bool(config.robot_state_feature) + bool(config.env_state_feature)
        self.encoder_1d_feature_pos_embed = nn.Embedding(num_prefix_tokens, dim)
        self.decoder_pos_embed = nn.Embedding(config.chunk_size, dim)
        self.action_head = nn.Linear(dim, action_dim)
        if config.use_vae:
            self.vae_encoder = ACTEncoder(config, is_vae_encoder=True)
            self.vae_encoder_cls_embed = nn.Embedding(1, dim)
            if config.robot_state_feature:
                self.vae_encoder_robot_state_input_proj = nn.Linear(config.robot_state_feature.shape[0], dim)
            self.vae_encoder_action_input_proj = nn.Linear(action_dim, dim)
            self.vae_encoder_latent_output_proj = nn.Linear(dim, config.latent_dim * 2)
            vae_tokens = 1 + bool(config.robot_state_feature) + config.chunk_size
            self.register_buffer("vae_encoder_pos_enc", create_sinusoidal_pos_embedding(vae_tokens, dim))
        for parameter in chain(self.encoder.parameters(), self.decoder.parameters()):
            if parameter.ndim > 1:
                nn.init.xavier_uniform_(parameter)
        _efficient_attention(self, config)

    def forward(
        self,
        batch: dict[str, Any],
        camera_features: list[Tensor],
        shared_encoder: ACTEncoder | None,
    ) -> tuple[Tensor, tuple[Tensor | None, Tensor | None]]:
        reference = camera_features[0]
        batch_size = reference.shape[0]
        mu = log_variance = None
        if self.config.use_vae and self.training:
            if ACTION not in batch:
                raise ValueError("ACT VAE training requires demonstrated action targets")
            prefix = [self.vae_encoder_cls_embed.weight.expand(batch_size, -1)]
            if self.config.robot_state_feature:
                prefix.append(self.vae_encoder_robot_state_input_proj(batch[OBS_STATE]))
            prefix_tokens = torch.stack(prefix, dim=1)
            vae_inputs = torch.cat([prefix_tokens, self.vae_encoder_action_input_proj(batch[ACTION])], dim=1)
            prefix_mask = torch.zeros(prefix_tokens.shape[:2], dtype=torch.bool, device=reference.device)
            mask = torch.cat([prefix_mask, batch["action_is_pad"].bool()], dim=1)
            encoded = self.vae_encoder(
                vae_inputs.transpose(0, 1),
                pos_embed=self.vae_encoder_pos_enc.unsqueeze(1),
                key_padding_mask=mask,
            )[0]
            mu, log_variance = self.vae_encoder_latent_output_proj(encoded).chunk(2, dim=-1)
            latent = mu + (log_variance / 2).exp() * torch.randn_like(mu)
        else:
            latent = self.encoder_latent_input_proj.weight.new_zeros(batch_size, self.config.latent_dim)
        tokens = [self.encoder_latent_input_proj(latent)]
        if self.config.robot_state_feature:
            tokens.append(self.encoder_robot_state_input_proj(batch[OBS_STATE]))
        if self.config.env_state_feature:
            tokens.append(self.encoder_env_state_input_proj(batch[OBS_ENV_STATE]))
        token_groups = [torch.stack(tokens)]
        positions = [self.encoder_1d_feature_pos_embed.weight.unsqueeze(1).expand(-1, batch_size, -1)]
        for index, features in enumerate(camera_features):
            position = self.encoder_cam_feat_pos_embed(features).to(features.dtype)
            position = position + self.camera_embed.weight[index].view(1, -1, 1, 1)
            token_groups.append(self.encoder_img_feat_input_proj(features).flatten(2).permute(2, 0, 1))
            positions.append(position.flatten(2).permute(2, 0, 1).expand(-1, batch_size, -1))
        encoded, position = torch.cat(token_groups), torch.cat(positions)
        if shared_encoder is not None:
            encoded = shared_encoder(encoded, pos_embed=position)
        encoded = self.encoder(encoded, pos_embed=position)
        queries = encoded.new_zeros(self.config.chunk_size, batch_size, self.config.dim_model)
        decoded = self.decoder(
            queries,
            encoded,
            encoder_pos_embed=position,
            decoder_pos_embed=self.decoder_pos_embed.weight.unsqueeze(1),
        )
        return self.action_head(decoded.transpose(0, 1)), (mu, log_variance)


class ACTMulti(nn.Module):
    """Compute shared visual features once, then execute only the selected task experts."""

    def __init__(self, config: ACTMultiConfig, *, initialize_backbone: bool = True) -> None:
        super().__init__()
        self.config = config
        # Keep runtime dataset metadata out of deep copies; only this local field is changed.
        backbone_config = copy(config)
        if not initialize_backbone or config.pretrained_path:
            if not config.backbone_config:
                raise ValueError("Loading an act_multi checkpoint requires its saved backbone_config")
            backbone_config.pretrained_backbone_weights = None
        self.backbone = DINOv2Backbone(backbone_config)
        config.backbone_config = backbone_config.backbone_config
        if config.n_shared_layers:
            shared_config = copy(config)
            shared_config.n_encoder_layers = config.n_shared_layers
            self.shared_encoder = ACTEncoder(shared_config)
            # Apply the final normalization only after each expert's complete encoder.
            self.shared_encoder.norm = nn.Identity()
            for parameter in self.shared_encoder.parameters():
                if parameter.ndim > 1:
                    nn.init.xavier_uniform_(parameter)
            _efficient_attention(self.shared_encoder, config)
        else:
            self.shared_encoder = None
        self.experts = nn.ModuleList(
            [ACTTaskExpert(config, self.backbone.hidden_size) for _ in range(config.num_tasks)]
        )
        if config.use_task_complete_head:
            self.status_embedding = nn.Sequential(
                nn.Linear(self.backbone.hidden_size * len(config.image_features), config.task_complete_embedding_dim),
                nn.GELU(),
            )
            self.task_complete_head = nn.Linear(config.task_complete_embedding_dim, 1)
        self.register_buffer(
            "dataset_task_indices", torch.tensor(config.task_indices, dtype=torch.long), persistent=False
        )
        self._name_to_index = dict(
            zip(config.task_names, config.task_indices, strict=bool(config.task_names))
        )

    def route_tasks(self, batch: dict[str, Any]) -> Tensor:
        """Use dataset task_index for training; accept a saved name/default index for inference."""
        reference = batch[next(iter(self.config.image_features))]
        batch_size, device = reference.shape[0], reference.device
        raw = batch.get("task_index")
        if raw is None:
            if self.training:
                raise ValueError("act_multi training requires batch['task_index'] from the dataset")
            names = batch.get("task")
            if (
                isinstance(names, str)
                and not names.strip()
                or isinstance(names, (list, tuple))
                and all(isinstance(name, str) and not name.strip() for name in names)
            ):
                names = None
            if names is not None:
                if isinstance(names, str):
                    names = [names] * batch_size
                if len(names) != batch_size or any(name not in self._name_to_index for name in names):
                    raise ValueError("Unknown task name or batch size; supply a saved task_index")
                raw = [self._name_to_index[name] for name in names]
            elif self.config.default_task_index is not None:
                raw = self.config.default_task_index
            else:
                raise ValueError("Supply task_index, a saved task name, or default_task_index")
        labels = torch.as_tensor(raw, device=device)
        if labels.dtype == torch.bool or labels.is_floating_point() or labels.is_complex():
            raise ValueError("task_index must contain integer dataset labels")
        labels = labels.reshape(-1)
        if labels.numel() == 1:
            labels = labels.expand(batch_size)
        if labels.numel() != batch_size:
            raise ValueError("Expected one task_index per batch sample")
        matches = labels[:, None] == self.dataset_task_indices[None, :]
        if not matches.any(dim=1).all():
            raise ValueError(f"Unknown task_index; expected one of {self.config.task_indices}")
        return matches.long().argmax(dim=1)

    def encode_images(self, batch: dict[str, Any]) -> list[Tensor]:
        return [self.backbone(batch[key]) for key in self.config.image_features]

    def completion_logits(self, features: list[Tensor]) -> Tensor:
        """No action, state, route or ACT transformer enters the status branch."""
        if not self.config.use_task_complete_head:
            raise ValueError("Enable use_task_complete_head to predict task completion")
        pooled = torch.cat([feature.mean(dim=(-2, -1)) for feature in features], dim=-1)
        return self.task_complete_head(self.status_embedding(pooled)).squeeze(-1)

    def forward(
        self, batch: dict[str, Any], *, return_status: bool = False,
        image_features: list[Tensor] | None = None,
    ) -> tuple[Tensor, tuple, Tensor] | tuple[Tensor, tuple, Tensor, Tensor]:
        routes = self.route_tasks(batch)
        batch_size = routes.shape[0]
        features = self.encode_images(batch) if image_features is None else image_features
        actions = mu = log_variance = None
        for index in routes.unique(sorted=True).tolist():
            selected = torch.where(routes == index)[0]
            subset = {
                key: value.index_select(0, selected)
                if isinstance(value, Tensor) and value.ndim and value.shape[0] == batch_size
                else value
                for key, value in batch.items()
            }
            prediction, (head_mu, head_log_variance) = self.experts[index](
                subset,
                [feature.index_select(0, selected) for feature in features],
                self.shared_encoder,
            )
            if actions is None:
                actions = prediction.new_zeros(batch_size, *prediction.shape[1:])
            actions = actions.index_copy(0, selected, prediction)
            if head_mu is not None:
                if mu is None:
                    mu = head_mu.new_zeros(batch_size, self.config.latent_dim)
                    log_variance = head_log_variance.new_zeros(batch_size, self.config.latent_dim)
                mu = mu.index_copy(0, selected, head_mu)
                log_variance = log_variance.index_copy(0, selected, head_log_variance)
        if actions is None:
            raise ValueError("Empty batches are unsupported")
        if return_status:
            return actions, (mu, log_variance), routes, self.completion_logits(features)
        return actions, (mu, log_variance), routes


class ACTMultiPolicy(ACTPolicy):
    """Full ACT experts selected by dataset task indices, without language MLP or AdaLN."""

    config_class = ACTMultiConfig
    name = "act_multi"
    _fsdp_wrap_modules = ["ACTEncoderLayer", "ACTDecoderLayer"]

    def __init__(
        self,
        config: ACTMultiConfig,
        *,
        dataset_meta: Any = None,
        initialize_backbone: bool = True,
        **kwargs: Any,
    ) -> None:
        PreTrainedPolicy.__init__(self, config)
        metadata = (
            dataset_meta if dataset_meta is not None else getattr(config, "_runtime_dataset_meta", None)
        )
        if metadata is not None:
            config.configure_tasks(metadata)
            required = []
            if config.use_task_complete_head:
                required.append("task_complete")
            if config.turning_point_loss_weight > 1:
                required.append("turning_point")
            for key in required:
                feature = metadata.features.get(key, {})
                if feature.get("dtype") != "bool" or tuple(feature.get("shape", ())) != (1,):
                    raise ValueError(f"Enabled ACT Multi loss requires registered scalar bool feature {key!r}")
        config.validate_tasks(require_configured=True)
        config.validate_features()
        if config.action_feature_names is None and metadata is not None:
            names = metadata.features.get(ACTION, {}).get("names")
            if isinstance(names, dict):
                names = [name for group in names.values() for name in group]
            if names is not None:
                config.action_feature_names = list(names)
        self._pan_indices: list[int] = []
        if config.stationary_pan_loss_weight > 1:
            names = config.action_feature_names
            if names is None or len(names) != config.action_feature.shape[0]:
                raise ValueError("Pan weighting requires action_feature_names matching the action dimension")
            missing = [name for name in config.stationary_pan_joint_names if name not in names]
            if missing:
                raise ValueError(f"Shoulder-pan joints missing from action_feature_names: {missing}")
            self._pan_indices = [names.index(name) for name in config.stationary_pan_joint_names]
        self.model = ACTMulti(config, initialize_backbone=initialize_backbone)
        if config.temporal_ensemble_coeff is not None:
            self.temporal_ensembler = ACTTemporalEnsembler(config.temporal_ensemble_coeff, config.chunk_size)
        self.reset()

    @classmethod
    def from_pretrained(cls, *args: Any, **kwargs: Any):
        """The policy checkpoint already contains the ViT weights; avoid a backbone download."""
        kwargs["initialize_backbone"] = False
        policy = super().from_pretrained(*args, **kwargs)
        if policy.config.object_head_path:
            policy.load_object_head(policy.config.object_head_path)
        return policy

    def load_object_head(self, path: str, task_to_object: dict[int, str] | None = None) -> None:
        """Attach an external head after loading ACT; verify exact backbone compatibility.

        The head is deliberately excluded from action-policy state_dict/optimizers.
        Keep the extra file alongside the action checkpoint when deploying.
        """
        head, metadata = load_external_object_head(path, self.model.backbone)
        if head.camera not in self.config.image_features:
            raise ValueError(f"Object head requires policy camera {head.camera}")
        mapping = {int(key): value for key, value in metadata["task_to_object"].items()}
        if task_to_object is not None:
            mapping = dict(task_to_object)
        if any(value not in head.objects for value in mapping.values()):
            raise ValueError("Task/object mapping contains an object absent from the head")
        # These external inference weights must not change the ACT checkpoint schema.
        object.__setattr__(self, "_object_box_head", head)
        self._object_task_mapping = mapping
        self.config.object_head_path = str(path)

    def _object_prediction(self, batch: dict[str, Any], features: Tensor,
                           object_name: str | list[str] | None = None) -> dict[str, Tensor]:
        head = getattr(self, "_object_box_head", None)
        if head is None:
            raise ValueError("Load the extra object-head weights with policy.load_object_head(path) first")
        if object_name is None:
            slots = self.model.route_tasks(batch).tolist()
            tasks = [self.config.task_indices[index] for index in slots]
            try:
                names = [self._object_task_mapping[task] for task in tasks]
            except KeyError as exc:
                raise ValueError("No object mapping for this task; pass object_name or task_to_object explicitly") from exc
        else:
            names = [object_name] * len(features) if isinstance(object_name, str) else object_name
        if len(names) != len(features) or any(name not in head.objects for name in names):
            raise ValueError(f"Provide one object name per image from {head.objects}")
        indices = torch.tensor([head.objects.index(name) for name in names], device=features.device)
        head.to(device=features.device, dtype=features.dtype).eval()
        boxes, logits = head(features, indices)
        return {"bbox_xywh": boxes, "presence_probability": logits.sigmoid(),
                "object_index": indices, "is_right": boxes[:, 0] >= .5}

    @torch.no_grad()
    def predict_object(self, batch: dict[str, Any], object_name: str | list[str] | None = None) -> dict[str, Tensor]:
        """Right-wrist box/presence only; object_name can bypass ACT task routing."""
        self.eval()
        head = getattr(self, "_object_box_head", None)
        if head is None:
            raise ValueError("Call load_object_head(path) before predicting objects")
        features = self.model.backbone(batch[head.camera])
        return self._object_prediction(batch, features, object_name)

    @torch.no_grad()
    def predict_action_chunk_with_object(self, batch: dict[str, Any],
                                         object_name: str | list[str] | None = None) -> tuple[Tensor, dict[str, Tensor]]:
        """Actions and boxes sharing a single DINO forward per camera.

        Inputs use the normal ACT processor contract: RGB float [0,1], with
        normalized state. Boxes are normalized cx,cy,w,h in the right image.
        This method predicts a full chunk; it does not consume the action queue.
        """
        self.eval()
        head = getattr(self, "_object_box_head", None)
        if head is None:
            raise ValueError("Call load_object_head(path) before predicting objects")
        features = self.model.encode_images(batch)
        actions = self.model(batch, image_features=features)[0]
        right_features = features[list(self.config.image_features).index(head.camera)]
        return actions, self._object_prediction(batch, right_features, object_name)

    def reset(self) -> None:
        super().reset()
        self._last_routes = None

    @torch.no_grad()
    def select_action(self, batch: dict[str, Any]) -> Tensor:
        self.eval()
        routes = self.model.route_tasks(batch)
        if self._last_routes is None or not torch.equal(routes, self._last_routes):
            self.reset()
        self._last_routes = routes.detach().clone()
        return super().select_action(batch)

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Any]) -> Tensor:
        self.eval()
        return self.model(batch)[0]

    @torch.no_grad()
    def predict_task_completion(self, batch: dict[str, Any]) -> Tensor:
        """Return one current-frame probability per sample; no task route is needed."""
        self.eval()
        return self.model.completion_logits(self.model.encode_images(batch)).sigmoid()

    @torch.no_grad()
    def predict_action_chunk_with_status(self, batch: dict[str, Any]) -> tuple[Tensor, Tensor]:
        """Predict actions and current-frame completion with one visual pass per camera."""
        self.eval()
        actions, _, _, logits = self.model(batch, return_status=True)
        return actions, logits.sigmoid()

    def forward(self, batch: dict[str, Any]) -> tuple[Tensor, dict[str, float]]:
        logits = None
        if self.config.use_task_complete_head:
            actions, (mu, log_variance), routes, logits = self.model(batch, return_status=True)
        else:
            actions, (mu, log_variance), routes = self.model(batch)
        valid = ~batch["action_is_pad"].bool()
        error = (actions - batch[ACTION]).abs()
        denominator = (valid.sum() * actions.shape[-1]).clamp_min(1)
        unweighted_l1 = (error * valid.unsqueeze(-1)).sum() / denominator
        weighted_error = error
        if self.config.stationary_pan_loss_weight > 1:
            weights = error.new_ones(error.shape[-1])
            weights[self._pan_indices] = self.config.stationary_pan_loss_weight
            weighted_error = error * weights
        turning = None
        if self.config.turning_point_loss_weight > 1:
            turning = _binary_targets(batch, "turning_point", tuple(valid.shape), actions.device)
            if "turning_point_is_pad" in batch:
                turning = turning & ~_binary_targets(
                    batch, "turning_point_is_pad", tuple(valid.shape), actions.device
                )
            frame_weights = 1 + turning.to(error.dtype) * (self.config.turning_point_loss_weight - 1)
            weighted_error = weighted_error * frame_weights.unsqueeze(-1)
        l1 = (weighted_error * valid.unsqueeze(-1)).sum() / denominator
        loss = l1
        metrics = {
            "l1_loss": l1.item(),
            "active_experts": float(routes.unique().numel()),
            "num_experts": float(self.config.num_tasks),
        }
        if self.config.stationary_pan_loss_weight > 1 or turning is not None:
            metrics["l1_loss_unweighted"] = unweighted_l1.item()
        if turning is not None:
            marked = turning & valid
            metrics["turning_point_frames"] = float(marked.sum().item())
            metrics["turning_point_l1_loss"] = (
                (error * marked.unsqueeze(-1)).sum() / (marked.sum() * actions.shape[-1]).clamp_min(1)
            ).item()
        if self.config.stationary_pan_loss_weight > 1:
            pan_error = error[..., self._pan_indices]
            metrics["stationary_pan_l1_loss"] = (
                (pan_error * valid.unsqueeze(-1)).sum() / (valid.sum() * len(self._pan_indices)).clamp_min(1)
            ).item()
            for name, joint_index in zip(
                self.config.stationary_pan_joint_names, self._pan_indices, strict=True
            ):
                metrics[f"l1_{name.removesuffix('.pos')}"] = (
                    (error[..., joint_index] * valid).sum() / valid.sum().clamp_min(1)
                ).item()
        if logits is not None:
            target = _binary_targets(batch, "task_complete", (actions.shape[0],), actions.device)
            completion_valid = torch.ones_like(target)
            if "task_complete_is_pad" in batch:
                completion_valid &= ~_binary_targets(
                    batch, "task_complete_is_pad", (actions.shape[0],), actions.device
                )
            # Compute BCE in fp32 for autocast stability; it supervises the current
            # image once per sample and is independent of chunk length and padding.
            bce = F.binary_cross_entropy_with_logits(logits.float(), target.float(), reduction="none")
            completion_loss = (bce * completion_valid).sum() / completion_valid.sum().clamp_min(1)
            loss = loss + self.config.task_complete_loss_weight * completion_loss
            metrics["task_complete_loss"] = completion_loss.item()
            metrics["task_complete_accuracy"] = (
                (((logits >= 0) == target) & completion_valid).sum() / completion_valid.sum().clamp_min(1)
            ).item()
        if mu is not None:
            kl = (-0.5 * (1 + log_variance - mu.square() - log_variance.exp())).sum(-1).mean()
            loss = loss + self.config.kl_weight * kl
            metrics["kld_loss"] = kl.item()
        for index in routes.unique().tolist():
            mask = valid & (routes == index).unsqueeze(-1)
            task_l1 = (weighted_error * mask.unsqueeze(-1)).sum() / (
                mask.sum() * actions.shape[-1]
            ).clamp_min(1)
            metrics[f"l1_task_{self.config.task_indices[index]}"] = task_l1.item()
        return loss, metrics
