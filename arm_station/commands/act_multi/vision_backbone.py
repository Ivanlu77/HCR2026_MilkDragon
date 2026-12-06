"""ACT Multi's shared DINOv2 and attention support, extracted without ACT Extra."""

from __future__ import annotations
from typing import TYPE_CHECKING, Any
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from lerobot.utils.import_utils import _transformers_available, require_package

if TYPE_CHECKING:
    from .configuration_act_multi import ACTMultiConfig
if TYPE_CHECKING or _transformers_available:
    from transformers import Dinov2Config, Dinov2Model


class ACTExtraAttention(nn.MultiheadAttention):
    """Use scaled dot-product attention without retaining unused attention matrices."""

    def forward(
        self, query: Tensor, key: Tensor, value: Tensor, **kwargs: Any
    ) -> tuple[Tensor, None]:
        kwargs["need_weights"] = False
        return super().forward(query, key, value, **kwargs)


class DINOv2Backbone(nn.Module):
    """Resize RGB [0,1] images, normalize once, and retain spatial patch tokens."""

    def __init__(self, config: ACTMultiConfig) -> None:
        super().__init__()
        require_package("transformers", extra="transformers-dep")
        if config.pretrained_backbone_weights is not None:
            self.vit = Dinov2Model.from_pretrained(config.pretrained_backbone_weights)
        else:
            architecture = {
                "hidden_size": 384,
                "num_hidden_layers": 12,
                "num_attention_heads": 6,
                "image_size": 518,
                "patch_size": 14,
                **config.backbone_config,
            }
            self.vit = Dinov2Model(Dinov2Config(**architecture))
        config.backbone_config = self.vit.config.to_dict()
        if self.vit.config.patch_size != 14 or self.vit.config.num_channels != 3:
            raise ValueError(
                "act_multi requires an RGB DINOv2 backbone with patch_size=14"
            )
        self.hidden_size = self.vit.config.hidden_size
        self.image_size = config.backbone_image_size
        self.frozen = config.freeze_backbone
        self.vit.requires_grad_(not self.frozen)
        self.register_buffer(
            "image_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "image_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def forward(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("Expected RGB images shaped (batch, 3, height, width)")
        if not images.is_floating_point():
            raise ValueError("Expected floating-point images in [0,1]")
        images = F.interpolate(
            images,
            size=(self.image_size, self.image_size),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
        images = (images - self.image_mean) / self.image_std
        if self.frozen:
            self.vit.eval()
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.frozen):
            tokens = self.vit(pixel_values=images).last_hidden_state[:, 1:]
        side = self.image_size // 14
        return tokens.transpose(1, 2).reshape(
            images.shape[0], self.hidden_size, side, side
        )
