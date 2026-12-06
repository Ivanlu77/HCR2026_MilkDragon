"""Optional, separately saved box/presence head for ACT Multi's DINOv2 features."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn


OBJECT_NAMES = ("vial", "switch", "black_waste")
RIGHT_WRIST = "observation.images.right_wrist"


def canonical_key(key: str) -> str:
    """Normalize DINO attention names across supported Transformers versions."""
    for newer, older in (
        (".attention.q_proj.", ".attention.attention.query."),
        (".attention.k_proj.", ".attention.attention.key."),
        (".attention.v_proj.", ".attention.attention.value."),
        (".attention.o_proj.", ".attention.output.dense."),
    ):
        key = key.replace(newer, older)
    return key


def remap_backbone_state(state: dict[str, Tensor], expected: dict[str, Tensor]) -> dict[str, Tensor]:
    names = {canonical_key(key): key for key in expected}
    result = {}
    for key, value in state.items():
        target = names.get(canonical_key(key), key)
        if target in result:
            raise ValueError(f"Duplicate backbone parameter alias: {key}")
        result[target] = value
    return result


def backbone_fingerprint(backbone: nn.Module) -> str:
    """Fingerprint actual weights, preprocessing buffers and resize dimensions."""
    digest = hashlib.sha256(str(backbone.image_size).encode())
    state = {canonical_key(key): value for key, value in backbone.state_dict().items()}
    for key in sorted(state):
        value = state[key].detach().cpu().float().contiguous()
        digest.update(key.encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def task_object_mapping(config: Any) -> dict[int, str]:
    mapping = {}
    for index, name in zip(config.task_indices, config.task_names):
        text = name.lower()
        if "vial" in text:
            mapping[index] = "vial"
        elif "switch" in text or "light" in text:
            mapping[index] = "switch"
        elif any(word in text for word in ("trash", "waste", "bin")):
            mapping[index] = "black_waste"
    return mapping


class ACTObjectHead(nn.Module):
    """Spatial features -> one box/presence output for the requested object."""

    def __init__(self, in_channels: int, hidden_dim: int = 256, grid_size: int = 8,
                 objects: list[str] | tuple[str, ...] = OBJECT_NAMES, camera: str = RIGHT_WRIST) -> None:
        super().__init__()
        if min(in_channels, hidden_dim, grid_size) < 1 or len(objects) != len(set(objects)) or not objects:
            raise ValueError("Invalid object-head dimensions or object names")
        self.objects = tuple(objects)
        self.camera = camera
        self.head_config = {"in_channels": in_channels, "hidden_dim": hidden_dim, "grid_size": grid_size,
                            "objects": list(objects), "camera": camera}
        self.network = nn.Sequential(
            nn.Conv2d(in_channels, 64, 1), nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.GELU(), nn.AdaptiveAvgPool2d((grid_size, grid_size)),
            nn.Flatten(), nn.Linear(64 * grid_size * grid_size, hidden_dim), nn.GELU(), nn.Dropout(.15),
            nn.Linear(hidden_dim, len(objects) * 5),
        )

    def forward(self, features: Tensor, object_indices: Tensor) -> tuple[Tensor, Tensor]:
        if object_indices.shape != (features.shape[0],) or object_indices.dtype != torch.long:
            raise ValueError("Expected one int64 object index per image")
        if torch.any((object_indices < 0) | (object_indices >= len(self.objects))):
            raise ValueError("Object index outside the saved head's mapping")
        raw = self.network(features).reshape(-1, len(self.objects), 5)
        selected = raw[torch.arange(len(features), device=features.device), object_indices]
        center = selected[:, :2].sigmoid()
        size = selected[:, 2:4].sigmoid() * 2 * torch.minimum(center, 1 - center)
        return torch.cat((center, size), dim=-1), selected[:, 4]


def load_object_head(path: str | Path, backbone: nn.Module) -> tuple[ACTObjectHead, dict[str, Any]]:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("format") != "act_multi_object_head_v1":
        raise ValueError("Expected a separately exported ACT Multi object-head checkpoint")
    if saved["backbone_fingerprint"] != backbone_fingerprint(backbone):
        raise ValueError("Object head was trained with different backbone weights or image size; use its original ACT checkpoint")
    head = ACTObjectHead(**saved["head_config"])
    if head.head_config["in_channels"] != backbone.hidden_size:
        raise ValueError("Object head's input dimension differs from the ACT backbone")
    head.load_state_dict(saved["state_dict"], strict=True)
    head.requires_grad_(False).eval()
    return head, saved
