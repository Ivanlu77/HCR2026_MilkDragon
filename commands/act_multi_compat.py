"""ACT Multi checkpoint and native-camera compatibility adapters."""

from __future__ import annotations
import logging
from contextlib import contextmanager
from dataclasses import replace
from typing import Any


def remap_dinov2_attention_keys(state: dict, expected: set[str]) -> dict:
    """Map DINOv2 projection names across Transformers versions without altering tensors."""
    names = (
        (".attention.q_proj.", ".attention.attention.query."),
        (".attention.k_proj.", ".attention.attention.key."),
        (".attention.v_proj.", ".attention.attention.value."),
        (".attention.o_proj.", ".attention.output.dense."),
    )
    result = {}
    changed = 0
    for key, tensor in state.items():
        target = key
        if key not in expected and key.startswith("model.backbone.vit.encoder.layer."):
            for newer, older in names:
                for source, destination in ((newer, older), (older, newer)):
                    candidate = key.replace(source, destination)
                    if candidate in expected:
                        target = candidate
                        break
                if target != key:
                    break
        if target in result:
            raise ValueError(
                f"Checkpoint contains duplicate DINOv2 parameter aliases: {target}"
            )
        result[target] = tensor
        changed += target != key
    if changed:
        logging.getLogger(__name__).info(
            "Adapted %d DINOv2 attention parameter names", changed
        )
    return result


def load_act_multi_weights(
    model: Any, model_file: str, map_location: str, strict: bool
) -> Any:
    """Load all checkpoint weights strictly, including cross-version DINOv2 names."""
    from safetensors.torch import load_file

    # Load once on CPU; the policy loader moves the complete model onto its device afterward.
    state = remap_dinov2_attention_keys(
        load_file(model_file, device="cpu"), set(model.state_dict())
    )
    model.load_state_dict(state, strict=True)
    return model


def checkpoint_sized_features(config: Any, features: tuple) -> tuple:
    """Validate native RGB dimensions while retaining strict checks for other feature fields.

    Only validation descriptors are adapted. The actual frames are unmodified:
    DINOv2Backbone resizes each float RGB camera input inside the policy.
    """
    expected = config.input_features or {}
    adapted = []
    for feature in features:
        checkpoint_feature = expected.get(feature.name)
        if checkpoint_feature is not None and checkpoint_feature.type.value == "VISUAL":
            if (
                feature.kind != "rgb"
                or len(feature.shape) != 3
                or feature.shape[-1] != 3
                or min(feature.shape[:2]) <= 0
            ):
                raise ValueError(
                    f"Expected a positive-sized RGB camera frame: {feature.name}"
                )
            channels, height, width = checkpoint_feature.shape
            adapted.append(replace(feature, shape=(height, width, channels)))
        else:
            adapted.append(feature)
    return tuple(adapted)


@contextmanager
def adapted_dino_policy(policy_class):
    """Scope checkpoint and native-RGB compatibility to one DINOv2 policy class."""
    original_validator = policy_class.validate_chunk_input_features
    absent = object()
    original_attributes = {
        name: policy_class.__dict__.get(name, absent)
        for name in ("validate_chunk_input_features", "_load_as_safetensor")
    }

    def validate_native_rgb(self, features: tuple) -> None:
        original_validator(self, checkpoint_sized_features(self.config, features))

    def load_weights(cls, model, model_file, map_location, strict):
        return load_act_multi_weights(model, model_file, map_location, strict)

    policy_class.validate_chunk_input_features = validate_native_rgb
    policy_class._load_as_safetensor = classmethod(load_weights)
    try:
        yield policy_class
    finally:
        for name, original in original_attributes.items():
            if original is absent:
                delattr(policy_class, name)
            else:
                setattr(policy_class, name, original)
