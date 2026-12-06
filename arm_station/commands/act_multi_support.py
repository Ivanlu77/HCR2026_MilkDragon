"""ACT Multi (four task experts on one DINOv2 backbone) in the policy worker.

The policy package ``commands/act_multi`` is the act-infer branch's
``extra_dependnecies/lerobot/src/lerobot/policies/act_multi`` (commit
b389ffd), copied unchanged. Importing it registers the ``act_multi``
type with LeRobot, which then finds ``ACTMultiPolicy`` by its naming
convention: nothing in LeRobot is replaced.

The checkpoint chooses its expert by the exact task sentence
(``task_names`` in its config.json); a sentence it does not know is an
error, so arm_station always sends the model's own ``instruction``.
The cameras go in at their own size: the backbone resizes them to its
224 x 224 (``native_rgb``), as on the act-infer branch.
"""

from __future__ import annotations

import dataclasses

TYPE = 'act_multi'
_patched = False


def register() -> None:
    """Make ``act_multi`` checkpoints loadable; harmless to call twice."""
    from commands.act_multi import configuration_act_multi  # noqa: F401
    native_rgb()


def checkpoint_sized(config, features):
    """``features`` with each camera given the checkpoint's own size.

    Only what the check sees changes; the pictures are passed on at their
    size and resized inside the policy. Raises ValueError for a camera
    that is not a positive-sized RGB picture.
    """
    expected = config.input_features or {}
    out = []
    for feature in features:
        wanted = expected.get(feature.name)
        if wanted is not None and getattr(wanted.type, 'value', wanted.type) == 'VISUAL':
            if (feature.kind != 'rgb' or len(feature.shape) != 3
                    or feature.shape[-1] != 3 or min(feature.shape[:2]) <= 0):
                raise ValueError(f'Expected a positive-sized RGB camera frame: {feature.name}')
            channels, height, width = wanted.shape
            feature = dataclasses.replace(feature, shape=(height, width, channels))
        out.append(feature)
    return tuple(out)


def native_rgb() -> None:
    """Let ACTMultiPolicy take camera pictures of any size (once)."""
    global _patched
    if _patched:
        return
    from commands.act_multi.modeling_act_multi import ACTMultiPolicy
    original = ACTMultiPolicy.validate_chunk_input_features

    def validate(self, features):
        original(self, checkpoint_sized(self.config, features))

    ACTMultiPolicy.validate_chunk_input_features = validate
    _patched = True
