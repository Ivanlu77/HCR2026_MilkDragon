"""LeRobot checkpoint adapter matching the version pinned by this repository."""

import numpy as np
import torch

from .protocol import JOINT_NAMES, validate_action


class LeRobotPolicy:
    def __init__(self, checkpoint: str, dataset_id: str, device: str, dataset_root: str | None = None):
        from lerobot.configs import PreTrainedConfig
        from lerobot.datasets import LeRobotDatasetMetadata
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        self.device = torch.device(device)
        self.metadata = LeRobotDatasetMetadata(dataset_id, root=dataset_root)
        config = PreTrainedConfig.from_pretrained(checkpoint)
        self.model = get_policy_class(config.type).from_pretrained(checkpoint)
        self.model.to(self.device).eval()
        self.model.config.device = device
        self.preprocess, self.postprocess = make_pre_post_processors(
            self.model.config, dataset_stats=self.metadata.stats
        )
        self.model.reset()

        action_names = self.metadata.features["action"]["names"]
        if list(action_names) != list(JOINT_NAMES):
            raise ValueError(f"dataset action order differs from SO-101 contract: {action_names}")

    def reset(self):
        self.model.reset()

    def predict(self, head_rgb: np.ndarray, wrist_rgb: np.ndarray, positions: list[float]):
        from lerobot.policies.utils import build_inference_frame

        observation = dict(zip(JOINT_NAMES, positions))
        observation.update(head=head_rgb, wrist=wrist_rgb)
        frame = build_inference_frame(
            observation=observation,
            ds_features=self.metadata.features,
            device=self.device,
        )
        with torch.inference_mode():
            action = self.postprocess(self.model.select_action(self.preprocess(frame)))
        return validate_action(action.squeeze(0).detach().cpu().tolist())
