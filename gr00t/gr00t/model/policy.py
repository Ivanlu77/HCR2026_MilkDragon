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
import copy
from abc import ABC, abstractmethod
from pathlib import Path
from types import MethodType
from typing import Any, Dict, Optional, Union

import numpy as np
import torch
from transformers.feature_extraction_utils import BatchFeature
from huggingface_hub import snapshot_download
from huggingface_hub.errors import HFValidationError, RepositoryNotFoundError

from gr00t.data.dataset import ModalityConfig
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.schema import DatasetMetadata
from gr00t.data.transform.base import ComposedModalityTransform
from gr00t.model.gr00t_n1 import GR00T_N1_5

COMPUTE_DTYPE = torch.bfloat16


def _iter_transforms(transform):
    if transform is None:
        return
    yield transform
    for child in getattr(transform, "transforms", []) or []:
        yield from _iter_transforms(child)


def _move_value(value, device: torch.device, dtype: torch.dtype):
    """Move nested model inputs while preserving non-tensor values."""
    if isinstance(value, torch.Tensor):
        if torch.is_floating_point(value):
            return value.to(device=device, dtype=dtype)
        return value.to(device=device)
    if isinstance(value, dict):
        return {key: _move_value(item, device, dtype) for key, item in value.items()}
    if isinstance(value, list):
        return [_move_value(item, device, dtype) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_value(item, device, dtype) for item in value)
    return value


def _move_batch_feature(
    value: BatchFeature, device: torch.device, dtype: torch.dtype | None = None
) -> BatchFeature:
    return BatchFeature(data={
        key: _move_value(
            item,
            device,
            dtype if dtype is not None else (
                item.dtype if isinstance(item, torch.Tensor) and torch.is_floating_point(item)
                else torch.float32
            ),
        )
        for key, item in value.items()
    })

class BasePolicy(ABC):
    @abstractmethod
    def get_action(self, observations: Dict[str, Any]) -> Dict[str, Any]:
        """
        Abstract method to get the action for a given state.

        Args:
            observations: The observations from the environment.

        Returns:
            The action to take in the environment in dictionary format.
        """
        raise NotImplementedError

    @abstractmethod
    def get_modality_config(self) -> Dict[str, ModalityConfig]:
        """
        Return the modality config of the policy.
        """
        raise NotImplementedError


class Gr00tPolicy(BasePolicy):
    """
    A wrapper for Gr00t model checkpoints that handles loading the model, applying transforms,
    making predictions, and unapplying transforms. This loads some custom configs, stats
    and metadata related to the model checkpoints used
    in the Gr00t model.
    """

    def __init__(
        self,
        model_path: str,
        embodiment_tag: Union[str, EmbodimentTag],
        modality_config: Dict[str, ModalityConfig],
        modality_transform: ComposedModalityTransform,
        denoising_steps: Optional[int] = None,
        device: Union[int, str] = "cuda" if torch.cuda.is_available() else "cpu",
        metadata_name: str = 'metadata.json', 
    ):
        """
        Initialize the Gr00tPolicy.

        Args:
            model_path (str): Path to the model checkpoint directory or the huggingface hub id.
            modality_config (Dict[str, ModalityConfig]): The modality config for the model.
            modality_transform (ComposedModalityTransform): The modality transform for the model.
            embodiment_tag (Union[str, EmbodimentTag]): The embodiment tag for the model.
            denoising_steps: Number of denoising steps to use for the action head.
            device (Union[int, str]): Device to run the model on.
        """
        try:
            # NOTE(YL) this returns the local path to the model which is normally
            # saved in ~/.cache/huggingface/hub/
            model_path = snapshot_download(model_path, repo_type="model")
            # HFValidationError, RepositoryNotFoundError
        except (HFValidationError, RepositoryNotFoundError):
            print(
                f"Model not found or avail in the huggingface hub. Loading from local path: {model_path}"
            )

        self._modality_config = modality_config
        self._modality_transform = modality_transform
        self._modality_transform.eval()  # set this to eval mode
        self.model_path = Path(model_path)
        self.device = device

        # Convert string embodiment tag to EmbodimentTag enum if needed
        if isinstance(embodiment_tag, str):
            self.embodiment_tag = EmbodimentTag(embodiment_tag)
        else:
            self.embodiment_tag = embodiment_tag

        # Load model
        self._load_model(model_path)
        # Load transforms
        self._load_metadata(self.model_path / "experiment_cfg", metadata_name)
        # Load horizons
        self._load_horizons()

        if denoising_steps is not None:
            if hasattr(self.model, "action_head") and hasattr(
                self.model.action_head, "num_inference_timesteps"
            ):
                self.model.action_head.num_inference_timesteps = denoising_steps
                print(f"Set action denoising steps to {denoising_steps}")

    def apply_transforms(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply transforms to the observation.

        Args:
            obs (Dict[str, Any]): The observation to transform.

        Returns:
            Dict[str, Any]: The transformed observation.
        """
        # Ensure correct dimensions before applying transforms
        return self._modality_transform(obs)

    def unapply_transforms(self, action: Dict[str, Any]) -> Dict[str, Any]:
        """
        Unapply transforms to the action.

        Args:
            action (Dict[str, Any]): The action to unapply transforms to.

        Returns:
            Dict[str, Any]: The untransformed action.
        """
        return self._modality_transform.unapply(action)

    def get_action(self, observations: Dict[str, Any], rtc_return = False) -> Dict[str, Any]:
        """
        Make a prediction with the model.
        Args:
            obs (Dict[str, Any]): The observation to make a prediction for.

        e.g. obs = {
            "video.<>": np.ndarray,  # (T, H, W, C)
            "state.<>": np.ndarray, # (T, D)
            "annotation.<>": np.ndarray, # (T, )
        }

        or with batched input:
        e.g. obs = {
            "video.<>": np.ndarray,, # (B, T, H, W, C)
            "state.<>": np.ndarray, # (B, T, D)
            "annotation.<>": np.ndarray, # (B, T, )
        }

        Returns:
            Dict[str, Any]: The predicted action.
        """
        # Create a copy to avoid mutating input
        obs_copy = observations.copy()

        is_batch = self._check_state_is_batched(obs_copy)
        if not is_batch:
            obs_copy = unsqueeze_dict_values(obs_copy)

        # Convert to numpy arrays
        for k, v in obs_copy.items():
            if not isinstance(v, np.ndarray):
                obs_copy[k] = np.array(v)

        normalized_input = self.apply_transforms(obs_copy)
        normalized_action = self._get_action_from_normalized_input(normalized_input)
        if hasattr(self.model, "action_head") and \
            hasattr(self.model.action_head, "use_status_embed") and \
            self.model.action_head.use_status_embed:     
            normalized_action, flag_pred = normalized_action[0], normalized_action[1]

        #unnormalized_action = self._get_unnormalized_action(normalized_action)
        unnormalized_action = self._get_unnormalized_action(normalized_action, normalized_input)
        
        if not is_batch:
            unnormalized_action = squeeze_dict_values(unnormalized_action)
        
        if hasattr(self.model, "action_head") and \
            hasattr(self.model.action_head, "use_status_embed") and \
            self.model.action_head.use_status_embed:  
            unnormalized_action['flag_pred'] = flag_pred  
        if rtc_return:
            return unnormalized_action, normalized_action
        return unnormalized_action

    def _get_action_from_normalized_input(self, normalized_input: Dict[str, Any]) -> torch.Tensor:
        # Set up autocast context if needed
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=COMPUTE_DTYPE):
            model_pred = self.model.get_action(normalized_input)
        normalized_action = model_pred["action_pred"].float()
        if hasattr(self.model, "action_head") and \
            hasattr(self.model.action_head, "use_status_embed") and \
            self.model.action_head.use_status_embed:
                return normalized_action, model_pred['flag_pred']
        return normalized_action

    def get_action_rtc(self, observations: Dict[str, Any],
                       prev_chunk_left_over,
                       rtc_type = 'simplertc',
                       execution_horizon=10,
                       inference_delay=0,
                       prefix_attention_schedule="EXP",
                       max_guidance_weight=10.0,
                       rtc_return=False) -> Dict[str, Any]:
        """
        Make a prediction with the model.
        Args:
            obs (Dict[str, Any]): The observation to make a prediction for.

        e.g. obs = {
            "video.<>": np.ndarray,  # (T, H, W, C)
            "state.<>": np.ndarray, # (T, D)
            "annotation.<>": np.ndarray, # (T, )
        }

        or with batched input:
        e.g. obs = {
            "video.<>": np.ndarray,, # (B, T, H, W, C)
            "state.<>": np.ndarray, # (B, T, D)
            "annotation.<>": np.ndarray, # (B, T, )
        }

        Returns:
            Dict[str, Any]: The predicted action.
        """
        # Create a copy to avoid mutating input
        obs_copy = observations.copy()

        is_batch = self._check_state_is_batched(obs_copy)
        if not is_batch:
            obs_copy = unsqueeze_dict_values(obs_copy)

        # Convert to numpy arrays
        for k, v in obs_copy.items():
            if not isinstance(v, np.ndarray):
                obs_copy[k] = np.array(v)

        normalized_input = self.apply_transforms(obs_copy)
        use_simplertc = True if rtc_type == 'simplertc' else False
        normalized_action = self._get_action_from_normalized_input_rtc(normalized_input,prev_chunk_left_over=prev_chunk_left_over,
                inference_delay=inference_delay,
                execution_horizon=execution_horizon,
                prefix_attention_schedule=prefix_attention_schedule,
                max_guidance_weight=max_guidance_weight,
                use_simplertc = use_simplertc)
        #unnormalized_action = self._get_unnormalized_action(normalized_action)
        unnormalized_action = self._get_unnormalized_action(normalized_action, normalized_input)

        if not is_batch:
            unnormalized_action = squeeze_dict_values(unnormalized_action)
        
        if rtc_return:
            return unnormalized_action,  normalized_action
        return unnormalized_action
    
    def _get_action_from_normalized_input_rtc(self, normalized_input: Dict[str, Any],
                       prev_chunk_left_over,
                       inference_delay=0,
                       execution_horizon=10,
                       prefix_attention_schedule="EXP",
                       max_guidance_weight=10.0,
                       use_simplertc = True) -> torch.Tensor:
        # Set up autocast context if needed
        if use_simplertc: ###HoloBrain-0 SimpleRTC
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=COMPUTE_DTYPE):
                model_pred = self.model.get_action_rtc(normalized_input,prev_chunk_left_over=prev_chunk_left_over,
                inference_delay=inference_delay,
                execution_horizon=execution_horizon,
                prefix_attention_schedule=prefix_attention_schedule,
                max_guidance_weight=max_guidance_weight)
        else:  ###官方rtc,需要求梯度
            with torch.autocast(device_type="cuda", dtype=COMPUTE_DTYPE):  ###要做grad时调整为注释掉上面一句
               model_pred = self.model.get_action_rtc(normalized_input,prev_chunk_left_over=prev_chunk_left_over,
                inference_delay=inference_delay,
                execution_horizon=execution_horizon,
                prefix_attention_schedule=prefix_attention_schedule,
                max_guidance_weight=max_guidance_weight,
                use_simplertc = False
                )
            
           

        normalized_action = model_pred["action_pred"].float()
        return normalized_action
    
    def _get_unnormalized_action(self, normalized_action: torch.Tensor) -> Dict[str, Any]:
        return self.unapply_transforms({"action": normalized_action.cpu()})

    ###为了适应RelativeChunkTransform模型
    def _get_unnormalized_action(self, normalized_action: torch.Tensor, normalized_input: Dict[str, Any] = None) -> Dict[str, Any]:
        unapply_data={}
        if normalized_input is not None:
            for transform in _iter_transforms(self._modality_transform):
                if transform.__class__.__name__ != "RelativeChunkTransform":
                    continue
                for state_key in getattr(transform, "state_keys", []):
                    if state_key in normalized_input:
                        unapply_data[state_key] = normalized_input[state_key]
        unapply_data["action"] = normalized_action.cpu()
        unnormalized_data = self.unapply_transforms(unapply_data)
        return {k: v for k, v in unnormalized_data.items() if "action" in k}
    
    def get_modality_config(self) -> Dict[str, ModalityConfig]:
        """
        Get the modality config for the model, overrides the base class method
        """
        return self._modality_config

    @property
    def modality_config(self) -> Dict[str, ModalityConfig]:
        return self._modality_config

    @property
    def modality_transform(self) -> ComposedModalityTransform:
        return self._modality_transform

    @property
    def video_delta_indices(self) -> np.ndarray:
        """Get the video delta indices."""
        return self._video_delta_indices

    @property
    def state_delta_indices(self) -> np.ndarray | None:
        """Get the state delta indices."""
        return self._state_delta_indices

    @property
    def denoising_steps(self) -> int:
        """Get the number of denoising steps."""
        return self.model.action_head.num_inference_timesteps

    @denoising_steps.setter
    def denoising_steps(self, value: int):
        """Set the number of denoising steps."""
        self.model.action_head.num_inference_timesteps = value

    def _check_state_is_batched(self, obs: Dict[str, Any]) -> bool:
        for k, v in obs.items():
            if "state" in k and len(v.shape) < 3:  # (B, Time, Dim)
                return False
        return True

    def _load_model(self, model_path):
        model = GR00T_N1_5.from_pretrained(
            model_path,
            torch_dtype=COMPUTE_DTYPE,
            max_memory={0: "4GiB", "cpu": "24GiB"},
        )
        model.eval()  # Set model to eval mode

        # Match the evaluation transform's requested dimensions. This is useful
        # for diagnostic evaluation on a smaller embodiment, but cropped weights
        # are only an approximate adaptation of the checkpoint.
        expected_action_horizon = len(self._modality_config["action"].delta_indices)
        gr00t_transform = next(
            transform for transform in _iter_transforms(self._modality_transform)
            if transform.__class__.__name__ == "GR00TTransform"
        )
        valid_index = getattr(gr00t_transform, "valid_index", None)
        expected_state_dim = len(valid_index) if valid_index is not None else gr00t_transform.max_state_dim
        expected_action_dim = len(valid_index) if valid_index is not None else gr00t_transform.max_action_dim
        old_head_config = model.action_head.config

        if (
            expected_action_horizon != old_head_config.action_horizon
            or expected_state_dim != old_head_config.max_state_dim
            or expected_action_dim != old_head_config.action_dim
        ):
            print(
                "Policy: Recreating action head for evaluation dimensions "
                f"state={expected_state_dim}, action={expected_action_dim}, "
                f"horizon={expected_action_horizon} (checkpoint state="
                f"{old_head_config.max_state_dim}, action={old_head_config.action_dim}, "
                f"horizon={old_head_config.action_horizon})"
            )

            from gr00t.model.action_head.flow_matching_action_head import (
                FlowmatchingActionHead,
            )

            new_action_head_config = copy.deepcopy(old_head_config)
            new_action_head_config.action_horizon = expected_action_horizon
            new_action_head_config.action_dim = expected_action_dim
            new_action_head_config.max_action_dim = expected_action_dim
            new_action_head_config.max_state_dim = expected_state_dim
            new_action_head = FlowmatchingActionHead(new_action_head_config)

            # Reuse matching checkpoint weights and leading dimensions where a
            # smaller state/action input or output layer is required.
            source_state = model.action_head.state_dict()
            target_state = new_action_head.state_dict()
            resized_state = {}
            for key, target_tensor in target_state.items():
                source_tensor = source_state.get(key)
                if source_tensor is None:
                    continue
                if source_tensor.shape == target_tensor.shape:
                    resized_state[key] = source_tensor
                elif source_tensor.ndim == target_tensor.ndim and all(
                    target_size <= source_size
                    for target_size, source_size in zip(target_tensor.shape, source_tensor.shape)
                ):
                    slices = tuple(slice(0, size) for size in target_tensor.shape)
                    resized_state[key] = source_tensor[slices]
            new_action_head.load_state_dict(resized_state, strict=False)

            model.action_head = new_action_head
            model.config.action_horizon = expected_action_horizon
            model.config.action_dim = expected_action_dim
            model.action_horizon = expected_action_horizon
            model.action_dim = expected_action_dim
            model.config.action_head_cfg["action_horizon"] = expected_action_horizon
            model.config.action_head_cfg["action_dim"] = expected_action_dim
            model.config.action_head_cfg["max_action_dim"] = expected_action_dim
            model.config.action_head_cfg["max_state_dim"] = expected_state_dim

        # Keep the action expert in host RAM and place Eagle on the GPU. Moving
        # the full model to CUDA exceeds the VRAM available on smaller cards.
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Split Eagle/GPU and action-head/CPU evaluation requires CUDA for Eagle."
            )
        model.to(device="cpu")  # type: ignore
        model.backbone.to(device="cuda")
        model.action_head.to(device="cpu")

        # GR00T_N1_5.prepare_input normally moves both branches to model.device.
        # Override it for split placement, then transfer Eagle's output features
        # back to CPU before running the action expert.
        def prepare_split_input(model_self, inputs):
            model_self.validate_inputs(inputs)
            backbone_inputs = model_self.backbone.prepare_input(inputs)
            action_inputs = model_self.action_head.prepare_input(inputs)
            backbone_dtype = next(model_self.backbone.parameters()).dtype
            action_dtype = next(model_self.action_head.parameters()).dtype
            backbone_inputs = BatchFeature(data=_move_value(
                dict(backbone_inputs.items()), torch.device("cuda"), backbone_dtype
            ))
            action_inputs = BatchFeature(data=_move_value(
                dict(action_inputs.items()), torch.device("cpu"), action_dtype
            ))
            return backbone_inputs, action_inputs

        def get_action_split(model_self, inputs):
            if getattr(model_self, "use_dino_feature", False):
                raise NotImplementedError(
                    "Split Eagle/action-head placement does not yet support DINO features."
                )
            backbone_inputs, action_inputs = model_self.prepare_input(inputs)
            with torch.autocast(device_type="cuda", dtype=COMPUTE_DTYPE):
                backbone_outputs = model_self.backbone(backbone_inputs)
            action_dtype = next(model_self.action_head.parameters()).dtype
            backbone_outputs = _move_batch_feature(
                backbone_outputs, torch.device("cpu"), dtype=action_dtype
            )
            action_outputs = model_self.action_head.get_action(
                backbone_output=backbone_outputs,
                dino_feature=None,
                action_input=action_inputs,
            )
            model_self.validate_data(
                action_outputs, backbone_outputs, dino_feature=None, is_training=False
            )
            return action_outputs

        model.prepare_input = MethodType(prepare_split_input, model)
        model.get_action = MethodType(get_action_split, model)

        self.model = model

    def _load_metadata(self, exp_cfg_dir: Path, metadata_name: str):
        """Load the transforms for the model."""
        # Load metadata for normalization stats
        #metadata_path = exp_cfg_dir / "metadata.json"
        metadata_path = exp_cfg_dir / metadata_name
        with open(metadata_path, "r") as f:
            metadatas = json.load(f)

        # Get metadata for the specific embodiment
        metadata_dict = metadatas.get(self.embodiment_tag.value)
        if metadata_dict is None:
            raise ValueError(
                f"No metadata found for embodiment tag: {self.embodiment_tag.value}",
                f"make sure the metadata.json file is present at {metadata_path}",
            )

        metadata = DatasetMetadata.model_validate(metadata_dict)

        self._modality_transform.set_metadata(metadata)
        self.metadata = metadata
        #import pdb; pdb.set_trace()

    def _load_horizons(self):
        """Load the horizons needed for the model."""
        # Get modality configs
        # Video horizons
        self._video_delta_indices = np.array(self._modality_config["video"].delta_indices)
        self._assert_delta_indices(self._video_delta_indices)
        self._video_horizon = len(self._video_delta_indices)
        # State horizons (if used)
        if "state" in self._modality_config:
            self._state_delta_indices = np.array(self._modality_config["state"].delta_indices)
            self._assert_delta_indices(self._state_delta_indices)
            self._state_horizon = len(self._state_delta_indices)
        else:
            self._state_horizon = None
            self._state_delta_indices = None

    def _assert_delta_indices(self, delta_indices: np.ndarray):
        """Assert that the delta indices are valid."""
        # All delta indices should be non-positive because there's no way to get the future observations
        assert np.all(delta_indices <= 0), f"{delta_indices=}"
        # The last delta index should be 0 because it doesn't make sense to not use the latest observation
        assert delta_indices[-1] == 0, f"{delta_indices=}"
        if len(delta_indices) > 1:
            # The step is consistent
            assert np.all(
                np.diff(delta_indices) == delta_indices[1] - delta_indices[0]
            ), f"{delta_indices=}"
            # And the step is positive
            assert (delta_indices[1] - delta_indices[0]) > 0, f"{delta_indices=}"


#######################################################################################################


# Helper functions
def unsqueeze_dict_values(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Unsqueeze the values of a dictionary.
    This converts the data to be batched of size 1.
    """
    unsqueezed_data = {}
    for k, v in data.items():
        if isinstance(v, np.ndarray):
            unsqueezed_data[k] = np.expand_dims(v, axis=0)
        elif isinstance(v, list):
            unsqueezed_data[k] = np.expand_dims(np.array(v), axis=0)  # Fixed
        elif isinstance(v, torch.Tensor):
            unsqueezed_data[k] = v.unsqueeze(0)
        else:
            unsqueezed_data[k] = v
    return unsqueezed_data


def squeeze_dict_values(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Squeeze the values of a dictionary. This removes the batch dimension.
    """
    squeezed_data = {}
    for k, v in data.items():
        if isinstance(v, np.ndarray):
            squeezed_data[k] = np.squeeze(v, axis=0)  # Fixed: only remove batch dim
        elif isinstance(v, torch.Tensor):
            squeezed_data[k] = v.squeeze(0)  # Fixed: only remove batch dim
        else:
            squeezed_data[k] = v
    return squeezed_data
