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

from dataclasses import dataclass, field
from typing import Tuple

import numpy as np
import torch
import tree
from huggingface_hub import snapshot_download
from huggingface_hub.errors import HFValidationError, RepositoryNotFoundError
from transformers import AutoConfig, AutoModel, PretrainedConfig, PreTrainedModel, AutoImageProcessor
from transformers.feature_extraction_utils import BatchFeature

from .action_head.flow_matching_action_head import (
    FlowmatchingActionHead,
    FlowmatchingActionHeadConfig,
)
from .backbone import EagleBackbone

BACKBONE_FEATURE_KEY = "backbone_features"
ACTION_KEY = "action_pred"
LOSS_KEY = "loss"
ERROR_MSG = "Error: unexpected input/output"
N_COLOR_CHANNELS = 3


# config
@dataclass
class GR00T_N1_5_Config(PretrainedConfig):
    model_type = "gr00t_n1_5"
    backbone_cfg: dict = field(init=False, metadata={"help": "Backbone configuration."})

    action_head_cfg: dict = field(init=False, metadata={"help": "Action head configuration."})

    action_horizon: int = field(init=False, metadata={"help": "Action horizon."})

    action_dim: int = field(init=False, metadata={"help": "Action dimension."})
    compute_dtype: str = field(default="float32", metadata={"help": "Compute dtype."})
    
    #异步
    async_frames_num: int = field(default=9, metadata={"help": "Number of asynchronous frames."})
    use_dino_feature: bool = field(default=False, metadata={"help": "Whether to use DINO features."})
    dino_model_path: str = field(default="PATH_TO_dinov2-small", metadata={"help": "Path to the DINO model."})

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for key, value in kwargs.items():
            setattr(self, key, value)


# real model
class GR00T_N1_5(PreTrainedModel):
    supports_gradient_checkpointing = True
    config_class = GR00T_N1_5_Config
    """
    we expect the backbone output to have a key 'backbone_features' with shape (batch_size, n, hidden_size)
    here n is variable and can be e.g. time, 1 or user specified
    we expect the action head output to have a key 'action_pred' with shape (batch_size, time, action_dim) during inference time
    we expect these to have type BatchFeature, and they can of course have many other user specified keys too
    """

    def __init__(
        self,
        config: GR00T_N1_5_Config,
        local_model_path: str,
        **kwargs,
    ):
        assert isinstance(config.backbone_cfg, dict)
        assert isinstance(config.action_head_cfg, dict)

        super().__init__(config)
        self.local_model_path = local_model_path
        self.backbone = EagleBackbone(**config.backbone_cfg)
        use_status_embed = kwargs.pop("use_status_embed", None)
        if use_status_embed is not None:
            config.action_head_cfg['use_status_embed'] = use_status_embed
            config.action_head_cfg['flag_loss_weight'] = kwargs.pop("flag_loss_weight", 0.1)
        
        use_action_smooth = kwargs.pop("use_action_smooth", None)
        if use_action_smooth is not None and use_action_smooth:
            print('use_action_smooth! ')
            config.action_head_cfg['use_action_smooth'] = use_action_smooth
            config.action_head_cfg['smooth_loss_weight'] = kwargs.pop("smooth_loss_weight", 0.1)
            
        action_head_cfg = FlowmatchingActionHeadConfig(**config.action_head_cfg)
        self.action_head = FlowmatchingActionHead(action_head_cfg)

        self.action_horizon = config.action_horizon
        self.action_dim = config.action_dim
        self.compute_dtype = config.compute_dtype

        ##################################################################################################
        # # add dinov2-small feature
        if config.use_dino_feature:
            self.use_dino_feature = config.use_dino_feature
            self.dino_processor = AutoImageProcessor.from_pretrained(config.dino_model_path)
            self.dino_model = AutoModel.from_pretrained(config.dino_model_path)
            self.dino_model.requires_grad_(False)
            self.dino_proj = torch.nn.Linear(384, 2048)
            self.dino_fuse_mode = "concat" # "concat" or "replace"
            assert self.dino_fuse_mode in ["concat","replace"], f"dino mode {self.dino_fuse_mode} not supported"
        else:
            self.use_dino_feature = False
        ##################################################################################################

    def validate_inputs(self, inputs):
        # NOTE -- this should be handled internally by the model
        # however, doing that will likely be breaking changes -- so we'll need to do it after the deadline

        detected_error = False
        error_msg = ERROR_MSG
        if "action" in inputs:
            action = inputs["action"]
            type_ok = isinstance(action, torch.Tensor)
            shape_ok = (
                len(action.shape) == 3
                and action.shape[1] == self.action_horizon
                and action.shape[2] == self.action_dim
            )
            if not type_ok:
                error_msg += f"\n{action.dtype=}"
                detected_error = True
            if not shape_ok:
                error_msg += f"\n{action.shape=}"
                detected_error = True

        if "video" in inputs:
            video = inputs["video"]
            type_ok = isinstance(video, np.ndarray)
            dtype_ok = video.dtype == np.uint8
            shape_ok = len(video.shape) == 6 and video.shape[3] == N_COLOR_CHANNELS
            if not type_ok:
                error_msg += f"\n{type(video)=}"
                detected_error = True
            if not dtype_ok:
                error_msg += f"\n{video.dtype=}"
                detected_error = True
            if not shape_ok:
                error_msg += f"\n{video.shape=}"
                detected_error = True

        if detected_error:
            raise ValueError(error_msg)
        
    def set_frozen_modules_to_eval_mode(self):
        if self.training:
            self.dino_model.eval()
        
    def get_dino_feature(self,image):
        self.set_frozen_modules_to_eval_mode()
        b, v, t, c, h, w = image.size() 
        # import ipdb; ipdb.set_trace()
        image = image.view(b*v*t,h,w,c)
        dino_inputs = self.dino_processor(images=image, return_tensors="pt")

        dino_inputs = {
            key: value.to(self.device) if isinstance(value, torch.Tensor) else value
            for key, value in dino_inputs.items()
        }
        dino_features = self.dino_model(**dino_inputs).last_hidden_state # [b*v*t,cls+fea,384]
        dino_features = dino_features.view(b,dino_features.shape[1]*v*t,dino_features.shape[2])
        dino_features = self.dino_proj(dino_features)
            
        dino_mask = torch.ones((dino_features.shape[0],dino_features.shape[1]),dtype=torch.int64,device=self.device)
        #import pdb; pdb.set_trace()
        return BatchFeature(data={"backbone_features": dino_features, "backbone_attention_mask": dino_mask})

    def validate_data(self, action_head_outputs, backbone_outputs, dino_feature, is_training):
        if dino_feature is not None:
            for key in backbone_outputs.keys():
                assert key in dino_feature, f"key {key} not in dino outputs"
                backbone_outputs[key] = torch.cat([backbone_outputs[key], dino_feature[key]], dim=1)

        fail_backbone = (
            not isinstance(backbone_outputs, BatchFeature)
            or BACKBONE_FEATURE_KEY not in backbone_outputs
        )

        if fail_backbone:
            error_msg = ERROR_MSG
            error_msg += f"\n{isinstance(backbone_outputs, BatchFeature)=}"
            error_msg += f"\n{BACKBONE_FEATURE_KEY in backbone_outputs=}"
            error_msg += f"\n{backbone_outputs[BACKBONE_FEATURE_KEY].shape=}"
            raise ValueError(error_msg)

        fail_action_head = (not isinstance(action_head_outputs, BatchFeature)) or not (
            (
                LOSS_KEY in action_head_outputs and is_training
            )  # there might not be an action prediction during training
            or (
                ACTION_KEY in action_head_outputs
                and action_head_outputs[ACTION_KEY].shape[1] == self.action_horizon
                and action_head_outputs[ACTION_KEY].shape[2] == self.action_dim
            )
        )

        if fail_action_head:
            error_msg = ERROR_MSG
            error_msg += f"\n{isinstance(action_head_outputs, BatchFeature)=}"
            error_msg += f"\n{LOSS_KEY in action_head_outputs=}"
            error_msg += f"\n{action_head_outputs[ACTION_KEY].shape=}"
            error_msg += f"\n{self.action_horizon=}"
            error_msg += f"\n{self.action_dim=}"
            raise ValueError(error_msg)

    def forward(
        self,
        inputs: dict,
    ) -> BatchFeature:
        backbone_inputs, action_inputs = self.prepare_input(inputs)
        backbone_outputs = self.backbone(backbone_inputs)

        dino_feature = None
        if getattr(self, "use_dino_feature", False):
            dino_feature = self.get_dino_feature(inputs['fast_images'])
            if self.dino_fuse_mode == "replace":
                backbone_outputs = dino_feature
                dino_feature = None 
        action_head_outputs = self.action_head(
            backbone_output=backbone_outputs,
            dino_feature=dino_feature,
            action_input=action_inputs,
            step_weights = inputs.get("weight", None)
        )
        self.validate_data(action_head_outputs, backbone_outputs, dino_feature, is_training=True)

        return action_head_outputs

    def get_action(
        self,
        inputs: dict,
    ) -> BatchFeature:
        backbone_inputs, action_inputs = self.prepare_input(inputs)
        # Because the behavior of backbones remains the same for training and inference, we can use `forward` for backbones.
        backbone_outputs = self.backbone(backbone_inputs)

        dino_feature=None
        if getattr(self, "use_dino_feature", False):
            dino_feature = self.get_dino_feature(inputs['fast_images'])
            if self.dino_fuse_mode == "replace":
                backbone_outputs = dino_feature
                dino_feature = None 
        action_head_outputs = self.action_head.get_action(
            backbone_output=backbone_outputs,
            dino_feature=dino_feature,
            action_input=action_inputs
        )
        #import pdb; pdb.set_trace()
        self.validate_data(action_head_outputs, backbone_outputs, dino_feature, is_training=False)
        return action_head_outputs

    @torch.no_grad()
    def get_action_and_loss(self, inputs: dict) -> tuple[BatchFeature, BatchFeature]:
        """Generate actions and compute the training-form loss with one backbone pass."""
        backbone_inputs, action_inputs = self.prepare_input(inputs)
        backbone_outputs = self.backbone(backbone_inputs)

        dino_feature = None
        if getattr(self, "use_dino_feature", False):
            dino_feature = self.get_dino_feature(inputs["fast_images"])
            if self.dino_fuse_mode == "replace":
                backbone_outputs = dino_feature
                dino_feature = None

        def copy_batch_feature(feature: BatchFeature | None) -> BatchFeature | None:
            if feature is None:
                return None
            # Action-head preprocessing replaces values in the BatchFeature mapping.
            # A shallow mapping copy is sufficient because tensors are not modified in-place.
            return BatchFeature(data=dict(feature.items()))

        # Keep action generation first so adding eval loss does not change the random
        # initial trajectory previously used by trajectory-MSE evaluation.
        action_head_outputs = self.action_head.get_action(
            backbone_output=copy_batch_feature(backbone_outputs),
            dino_feature=copy_batch_feature(dino_feature),
            action_input=copy_batch_feature(action_inputs),
        )
        loss_head_outputs = self.action_head(
            backbone_output=copy_batch_feature(backbone_outputs),
            dino_feature=copy_batch_feature(dino_feature),
            action_input=copy_batch_feature(action_inputs),
        )

        self.validate_data(
            action_head_outputs,
            copy_batch_feature(backbone_outputs),
            copy_batch_feature(dino_feature),
            is_training=False,
        )
        self.validate_data(
            loss_head_outputs,
            copy_batch_feature(backbone_outputs),
            copy_batch_feature(dino_feature),
            is_training=True,
        )
        return action_head_outputs, loss_head_outputs

    def get_action_rtc(
        self,
        inputs: dict,
        prev_chunk_left_over,
        inference_delay=0,
        execution_horizon=10,
        prefix_attention_schedule="EXP",
        max_guidance_weight=10.0,
        use_simplertc = True
    ) -> BatchFeature:
        backbone_inputs, action_inputs = self.prepare_input(inputs)
        # Because the behavior of backbones remains the same for training and inference, we can use `forward` for backbones.
        backbone_outputs = self.backbone(backbone_inputs)
        
        dino_feature=None
        if getattr(self, "use_dino_feature", False):
            dino_feature = self.get_dino_feature(inputs['fast_images'])
            if self.dino_fuse_mode == "replace":
                backbone_outputs = dino_feature
                dino_feature = None 
                
        if use_simplertc:
            #print('using simplertc')
            action_head_outputs = self.action_head.get_action_simplertc(backbone_outputs, dino_feature, action_inputs,prev_chunk_left_over=prev_chunk_left_over,
                    inference_delay=inference_delay,
                    execution_horizon=execution_horizon,
                    prefix_attention_schedule=prefix_attention_schedule)  #prefix_attention_schedule=prefix_attention_schedule
        else:
            #print('using rtc')
            action_head_outputs = self.action_head.get_action_rtc(backbone_outputs, dino_feature, action_inputs,prev_chunk_left_over=prev_chunk_left_over,
                inference_delay=inference_delay,
                execution_horizon=execution_horizon,
                prefix_attention_schedule=prefix_attention_schedule,
                max_guidance_weight=max_guidance_weight)
        self.validate_data(action_head_outputs, backbone_outputs, dino_feature, is_training=False)
        return action_head_outputs
    
    def prepare_input(self, inputs) -> Tuple[BatchFeature, BatchFeature]:
        self.validate_inputs(inputs)
        backbone_inputs = self.backbone.prepare_input(inputs)
        action_inputs = self.action_head.prepare_input(inputs)

        def to_device_with_maybe_dtype(x):
            # Only cast to self.compute_dtype if the tensor is floating
            if torch.is_floating_point(x):
                return x.to(self.device, dtype=self.action_head.dtype)
            else:
                # Keep original dtype
                return x.to(self.device)

        backbone_inputs = tree.map_structure(to_device_with_maybe_dtype, backbone_inputs)
        action_inputs = tree.map_structure(to_device_with_maybe_dtype, action_inputs)
        return backbone_inputs, action_inputs
    
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs):
        tune_visual = kwargs.pop("tune_visual", True)
        tune_llm = kwargs.pop("tune_llm", False)
        tune_projector = kwargs.pop("tune_projector", True)
        tune_diffusion_model = kwargs.pop("tune_diffusion_model", True)

        print(f"Loading pretrained dual brain from {pretrained_model_name_or_path}")
        print(f"Tune backbone vision tower: {tune_visual}")
        print(f"Tune backbone LLM: {tune_llm}")
        print(f"Tune action head projector: {tune_projector}")
        print(f"Tune action head DiT: {tune_diffusion_model}")

        # get the current model path being downloaded
        try:
            # NOTE(YL) This downloads the model to the local cache and returns the local path to the model
            # saved in ~/.cache/huggingface/hub/
            local_model_path = snapshot_download(pretrained_model_name_or_path, repo_type="model")
            # HFValidationError, RepositoryNotFoundError
        except (HFValidationError, RepositoryNotFoundError):
            print(
                f"Model not found or avail in the huggingface hub. Loading from local path: {pretrained_model_name_or_path}"
            )
            local_model_path = pretrained_model_name_or_path
        pretrained_model, load_info = super().from_pretrained(
            local_model_path, local_model_path=local_model_path, output_loading_info=True, **kwargs
        )

        pretrained_model.backbone.set_trainable_parameters(
            tune_visual=tune_visual, tune_llm=tune_llm
        )
        pretrained_model.action_head.set_trainable_parameters(
            tune_projector=tune_projector, tune_diffusion_model=tune_diffusion_model
        )
        @torch.no_grad()
        def initialize_weights(module):
            if isinstance(module, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)

        missing_keys = load_info["missing_keys"]
        if getattr(pretrained_model, "use_dino_feature", False):
            print("Force reloading DINO weights to avoid meta-device/NaN issues...")
            dino_model = AutoModel.from_pretrained(pretrained_model.config.dino_model_path)
            pretrained_model.dino_model.load_state_dict(dino_model.state_dict())
            pretrained_model.dino_model.to(pretrained_model.device).eval()
            pretrained_model.dino_model.requires_grad_(False)
            # torch.nn.init.xavier_uniform_(pretrained_model.dino_proj.weight.data)
            # if pretrained_model.dino_proj.bias is not None:
            #     torch.nn.init.constant_(pretrained_model.dino_proj.bias.data, 0.0)
            if any("dino_proj" in k for k in missing_keys):
                print("Initializing dino_proj (missing in checkpoint)")
                pretrained_model.dino_proj.apply(initialize_weights)
                
        if getattr(pretrained_model.action_head, "use_status_embed", False):
            if any("status_embed" in k for k in missing_keys):
                print("Initializing status_embed")
                pretrained_model.action_head.status_embed.data.normal_(0.0, 0.02)

            if any("flag_pred_head" in k for k in missing_keys):
                print("Initializing flag_pred_head")
                pretrained_model.action_head.flag_pred_head.apply(initialize_weights)
        return pretrained_model
    
# register
AutoConfig.register("gr00t_n1_5", GR00T_N1_5_Config)
AutoModel.register(GR00T_N1_5_Config, GR00T_N1_5)
