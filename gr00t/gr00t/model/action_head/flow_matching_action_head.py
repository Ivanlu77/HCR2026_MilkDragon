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

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Beta
from transformers import PretrainedConfig
from transformers.feature_extraction_utils import BatchFeature

from gr00t.model.action_head.action_encoder import SinusoidalPositionalEncoding, swish

from .cross_attention_dit import DiT, SelfAttentionTransformer


class CategorySpecificLinear(nn.Module):
    def __init__(self, num_categories, input_dim, hidden_dim):
        super().__init__()
        self.num_categories = num_categories
        # For each category, we have separate weights and biases.
        self.W = nn.Parameter(0.02 * torch.randn(num_categories, input_dim, hidden_dim))
        self.b = nn.Parameter(torch.zeros(num_categories, hidden_dim))

    def forward(self, x, cat_ids):
        selected_W = self.W[cat_ids]
        selected_b = self.b[cat_ids]
        return torch.bmm(x, selected_W) + selected_b.unsqueeze(1)


class CategorySpecificMLP(nn.Module):
    def __init__(self, num_categories, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.num_categories = num_categories
        self.layer1 = CategorySpecificLinear(num_categories, input_dim, hidden_dim)
        self.layer2 = CategorySpecificLinear(num_categories, hidden_dim, output_dim)

    def forward(self, x, cat_ids):
        hidden = F.relu(self.layer1(x, cat_ids))
        return self.layer2(hidden, cat_ids)


class MultiEmbodimentActionEncoder(nn.Module):
    def __init__(self, action_dim, hidden_size, num_embodiments):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_embodiments = num_embodiments

        # W1: R^{w x d}, W2: R^{w x 2w}, W3: R^{w x w}
        self.W1 = CategorySpecificLinear(num_embodiments, action_dim, hidden_size)  # (d -> w)
        self.W2 = CategorySpecificLinear(num_embodiments, 2 * hidden_size, hidden_size)  # (2w -> w)
        self.W3 = CategorySpecificLinear(num_embodiments, hidden_size, hidden_size)  # (w -> w)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, actions, timesteps, cat_ids):
        """
        actions:   shape (B, T, action_dim)
        timesteps: shape (B,)  -- a single scalar per batch item
        cat_ids:   shape (B,)
        returns:   shape (B, T, hidden_size)
        """
        B, T, _ = actions.shape

        # 1) Expand each batch's single scalar time 'tau' across all T steps
        #    so that shape => (B, T)
        #    e.g. if timesteps is (B,), replicate across T
        if timesteps.dim() == 1 and timesteps.shape[0] == B:
            # shape (B,) => (B,T)
            timesteps = timesteps.unsqueeze(1).expand(-1, T)
        else:
            raise ValueError(
                "Expected `timesteps` to have shape (B,) so we can replicate across T."
            )

        # 2) Standard action MLP step for shape => (B, T, w)
        a_emb = self.W1(actions, cat_ids)

        # 3) Get the sinusoidal encoding (B, T, w)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)

        # 4) Concat along last dim => (B, T, 2w), then W2 => (B, T, w), swish
        x = torch.cat([a_emb, tau_emb], dim=-1)
        x = swish(self.W2(x, cat_ids))

        # 5) Finally W3 => (B, T, w)
        x = self.W3(x, cat_ids)
        return x


@dataclass
class FlowmatchingActionHeadConfig(PretrainedConfig):
    """NOTE: N1.5 uses XEmbFlowmatchingPolicyHeadConfig as action head"""

    add_pos_embed: bool = field(
        default=True, metadata={"help": "Whether to add positional embedding"}
    )
    model_dtype: str = field(default="float32", metadata={"help": "Model data type."})
    diffusion_model_cfg: dict = field(
        default=None, metadata={"help": "Diffusion model configuration."}
    )
    input_embedding_dim: int = field(
        default=1536, metadata={"help": "Input embedding channel dimension."}
    )
    backbone_embedding_dim: int = field(
        default=1536, metadata={"help": "Backbone embedding channel dimension."}
    )

    hidden_size: int = field(default=1024, metadata={"help": "Input embedding dimension."})
    max_seq_len: int = field(default=1024, metadata={"help": "Maxium Sequence Length"})
    action_dim: int = field(default=None, metadata={"help": "Action dimension."})
    action_horizon: int = field(default=None, metadata={"help": "Action horizon."})
    noise_beta_alpha: float = field(default=1.5, metadata={"help": ""})
    noise_beta_beta: float = field(default=1.0, metadata={"help": ""})
    noise_s: float = field(
        default=0.999, metadata={"help": "Flow matching noise Beta distribution s."}
    )
    num_timestep_buckets: int = field(
        default=1000, metadata={"help": "Number of timestep discretization buckets."}
    )
    num_inference_timesteps: int = field(
        default=None,
        metadata={"help": "Number of inference steps for noise diffusion."},
    )
    max_num_embodiments: int = field(default=32, metadata={"help": "Number of embodiments."})
    tune_projector: bool = field(default=True, metadata={"help": "Whether to tune the projector."})
    tune_diffusion_model: bool = field(
        default=True, metadata={"help": "Whether to tune the diffusion model."}
    )
    load_pretrained_det_decode_layer_path: str = field(
        default=None, metadata={"help": "Path to pretrained detection model."}
    )
    detection_coeff: float = field(default=1.0, metadata={"help": "Detection coefficient."})

    freeze_decode_layer: bool = field(default=False)
    expand_batch: int = field(default=None)
    use_vlln: bool = field(default=True)

    vl_self_attention_cfg: dict = field(default=None)
    num_target_vision_tokens: int = field(
        default=32, metadata={"help": "Number of target vision tokens."}
    )
    use_status_embed: bool = field(default=False, metadata={"help": "Whether to use learnable status_embed for task status prediction."})
    flag_loss_weight: float = field(default=0.1, metadata={"help": "Weight of flag loss in total loss."})
    use_action_smooth: bool = field(default=False, metadata={"help": "Whether to use action smooth."})
    smooth_loss_weight: float = field(default=0.1, metadata={"help": "Weight of action smooth loss."})
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for key, value in kwargs.items():
            setattr(self, key, value)


class FlowmatchingActionHead(nn.Module):
    config_class = FlowmatchingActionHeadConfig
    supports_gradient_checkpointing = True

    def __init__(
        self,
        config: FlowmatchingActionHeadConfig,
    ):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.input_embedding_dim = config.input_embedding_dim

        self.model = DiT(**config.diffusion_model_cfg)
        self.model.compile(dynamic=True, mode="reduce-overhead")
        self.action_dim = config.action_dim
        self.action_horizon = config.action_horizon
        self.num_inference_timesteps = config.num_inference_timesteps
        self.state_encoder = CategorySpecificMLP(
            num_categories=config.max_num_embodiments,
            input_dim=config.max_state_dim,
            hidden_dim=self.hidden_size,
            output_dim=self.input_embedding_dim,
        )
        self.action_encoder = MultiEmbodimentActionEncoder(
            action_dim=config.action_dim,
            hidden_size=self.input_embedding_dim,
            num_embodiments=config.max_num_embodiments,
        )
        self.action_decoder = CategorySpecificMLP(
            num_categories=config.max_num_embodiments,
            input_dim=self.hidden_size,
            hidden_dim=self.hidden_size,
            output_dim=self.action_dim,
        )
        self.future_tokens = nn.Embedding(config.num_target_vision_tokens, self.input_embedding_dim)
        nn.init.normal_(self.future_tokens.weight, mean=0.0, std=0.02)

        self.vlln = (
            nn.LayerNorm(config.backbone_embedding_dim) if config.use_vlln else nn.Identity()
        )
        self.vl_self_attention = (
            SelfAttentionTransformer(**config.vl_self_attention_cfg)
            if config.use_vlln
            else nn.Identity()
        )

        if config.add_pos_embed:
            self.position_embedding = nn.Embedding(config.max_seq_len, self.input_embedding_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

        self.use_status_embed = config.use_status_embed
        if self.use_status_embed:
            self.status_embed = nn.Parameter(torch.randn(1, 1, self.input_embedding_dim) * 0.02)
            self.flag_pred_head = nn.Linear(self.hidden_size, 1)
            print("*"*10, f"use_status_embed=True!, status_embed.shape:{self.status_embed.shape}")
        else:
            self.status_embed = None
            self.flag_pred_head = None

        self.use_action_smooth= config.use_action_smooth
        
        self.beta_dist = Beta(config.noise_beta_alpha, config.noise_beta_beta)
        self.num_timestep_buckets = config.num_timestep_buckets
        self.config = config
        self.set_trainable_parameters(config.tune_projector, config.tune_diffusion_model)

    def set_trainable_parameters(self, tune_projector: bool, tune_diffusion_model: bool):
        self.tune_projector = tune_projector
        self.tune_diffusion_model = tune_diffusion_model
        for p in self.parameters():
            p.requires_grad = True
        if not tune_projector:
            self.state_encoder.requires_grad_(False)
            self.action_encoder.requires_grad_(False)
            self.action_decoder.requires_grad_(False)
            if self.config.add_pos_embed:
                self.position_embedding.requires_grad_(False)
            if self.use_status_embed:
                self.status_embed.requires_grad_(False)
                self.flag_pred_head.requires_grad_(False)
        if not tune_diffusion_model:
            self.model.requires_grad_(False)
        print(f"Tune action head projector: {self.tune_projector}")
        print(f"Tune action head diffusion model: {self.tune_diffusion_model}")
        # Check if any parameters are still trainable. If not, print a warning.
        if not tune_projector and not tune_diffusion_model:
            for name, p in self.named_parameters():
                if p.requires_grad:
                    print(f"Action head trainable parameter: {name}")
        if not any(p.requires_grad for p in self.parameters()):
            print("Warning: No action head trainable parameters found.")

    def set_frozen_modules_to_eval_mode(self):
        """
        Huggingface will call model.train() at each training_step. To ensure
        the expected behaviors for modules like dropout, batchnorm, etc., we
        need to call model.eval() for the frozen modules.
        """
        if self.training:
            if not self.tune_projector:
                self.state_encoder.eval()
                self.action_encoder.eval()
                self.action_decoder.eval()
                if self.config.add_pos_embed:
                    self.position_embedding.eval()
                if self.use_status_embed:
                    self.flag_pred_head.eval()
            if not self.tune_diffusion_model:
                self.model.eval()

    def _get_frame_labels(self, action_input: BatchFeature) -> torch.Tensor:
        """
        Extract pre-computed task status labels from action_input.
        These labels are computed in the dataset during sampling.
        
        Args:
            action_input: BatchFeature containing task_status field from dataset
        
        Returns:
            labels: (B, 1) tensor with task status for each sample
        """
        # Get pre-computed task_status labels from action_input
        # After collation, task_status is a tensor with shape (B, dim=1)
        task_status = getattr(action_input, 'task_status', None)
         
        if task_status is not None:
            label = task_status 
        else:
            label = None 
            raise Exception("No task_status found !")
        
        return label
    
    def sample_time(self, batch_size, device, dtype):
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype)
        return (self.config.noise_s - sample) / self.config.noise_s

    def prepare_input(self, batch: dict) -> BatchFeature:
        return BatchFeature(data=batch)

    def process_backbone_output(self, backbone_output: BatchFeature) -> BatchFeature:
        backbone_features = backbone_output["backbone_features"]
        backbone_features = self.vlln(backbone_features)
        backbone_features = self.vl_self_attention(backbone_features)
        backbone_output["backbone_features"] = backbone_features
        return backbone_output
    
    def _compute_focal_loss(self, logits: torch.Tensor, targets: torch.Tensor, alpha: float = 0.25, gamma: float = 2.0) -> torch.Tensor:
        """
        Compute focal loss for handling class imbalance.
        Focal Loss: FL(p_t) = -α(1 - p_t)^γ * log(p_t)
        
        Args:
            logits: (B,) raw logits from model
            targets: (B,) binary labels (0 or 1)
            alpha: weighting factor for positive class (default 0.25)
            gamma: focusing parameter to down-weight easy examples (default 2.0)
        
        Returns:
            focal_loss: (B,) focal loss per sample
        """
        # Compute BCE loss with logits (safe for autocast)
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        
        # Compute probability of positive class
        p = torch.sigmoid(logits)
        
        # p_t is the probability of the true class
        p_t = torch.where(targets == 1, p, 1 - p)
        
        # Focal weight: (1 - p_t)^gamma down-weights easy examples
        focal_weight = (1 - p_t) ** gamma
        
        # Apply alpha weighting (higher weight for positive class)
        alpha_t = torch.where(targets == 1, alpha, 1 - alpha)
        
        # Compute focal loss
        focal_loss = alpha_t * focal_weight * bce_loss
        
        return focal_loss

    def forward(
        self, 
        backbone_output: BatchFeature, 
        dino_feature: torch.Tensor, 
        action_input: BatchFeature,
        step_weights: torch.Tensor = None  
    ) -> BatchFeature:
        if dino_feature is not None:
            for key in backbone_output.keys():
                assert key in dino_feature, f"key {key} not in dino outputs"
                backbone_output[key] = torch.cat([backbone_output[key], dino_feature[key]], dim=1)

        # Set frozen modules to eval
        self.set_frozen_modules_to_eval_mode()

        backbone_output = self.process_backbone_output(backbone_output)

        if self.config.expand_batch is not None:
            # 如果扩展了 Batch，权重也需要对应复制
            if step_weights is not None:
                step_weights = step_weights.repeat(self.config.expand_batch)

            for k, v in backbone_output.items():
                ndim = len(v.shape)
                factors = [self.config.expand_batch]
                while len(factors) < ndim:
                    factors.append(1)
                factors = tuple(factors)
                expanded = v.repeat(*factors)
                backbone_output[k] = expanded

            for k, v in action_input.items():
                ndim = len(v.shape)
                factors = [self.config.expand_batch]
                while len(factors) < ndim:
                    factors.append(1)
                factors = tuple(factors)
                expanded = v.repeat(*factors)
                action_input[k] = expanded

        # Get vision and language embeddings.
        vl_embs = backbone_output.backbone_features
        device = vl_embs.device

        if step_weights is None:
            step_weights = torch.ones(vl_embs.shape[0], device=device, dtype=vl_embs.dtype)
        else:
            step_weights = step_weights.view(-1) 
            step_weights = step_weights.to(device=device, dtype=vl_embs.dtype)

        # 用于主 Loss 和时序 Loss 广播的权重维度 -> [B, 1, 1]
        weight_b11 = step_weights[:, None, None]

        # Get embodiment ID.
        embodiment_id = action_input.embodiment_id

        # Embed state.
        state_features = self.state_encoder(action_input.state, embodiment_id)

        # Embed noised action trajectory.
        actions = action_input.action
        noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
        t = self.sample_time(actions.shape[0], device=actions.device, dtype=actions.dtype)
        t = t[:, None, None]  # shape (B,1,1) for broadcast

        noisy_trajectory = (1 - t) * noise + t * actions
        velocity = actions - noise

        # Convert (continuous) t -> discrete if needed
        t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()
        action_features = self.action_encoder(noisy_trajectory, t_discretized, embodiment_id)

        # Maybe add position embedding.
        if self.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        # Join vision, language, state and action embedding along sequence dimension.
        future_tokens = self.future_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
        B, T, D = actions.shape
        if self.use_status_embed:
            status_embed_batch = self.status_embed.expand(B, -1, -1)  # (B, 1, 1536)
            sa_embs = torch.cat([state_features, future_tokens, action_features, status_embed_batch], dim=1)
        else:
            sa_embs = torch.cat([state_features, future_tokens, action_features], dim=1)
        
        vl_attn_mask = backbone_output.backbone_attention_mask
        model_output = self.model(
            hidden_states=sa_embs,
            encoder_hidden_states=vl_embs,
            encoder_attention_mask=vl_attn_mask,
            timestep=t_discretized,
            return_all_hidden_states=False,  # NOTE (YL): not using flare now
        )
        if self.use_status_embed:
            model_output_len = sa_embs.shape[-2] - status_embed_batch.shape[-2] 
            model_output, status_features_from_dit = torch.split(model_output, 
                                                                 (model_output_len, status_embed_batch.shape[-2]), dim=1)
        
        pred = self.action_decoder(model_output, embodiment_id)
        pred_actions = pred[:, -actions.shape[1] :]
        if self.use_status_embed:
            flag_logits = self.flag_pred_head(status_features_from_dit)  # (B, 1, 1)
            
            # Extract pre-computed task status labels from action_input
            flag_labels = self._get_frame_labels(action_input)  # (B, 1)
             
            # Compute focal loss for flag prediction (handles class imbalance with sparse positive samples)
            # Squeeze to 1D: (B, 1, 1) -> (B,) and (B, 1) -> (B,)
            focal_loss_vec = self._compute_focal_loss(
                flag_logits.view(-1),  # (B, 1, 1) -> (B,)
                flag_labels.to(device=flag_logits.device).view(-1),  # (B, 1) -> (B,)
                alpha=0.25,
                gamma=2.0
            )
            flag_loss = (focal_loss_vec * step_weights).mean()
            flag_pred = torch.sigmoid(flag_logits)  # (B, 1, 1) for output
        else:
            flag_loss = torch.tensor(0.0, device=device, dtype=actions.dtype)
            flag_pred = None

        # Slice out only the action portion of pred and target.
        action_mask = action_input.action_mask
        raw_mse = F.mse_loss(pred_actions, velocity, reduction="none")
        flow_loss = (raw_mse * weight_b11 * action_mask).sum() / action_mask.sum()
        flag_loss_weight = getattr(self.config, "flag_loss_weight", 0.1) if self.use_status_embed else 0.0
        
        ###smooth_loss
        if self.use_action_smooth:
            pred_delta = pred_actions[:, 1:] - pred_actions[:, :-1]
            target_delta = velocity[:, 1:] - velocity[:, :-1]
            # 只有相邻两个 timestep 都有效，temporal loss 才有效
            temporal_mask = action_mask[:, 1:] * action_mask[:, :-1]
            
            raw_temporal_mse = F.mse_loss(pred_delta, target_delta, reduction="none")
            loss_temporal = (raw_temporal_mse * weight_b11 * temporal_mask).sum() / temporal_mask.sum()
        else:
            loss_temporal = torch.tensor(0.0, device=device, dtype=actions.dtype)
        loss_temporal_w = getattr(self.config, "smooth_loss_weight", 0.1) if self.use_action_smooth else 0.0
        
        #print(f"[Loss日志] 主loss (action loss): {loss.item():.6f} ")
        #print(f"[Loss日志] flag_loss (action loss): {flag_loss.item()*flag_loss_weight:.6f}")
        #print(f"[Loss日志] temperal_loss (action loss): {loss_temporal.item()*loss_temporal_w:.6f}")
        weighted_flag_loss = flag_loss_weight * flag_loss
        weighted_temporal_loss = loss_temporal_w * loss_temporal
        loss = flow_loss + weighted_flag_loss + weighted_temporal_loss
        
        output_dict = {
            "loss": loss,
            # Return detached components so Trainer can log the same weighted terms
            # that make up the optimization objective without retaining the graph.
            "flow_loss": flow_loss.detach(),
            "flag_loss": weighted_flag_loss.detach(),
            "temporal_loss": weighted_temporal_loss.detach(),
        }
        if self.use_status_embed:
            if flag_pred is not None:
                output_dict["flag_pred"] = flag_pred.detach()
        return BatchFeature(data=output_dict)

    @torch.no_grad()
    def get_action(self, backbone_output: BatchFeature, dino_feature: torch.Tensor, action_input: BatchFeature) -> BatchFeature:
        if dino_feature is not None:
            for key in backbone_output.keys():
                assert key in dino_feature, f"key {key} not in dino outputs"
                #import pdb; pdb.set_trace()
                backbone_output[key] = torch.cat([backbone_output[key], dino_feature[key]], dim=1)
                
        backbone_output = self.process_backbone_output(backbone_output)

        # Get vision and language embeddings.
        vl_embs = backbone_output.backbone_features
        embodiment_id = action_input.embodiment_id

        # Embed state.
        state_features = self.state_encoder(action_input.state, embodiment_id)

        # Set initial actions as the sampled noise.
        batch_size = vl_embs.shape[0]
        device = vl_embs.device
        actions = torch.randn(
            size=(batch_size, self.config.action_horizon, self.config.action_dim),
            dtype=vl_embs.dtype,
            device=device,
        )

        num_steps = self.num_inference_timesteps
        dt = 1.0 / num_steps

        flag_pred = None
        # Run denoising steps.
        for t in range(num_steps):
            t_cont = t / float(num_steps)  # e.g. goes 0, 1/N, 2/N, ...
            t_discretized = int(t_cont * self.num_timestep_buckets)

            # Embed noised action trajectory.
            timesteps_tensor = torch.full(
                size=(batch_size,), fill_value=t_discretized, device=device
            )
            
            return_flag = self.use_status_embed & (t == num_steps - 1)
            pred_velocity, flag_pred = self._pred_velocity(
                vl_embs, state_features, actions, timesteps_tensor, embodiment_id, return_flag=return_flag
            )
            # Update actions using euler integration.
            actions = actions + dt * pred_velocity
        out = {"action_pred": actions}

        if self.use_status_embed:
            out["flag_pred"] = flag_pred  # (B,1,1)
        return BatchFeature(data=out)
    
    def _build_rtc_soft_mask(self,
    horizon: int,
    inference_delay: int,
    execution_horizon: int,
    device: torch.device,
    dtype: torch.dtype,
    ) -> torch.Tensor:
        """
        Build RTC soft mask W with shape [1, H, 1].

        Region meaning:
        [0, d)         : fully constrained to previous leftover (weight = 1)
        [d, H - s)     : soft decay from 1 -> 0 over overlapping but updateable region
        [H - s, H)     : non-overlap region, fully free (weight = 0)
        """
        H = horizon
        d = max(0, min(int(inference_delay), H))
        s = max(1, min(int(execution_horizon), H))

        overlap_end = max(0, H - s)   # last overlapping index (exclusive)
        freeze_end = min(d, overlap_end)

        w = torch.zeros(H, device=device, dtype=dtype)

        if freeze_end > 0:
            w[:freeze_end] = 1.0

        # soft region: [freeze_end, overlap_end)
        soft_len = overlap_end - freeze_end
        if soft_len > 0:
            x = torch.linspace(0.0, 1.0, soft_len, device=device, dtype=dtype)
            # Exponential decay, normalized to start at 1 and end at 0
            decay = torch.exp(-4.0 * x)
            decay = (decay - decay[-1]) / (decay[0] - decay[-1] + 1e-8)
            w[freeze_end:overlap_end] = decay

        return w.view(1, H, 1)

    ###Ref yixuan
    @torch.no_grad()
    def get_action_rtc(
        self,
        backbone_output: BatchFeature,
        dino_feature: torch.Tensor,
        action_input: BatchFeature,
        prev_chunk_left_over=None,      # (B, L, A) or None   ###在这的需要去pad
        inference_delay=0,              # 本次推理延迟折算成多少 action steps
        execution_horizon=10,           # RTC blend window
        prefix_attention_schedule="EXP",# "LINEAR" | "EXP" | "ONES" | "ZEROS"
        max_guidance_weight=10.0,       # RTC guidance strength
    ) -> BatchFeature:
        """
        RTC-enabled action generation.

        Semantics:
        - prev_chunk_left_over: 上一个 chunk 尚未执行完的尾部，shape (B, L, A)
        - inference_delay: 本次推理完成前，预计已经被执行掉的 action steps
        - execution_horizon: RTC 约束窗口长度
        - prefix_attention_schedule: 从 hard prefix 到 free rollout 的衰减方式
        - max_guidance_weight: prefix guidance 强度
        """
        if dino_feature is not None:
            for key in backbone_output.keys():
                assert key in dino_feature, f"key {key} not in dino outputs"
                backbone_output[key] = torch.cat([backbone_output[key], dino_feature[key]], dim=1)
            
        backbone_output = self.process_backbone_output(backbone_output)

        # Get vision and language embeddings.
        vl_embs = backbone_output.backbone_features
        embodiment_id = action_input.embodiment_id

        # Embed state.
        state_features = self.state_encoder(action_input.state, embodiment_id)

        # Initial noisy actions.
        batch_size = vl_embs.shape[0]
        device = vl_embs.device
        dtype = vl_embs.dtype
        H = self.config.action_horizon
        A = self.config.action_dim

        actions = torch.randn(
            size=(batch_size, H, A),
            dtype=dtype,
            device=device,
        )
        
        num_steps = self.num_inference_timesteps
        dt = 1.0 / num_steps

        use_rtc = prev_chunk_left_over is not None
        
        if use_rtc:
            # temporal blend weights w in [0, 1], shape (1, H, 1)
            W = self._build_rtc_soft_mask(
            horizon=H,
            inference_delay=inference_delay,
            execution_horizon=execution_horizon,
            device=device,
            dtype=dtype
            )  # (1, H, 1)
            prev_pad = torch.zeros((batch_size, H, A), device=device, dtype=dtype)
            copy_len = min(prev_chunk_left_over.shape[1], H)
            prev_pad[:, :copy_len] = prev_chunk_left_over[:, :copy_len]  ### 后面execution horizon填0
        else:
            W = None
            prev_pad = None
            
        for t in range(num_steps):
            tau = t / float(num_steps)
            t_discretized = int(tau * self.num_timestep_buckets)
            
            with torch.enable_grad():
                # Embed noised action trajectory.
                x = actions.detach().requires_grad_(True)
                timesteps_tensor = torch.full(
                    size=(batch_size,),
                    fill_value=t_discretized,
                    device=device,
                    dtype=torch.long,
                )
                pred_velocity = self._pred_velocity(
                    vl_embs, state_features, actions, timesteps_tensor, embodiment_id
                )
                if use_rtc:
                    # Denoised estimate: Â = A_t + (1 - tau) * v(A_t, o, tau)
                    a_hat = x + (1.0 - tau) * pred_velocity

                    # Weighted error against previous leftover
                    weighted_error = (prev_pad - a_hat) * W

                    # Vector-Jacobian product: g = J^T * weighted_error
                    guidance = torch.autograd.grad(
                        outputs=a_hat,
                        inputs=x,
                        grad_outputs=weighted_error,
                        retain_graph=False,
                        create_graph=False,
                        allow_unused=False,
                    )[0]

                    # Guidance scale from RTC paper, with safe eps
                    tau_eps = max(tau, 1e-3)
                    r2_tau = ((1.0 - tau) ** 2) / (tau**2 + (1.0 - tau) ** 2 + 1e-8)
                    guide_scale = min(
                        max_guidance_weight,
                        (1.0 - tau) / (tau_eps * max(r2_tau, 1e-6)),
                    )

                    # Euler integration with RTC guidance
                    actions = (x + dt * (pred_velocity + guide_scale * guidance)).detach()
                else:
                    actions = actions + dt * pred_velocity
            
        out = {"action_pred": actions}

        if self.use_status_embed:
            t_final_discretized = int((num_steps - 1) / num_steps * self.num_timestep_buckets)
            t_final_batch = torch.full(
                size=(batch_size,), fill_value=t_final_discretized, device=device
            )
            _, flag_pred = self._pred_velocity(
                vl_embs,state_features,actions, t_final_batch, embodiment_id,
                return_flag=True
            )
            out["flag_pred"] = flag_pred  # (B,1,1)
        #import pdb; pdb.set_trace()
        return BatchFeature(data=out)
    
    def _build_simplertc_blend_mask(
    self,
    horizon: int,
    inference_delay: int,
    execution_horizon: int,
    schedule: str,
    device,
    dtype,
    ):
        """
        Build SimpleRTC blend mask W with shape [1, H, 1].

        Region meaning:
        [0, d)         : fully constrained to previous leftover (weight = 1)
        [d, H - s)     : soft decay from 1 -> 0 over overlapping but updateable region
        [H - s, H)     : non-overlap region, fully free (weight = 0)

        Weight semantics:
        a_hat_blend = W * prev_pad + (1 - W) * a_hat
        """

        H = horizon
        d = max(0, min(int(inference_delay), H))
        s = max(1, min(int(execution_horizon), H))

        overlap_end = max(0, H - s)   # last overlapping index (exclusive)
        freeze_end = min(d, overlap_end)

        w = torch.zeros(H, device=device, dtype=dtype)

        if freeze_end > 0:
            w[:freeze_end] = 1.0

        # soft region: [freeze_end, overlap_end)
        soft_len = overlap_end - freeze_end
        if soft_len > 0:
            x = torch.linspace(0.0, 1.0, soft_len, device=device, dtype=dtype)
            schedule = schedule.upper()

            if schedule == "LINEAR":
                decay = 1.0 - x

            elif schedule == "QUADRATIC":
                decay = (1.0 - x) ** 2

            elif schedule == "EXP":
                # Exponential decay, normalized to start at 1 and end at 0
                decay = torch.exp(-4.0 * x)
                decay = (decay - decay[-1]) / (decay[0] - decay[-1] + 1e-8)

            elif schedule == "ONES":
                decay = torch.ones_like(x)

            elif schedule == "ZEROS":
                decay = torch.zeros_like(x)

            else:
                raise ValueError(f"Unknown schedule: {schedule}")

            w[freeze_end:overlap_end] = decay

        return w.view(1, H, 1)

    @torch.no_grad()
    def get_action_simplertc(
        self,
        backbone_output: BatchFeature,
        dino_feature: torch.Tensor,
        action_input: BatchFeature,
        prev_chunk_left_over=None,          # (B, L, A_prev) or None
        inference_delay=0,                  # d
        execution_horizon=10,               # L, fusion window
        prefix_attention_schedule="EXP",    # "LINEAR" | "QUADRATIC" | "EXP" | "ONES" | "ZEROS"
    ) -> BatchFeature:
        """
        HoloBrain-0 style Inference-time SimpleRTC (gradient-free).

        核心逻辑：
        1. 先用模型得到当前 step 的 x-prediction: a_hat
        2. 再把 a_hat 和上一 chunk 未执行尾部 prev_chunk_left_over 做 soft blend
        3. 由于当前实现是 flow-like parameterization，因此把 blend 后的 x-prediction
        重新映射回 velocity，再继续 Euler rollout
        """
        if dino_feature is not None:
            for key in backbone_output.keys():
                assert key in dino_feature, f"key {key} not in dino outputs"
                backbone_output[key] = torch.cat([backbone_output[key], dino_feature[key]], dim=1)
                
        backbone_output = self.process_backbone_output(backbone_output)

        # Get vision and language embeddings.
        vl_embs = backbone_output.backbone_features
        embodiment_id = action_input.embodiment_id

        # Embed state.
        state_features = self.state_encoder(action_input.state, embodiment_id)

        # Initial noisy actions.
        batch_size = vl_embs.shape[0]
        device = vl_embs.device
        dtype = vl_embs.dtype
        H = self.config.action_horizon
        A = self.config.action_dim

        actions = torch.randn(
            size=(batch_size, H, A),
            dtype=dtype,
            device=device,
        )

        num_steps = self.num_inference_timesteps
        dt = 1.0 / num_steps

        # -----------------------------
        # Build previous chunk padding
        # -----------------------------
        use_simplertc = prev_chunk_left_over is not None

        if use_simplertc:
            # temporal blend weights w in [0, 1], shape (1, H, 1)
            W = self._build_simplertc_blend_mask(
                horizon=H,
                inference_delay=inference_delay,
                execution_horizon=execution_horizon,
                schedule=prefix_attention_schedule,
                device=device,
                dtype=dtype,
            )  # (1, H, 1)
            prev_pad = torch.zeros((batch_size, H, A), device=device, dtype=dtype)
            copy_len = min(prev_chunk_left_over.shape[1], H)
            prev_pad[:, :copy_len] = prev_chunk_left_over[:, :copy_len]  ### 后面execution horizon填0
        else:
            W = None
            prev_pad = None

        for t in range(num_steps):
            tau = t / float(num_steps)
            t_discretized = int(tau * self.num_timestep_buckets)

            timesteps_tensor = torch.full(
                size=(batch_size,),
                fill_value=t_discretized,
                device=device,
                dtype=torch.long,
            )

            pred_velocity = self._pred_velocity(
                    vl_embs, state_features, actions, timesteps_tensor, embodiment_id)

            # ---------------------------------------------------------
            # Flow parameterization -> current x-prediction
            #a_hat = x + (1 - tau) * v
            # ---------------------------------------------------------
            a_hat = actions + (1.0 - tau) * pred_velocity

            # ---------------------------------------------------------
            # HoloBrain-0 SimpleRTC:
            # a_hat_blend = w * A_prev + (1 - w) * a_hat
            # Then convert blended x-prediction back to velocity
            # ---------------------------------------------------------
            if use_simplertc: ###simplertc会改变v
                
                a_hat_blend = W * prev_pad + (1.0 - W) * a_hat
                
                # avoid division by zero at the final step
                denom = max(1.0 - tau, 1e-6)
                pred_velocity = (a_hat_blend - actions) / denom

            # Euler integration
            actions = actions + dt * pred_velocity
            
        out = {"action_pred": actions}

        if self.use_status_embed:
            t_final_discretized = int((num_steps - 1) / num_steps * self.num_timestep_buckets)
            t_final_batch = torch.full(
                size=(batch_size,), fill_value=t_final_discretized, device=device
            )
            _, flag_pred = self._pred_velocity(
                vl_embs,state_features,actions, t_final_batch, embodiment_id,
                return_flag=True
            )
            out["flag_pred"] = flag_pred  # (B,1,1)
        
        return BatchFeature(data=out)

    
    
    def _pred_velocity(self, vl_embs, state_features, actions, timesteps_tensor, embodiment_id, return_flag: bool = False):

        # Embed noised action trajectory.
        B, T, _ = actions.shape
        action_features = self.action_encoder(actions, timesteps_tensor, embodiment_id)
        
        # Maybe add position embedding.
        if self.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=vl_embs.device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        # Join vision, language, state and action embedding along sequence dimension.
        future_tokens = self.future_tokens.weight.unsqueeze(0).expand(vl_embs.shape[0], -1, -1)
        if self.use_status_embed:
            status_embed_batch = self.status_embed.expand(B, -1, -1)  # (B, 1, 1536)
            sa_embs = torch.cat([state_features, future_tokens,  action_features, status_embed_batch], dim=1)
            model_output_len = sa_embs.shape[-2] - status_embed_batch.shape[-2] 
        else:
            sa_embs = torch.cat([state_features, future_tokens, action_features], dim=1)
        
        # Run model forward.
        model_output = self.model(
            hidden_states=sa_embs,
            encoder_hidden_states=vl_embs,
            timestep=timesteps_tensor,
        )
        if self.use_status_embed:
            model_output, status_features_from_dit = torch.split(model_output, 
                                                                 (model_output_len, status_embed_batch.shape[-2]), dim=1)
        
        pred = self.action_decoder(model_output, embodiment_id)

        # Extract the velocity for the action sequence
        pred_velocity = pred[:, -self.action_horizon :]
        if return_flag and self.use_status_embed:
            # status_features_from_dit: (B,1,hidden_size)  (假设 DiT 输出 hidden_size)
            flag_pred = self.flag_pred_head(status_features_from_dit).sigmoid()  # (B,1,1)
            return pred_velocity, flag_pred
        else:
            return pred_velocity, None
        

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype
