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


import os
from collections import defaultdict
from typing import Optional

import numpy as np
import torch
import transformers
from torch.utils.data import ConcatDataset, Dataset, Sampler
from transformers.trainer import (
    ALL_LAYERNORM_LAYERS,
    TRAINER_STATE_NAME,
    TrainerState,
    get_last_checkpoint,
    get_parameter_names,
    is_sagemaker_mp_enabled,
)


class BaseSampler(Sampler):
    """Sampler for dataset, which enables `set_epoch` for Dataset.
    `set_epoch` will be called by huggingface Trainer at the end of each epoch.
    `shuffle` is also supported for training set shuffling
    """

    def __init__(self, data_source: Dataset, shuffle: bool = False, seed: int = 0):
        self.data_source = data_source
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            # must not add rank here, or randomization will be different for each rank
            return iter(torch.randperm(len(self.data_source), generator=g).tolist())
        return iter(range(len(self.data_source)))

    def set_epoch(self, epoch):
        self.epoch = epoch
        if hasattr(self.data_source, "set_epoch"):
            # this is important for dataset
            self.data_source.set_epoch(epoch)

    def __len__(self):
        return len(self.data_source)


class ActionChunkEvalSampler(Sampler):
    """Select non-overlapping action chunks independently within each trajectory."""

    def __init__(self, data_source: Dataset, action_chunk_size: int):
        if action_chunk_size <= 0:
            raise ValueError(f"action_chunk_size must be positive, got {action_chunk_size}")
        self.data_source = data_source
        self.action_chunk_size = action_chunk_size
        self.indices: list[int] = []
        self._collect_indices(data_source, offset=0)

    def _collect_indices(self, dataset: Dataset, offset: int):
        if isinstance(dataset, ConcatDataset):
            child_offset = offset
            for child_dataset in dataset.datasets:
                self._collect_indices(child_dataset, child_offset)
                child_offset += len(child_dataset)
            return

        all_steps = getattr(dataset, "all_steps", None)
        if all_steps is None:
            raise TypeError(
                "ActionChunkEvalSampler requires datasets exposing all_steps; "
                f"got {type(dataset).__name__}"
            )

        next_base_index: dict[int, int] = {}
        for local_index, (trajectory_id, base_index) in enumerate(all_steps):
            trajectory_id = int(trajectory_id)
            base_index = int(base_index)
            next_allowed = next_base_index.get(trajectory_id)
            if next_allowed is None or base_index >= next_allowed:
                self.indices.append(offset + local_index)
                next_base_index[trajectory_id] = base_index + self.action_chunk_size

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


class EvaluateOnSaveCallback(transformers.TrainerCallback):
    """Keep checkpoint-time evaluation when eval_steps is more frequent than save_steps."""

    def on_step_end(self, args, state, control, **kwargs):
        # DefaultFlowCallback runs first and sets should_save for save-strategy steps.
        # Reusing that flag also supports ratio-based save_steps without duplicating
        # Hugging Face's interval calculation.
        if control.should_save:
            control.should_evaluate = True
        return control


class DualBrainTrainer(transformers.Trainer):
    loss_component_keys = ("flow_loss", "flag_loss", "temporal_loss")
    eval_loss_keys = ("loss", "flow_loss", "flag_loss", "temporal_loss")

    def __init__(self, **kwargs):
        self.compute_dtype = kwargs.pop("compute_dtype")
        self.eval_seed = int(kwargs.pop("eval_seed", 42))
        model = kwargs.get("model")
        if model is None or getattr(model, "action_horizon", None) is None:
            raise ValueError("DualBrainTrainer requires a model with a valid action_horizon")
        self.eval_action_chunk_size = int(model.action_horizon)
        self.last_trajectory_eval_step = -1
        self._loss_component_totals: dict[str, torch.Tensor] = {}
        self._loss_component_count = 0
        super().__init__(**kwargs)
        if self.eval_dataset is not None:
            self.add_callback(EvaluateOnSaveCallback())
        # Allowlist numpy globals for safe RNG state unpickling in PyTorch 2.1+
        torch.serialization.add_safe_globals(
            [np.core.multiarray._reconstruct, np.ndarray, np.dtype, np.dtypes.UInt32DType]
        )

    def _get_train_sampler(self):
        return BaseSampler(self.train_dataset, shuffle=True, seed=self.args.seed)

    def _get_eval_sampler(self, eval_dataset):
        return ActionChunkEvalSampler(eval_dataset, self.eval_action_chunk_size)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(inputs)
        loss = outputs["loss"]
        for key in self.loss_component_keys:
            value = outputs.get(key)
            if value is None:
                continue
            value = value.detach().float()
            if key not in self._loss_component_totals:
                self._loss_component_totals[key] = value.clone()
            else:
                self._loss_component_totals[key] += value
        self._loss_component_count += 1
        return (loss, outputs) if return_outputs else loss

    def log(self, logs, *args, **kwargs):
        """Add interval-averaged loss components to Trainer and TensorBoard logs."""
        if "loss" in logs and self._loss_component_count > 0:
            available_keys = [
                key for key in self.loss_component_keys if key in self._loss_component_totals
            ]
            if available_keys:
                device = self._loss_component_totals[available_keys[0]].device
                values_and_count = torch.stack(
                    [self._loss_component_totals[key] for key in available_keys]
                    + [torch.tensor(float(self._loss_component_count), device=device)]
                )
                # Sum both component totals and counts so multi-process logs are
                # averaged over all workers rather than reporting rank-local values.
                values_and_count = self.accelerator.reduce(values_and_count, reduction="sum")
                count = values_and_count[-1].clamp_min(1.0)
                for key, value in zip(available_keys, values_and_count[:-1]):
                    logs[key] = round((value / count).item(), 5)

            self._loss_component_totals.clear()
            self._loss_component_count = 0

        return super().log(logs, *args, **kwargs)

    def evaluate(
        self,
        eval_dataset=None,
        ignore_keys=None,
        metric_key_prefix: str = "eval",
    ):
        """Evaluate training-form losses and non-overlapping action-chunk trajectory MSE."""
        del ignore_keys  # The trajectory evaluator does not use model.forward outputs.
        eval_dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        if eval_dataset is None:
            raise ValueError("evaluate() requires an eval_dataset")

        eval_dataloader = self.get_eval_dataloader(eval_dataset)
        inference_model = self.accelerator.unwrap_model(self.model_wrapped)
        was_training = inference_model.training
        inference_model.eval()

        episode_totals: dict[tuple[int, int], list[float]] = defaultdict(
            lambda: [0.0, 0.0]
        )
        eval_loss_totals = np.zeros(len(self.eval_loss_keys), dtype=np.float64)
        eval_loss_count = 0
        cuda_devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
        process_seed = self.eval_seed + int(self.accelerator.process_index)

        try:
            # Flow matching samples an initial Gaussian action trajectory. Fork the RNG so
            # validation is reproducible without changing the subsequent training RNG stream.
            with torch.random.fork_rng(devices=cuda_devices):
                torch.manual_seed(process_seed)
                with torch.inference_mode():
                    for inputs in eval_dataloader:
                        inputs = self._prepare_inputs(inputs)
                        if "episode_index" not in inputs:
                            raise KeyError("Validation batches must contain episode_index")
                        if "action" not in inputs or "action_mask" not in inputs:
                            raise KeyError("Validation batches must contain action and action_mask")

                        # Accelerate applies CUDA autocast to model.forward only. Evaluation
                        # calls the custom get_action method directly, so it needs an explicit
                        # autocast context to keep backbone features and action-head parameters
                        # dtype-compatible under BF16 training.
                        with self.accelerator.autocast():
                            outputs, loss_outputs = inference_model.get_action_and_loss(inputs)

                        prediction = outputs["action_pred"].float()
                        target = inputs["action"].to(
                            device=prediction.device, dtype=torch.float32
                        )
                        action_mask = inputs["action_mask"].to(
                            device=prediction.device, dtype=torch.float32
                        )
                        action_time_mask = inputs.get("action_time_mask")
                        if action_time_mask is None:
                            raise KeyError("Validation batches must contain action_time_mask")
                        action_time_mask = action_time_mask.to(
                            device=prediction.device, dtype=torch.float32
                        )
                        if action_time_mask.shape != prediction.shape[:2]:
                            raise ValueError(
                                "action_time_mask must match prediction's batch and time dimensions, "
                                f"got {action_time_mask.shape=} and {prediction.shape=}"
                            )
                        action_mask = action_mask * action_time_mask.unsqueeze(-1)

                        squared_error = (prediction - target).square() * action_mask
                        sample_sse = squared_error.flatten(start_dim=1).sum(dim=1)
                        sample_count = action_mask.flatten(start_dim=1).sum(dim=1)
                        episode_indices = inputs["episode_index"].to(
                            device=prediction.device, dtype=torch.long
                        )
                        dataset_indices = inputs.get("dataset_index")
                        if dataset_indices is None:
                            dataset_indices = torch.zeros_like(episode_indices)
                        else:
                            dataset_indices = dataset_indices.to(
                                device=prediction.device, dtype=torch.long
                            )

                        # The action head returns batch-mean losses. Repeat each scalar
                        # across the local batch so gather_for_metrics can remove any
                        # distributed dataloader padding and preserve last-batch weighting.
                        batch_loss_values = torch.stack(
                            [loss_outputs[key].detach().float() for key in self.eval_loss_keys]
                        ).unsqueeze(0).expand(prediction.shape[0], -1)

                        (
                            dataset_indices,
                            episode_indices,
                            sample_sse,
                            sample_count,
                            batch_loss_values,
                        ) = (
                            self.accelerator.gather_for_metrics(
                                (
                                    dataset_indices,
                                    episode_indices,
                                    sample_sse,
                                    sample_count,
                                    batch_loss_values,
                                )
                            )
                        )
                        eval_loss_totals += (
                            batch_loss_values.double().sum(dim=0).cpu().numpy()
                        )
                        eval_loss_count += int(batch_loss_values.shape[0])
                        for dataset_id, episode_id, sse, count in zip(
                            dataset_indices.cpu().tolist(),
                            episode_indices.cpu().tolist(),
                            sample_sse.cpu().tolist(),
                            sample_count.cpu().tolist(),
                        ):
                            if count <= 0:
                                continue
                            trajectory_key = (int(dataset_id), int(episode_id))
                            totals = episode_totals[trajectory_key]
                            totals[0] += float(sse)
                            totals[1] += float(count)
        finally:
            inference_model.train(was_training)

        episode_mse = [
            total_sse / total_count
            for total_sse, total_count in episode_totals.values()
            if total_count > 0
        ]
        if not episode_mse:
            raise ValueError("No valid action values were found during validation")
        if eval_loss_count <= 0:
            raise ValueError("No samples were available for validation loss")

        metrics = {
            **{
                f"{metric_key_prefix}_{key}": round(
                    float(total / eval_loss_count), 5
                )
                for key, total in zip(self.eval_loss_keys, eval_loss_totals)
            },
            f"{metric_key_prefix}_trajectory_mse": float(np.mean(episode_mse)),
        }
        self.last_trajectory_eval_step = int(self.state.global_step)
        self.log(metrics)
        self.control = self.callback_handler.on_evaluate(
            self.args, self.state, self.control, metrics
        )
        return metrics

    def create_optimizer(self):
        """
        Setup the optimizer.

        We provide a reasonable default that works well. If you want to use something else, you can pass a tuple in the
        Trainer's init through `optimizers`, or subclass and override this method in a subclass.
        """
        if is_sagemaker_mp_enabled():
            return super().create_optimizer()

        opt_model = self.model

        if self.optimizer is None:
            decay_parameters = get_parameter_names(opt_model, ALL_LAYERNORM_LAYERS)
            decay_parameters = [name for name in decay_parameters if "bias" not in name]
            optimizer_grouped_parameters = [
                {
                    "params": [
                        p
                        for n, p in opt_model.named_parameters()
                        if (n in decay_parameters and p.requires_grad)
                    ],
                    "weight_decay": self.args.weight_decay,
                },
                {
                    "params": [
                        p
                        for n, p in opt_model.named_parameters()
                        if (n not in decay_parameters and p.requires_grad)
                    ],
                    "weight_decay": 0.0,
                },
            ]

            optimizer_cls, optimizer_kwargs = transformers.Trainer.get_optimizer_cls_and_kwargs(
                self.args
            )
            self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)

        return self.optimizer

    def create_scheduler(self, num_training_steps: int, optimizer: torch.optim.Optimizer = None):
        if not getattr(self.args, "use_warmup_multistep_lr", False):
            return super().create_scheduler(num_training_steps, optimizer)

        if self.lr_scheduler is None:
            optimizer = self.optimizer if optimizer is None else optimizer
            warmup_steps = int(getattr(self.args, "warmup_steps", 0))
            multi_steps = [int(step) for step in getattr(self.args, "multi_steps", [])]
            decays = [float(decay) for decay in getattr(self.args, "decays", [])]

            if len(multi_steps) != len(decays):
                raise ValueError(
                    f"multi_steps and decays must have the same length, got "
                    f"{len(multi_steps)} and {len(decays)}"
                )

            def lr_lambda(current_step: int) -> float:
                if warmup_steps > 0 and current_step < warmup_steps:
                    return float(current_step) / float(warmup_steps)

                lr_scale = 1.0
                for milestone, decay in zip(multi_steps, decays):
                    if current_step >= milestone:
                        lr_scale *= decay
                return lr_scale

            self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        return self.lr_scheduler

    def save_model(self, output_dir: Optional[str], _internal_call: bool):
        ## save tuned model separately
        if self.is_deepspeed_enabled:
            state_dict = self.accelerator.get_state_dict(self.deepspeed)
        else:
            state_dict = self.model.state_dict()

        if self.args.should_save:
            return self.model.save_pretrained(output_dir, state_dict=state_dict)

    def train(
        self,
        resume_from_checkpoint=None,
        trial=None,
        ignore_keys_for_eval=None,
        **kwargs,
    ):
        """Correctly set self.state from checkpoint so get_train_dataloader can read from it."""
        if resume_from_checkpoint is False:
            resume_from_checkpoint = None

        if isinstance(resume_from_checkpoint, bool) and resume_from_checkpoint:
            resume_from_checkpoint = get_last_checkpoint(self.args.output_dir)
            if resume_from_checkpoint is None:
                raise ValueError(
                    f"No valid checkpoint found in output directory ({self.args.output_dir})"
                )

        if resume_from_checkpoint is not None:
            # In case of repeating the find_executable_batch_size, set `self._train_batch_size` properly
            self.state = TrainerState.load_from_json(
                os.path.join(resume_from_checkpoint, TRAINER_STATE_NAME)
            )
        return super().train(resume_from_checkpoint, trial, ignore_keys_for_eval, **kwargs)
