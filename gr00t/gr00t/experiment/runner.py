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
import os
from copy import deepcopy
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import TrainingArguments, set_seed

from gr00t.data.dataset import LeRobotMixtureDataset, LeRobotSingleDataset
from gr00t.data.schema import DatasetMetadata
from gr00t.data.transform.concat import ConcatTransform
from gr00t.experiment.trainer import DualBrainTrainer
from gr00t.model.gr00t_n1 import GR00T_N1_5
from gr00t.model.transforms import DefaultDataCollator, GR00TTransform
from gr00t.utils.experiment import (
    CheckpointFormatCallback,
    safe_save_model_for_hf_trainer,
)


_STATISTIC_FIELDS = ("max", "min", "mean", "std", "q01", "q99")


def _get_valid_index_export_spec(train_dataset):
    datasets = (
        [train_dataset]
        if isinstance(train_dataset, LeRobotSingleDataset)
        else train_dataset.datasets
    )
    specs = []
    for dataset in datasets:
        concat_transform = next(
            (t for t in dataset.transforms.transforms if isinstance(t, ConcatTransform)),
            None,
        )
        groot_transform = next(
            (t for t in dataset.transforms.transforms if isinstance(t, GR00TTransform)),
            None,
        )
        if concat_transform is None or groot_transform is None:
            raise ValueError(
                "Exporting valid-index metadata requires ConcatTransform and GR00TTransform"
            )
        valid_index = groot_transform.valid_index
        if valid_index is None:
            specs.append(None)
            continue
        specs.append(
            {
                "valid_index": [int(index) for index in valid_index],
                "state_concat_order": list(concat_transform.state_concat_order or []),
                "action_concat_order": list(concat_transform.action_concat_order or []),
            }
        )

    if all(spec is None for spec in specs):
        return None
    if any(spec is None for spec in specs):
        raise ValueError("All datasets in a mixture must use the same valid_index configuration")
    if any(spec != specs[0] for spec in specs[1:]):
        raise ValueError("All datasets in a mixture must use identical valid-index export settings")
    return specs[0]


def _compact_modality_metadata(metadata_dict, modality, concat_order, valid_index):
    modality_metadata = metadata_dict["modalities"][modality]
    modality_statistics = metadata_dict["statistics"][modality]

    key_ranges = []
    offset = 0
    for full_key in concat_order:
        prefix, subkey = full_key.split(".", maxsplit=1)
        if prefix != modality:
            raise ValueError(f"Expected a {modality} key, got {full_key}")
        if subkey not in modality_metadata or subkey not in modality_statistics:
            raise KeyError(f"Missing {full_key} in metadata or statistics")
        shape = modality_metadata[subkey]["shape"]
        if len(shape) != 1:
            raise ValueError(f"Only 1D state/action metadata can be compacted, got {full_key}: {shape}")
        dimension = int(shape[0])
        key_ranges.append((full_key, subkey, offset, offset + dimension))
        offset += dimension

    selected_by_key = {subkey: [] for _, subkey, _, _ in key_ranges}
    index_mapping = []
    for compact_index, global_index in enumerate(valid_index):
        if global_index < 0 or global_index >= offset:
            raise IndexError(
                f"valid_index {global_index} is outside {modality} dimension range [0, {offset})"
            )
        for full_key, subkey, start, end in key_ranges:
            if start <= global_index < end:
                local_index = global_index - start
                selected_by_key[subkey].append(local_index)
                index_mapping.append(
                    {
                        "compact_index": compact_index,
                        "original_index": global_index,
                        "key": full_key,
                        "key_index": local_index,
                    }
                )
                break

    # Per-key DatasetMetadata can only express the same ordering produced by
    # ConcatTransform. Reject unusual interleaved/reversed indices rather than
    # silently exporting statistics in a different order from model inputs.
    representable_mapping = []
    for full_key, subkey, _, _ in key_ranges:
        representable_mapping.extend(
            (full_key, local_index) for local_index in selected_by_key[subkey]
        )
    actual_mapping = [(entry["key"], entry["key_index"]) for entry in index_mapping]
    if representable_mapping != actual_mapping:
        raise ValueError(
            f"{modality} valid_index order cannot be represented by per-key compact metadata"
        )

    compact_modalities = {}
    compact_statistics = {}
    for full_key, subkey, start, end in key_ranges:
        local_indices = selected_by_key[subkey]
        if not local_indices:
            continue
        original_dimension = end - start
        field_metadata = deepcopy(modality_metadata[subkey])
        if field_metadata.get("rotation_type") is not None and len(local_indices) != original_dimension:
            raise ValueError(f"Cannot partially select rotation field {full_key}")
        field_metadata["shape"] = [len(local_indices)]
        compact_modalities[subkey] = field_metadata

        field_statistics = {}
        for statistic_name in _STATISTIC_FIELDS:
            values = modality_statistics[subkey][statistic_name]
            if len(values) != original_dimension:
                raise ValueError(
                    f"{full_key}.{statistic_name} has {len(values)} values, "
                    f"expected {original_dimension}"
                )
            field_statistics[statistic_name] = [values[index] for index in local_indices]
        compact_statistics[subkey] = field_statistics

    return compact_modalities, compact_statistics, index_mapping, offset


def _build_valid_index_metadata(metadata_by_tag, export_spec):
    valid_index = export_spec["valid_index"]
    compact_by_tag = {}

    for tag, metadata_dict in metadata_by_tag.items():
        compact_metadata = deepcopy(metadata_dict)
        state_modalities, state_statistics, _, _ = (
            _compact_modality_metadata(
                metadata_dict,
                "state",
                export_spec["state_concat_order"],
                valid_index,
            )
        )
        action_modalities, action_statistics, _, _ = (
            _compact_modality_metadata(
                metadata_dict,
                "action",
                export_spec["action_concat_order"],
                valid_index,
            )
        )

        # Force observations are auxiliary deployment inputs rather than model
        # valid-index outputs. Keep their full metadata and statistics aligned
        # byte-for-byte in value with metadata.json when valid_index does not
        # explicitly select any force dimension.
        if (
            "force" in metadata_dict["modalities"]["state"]
            and "force" in metadata_dict["statistics"]["state"]
            and "force" not in state_modalities
        ):
            state_modalities["force"] = deepcopy(
                metadata_dict["modalities"]["state"]["force"]
            )
            state_statistics["force"] = deepcopy(
                metadata_dict["statistics"]["state"]["force"]
            )

        compact_metadata["modalities"]["state"] = state_modalities
        compact_metadata["modalities"]["action"] = action_modalities
        compact_metadata["statistics"]["state"] = state_statistics
        compact_metadata["statistics"]["action"] = action_statistics
        compact_by_tag[tag] = DatasetMetadata.model_validate(compact_metadata).model_dump(
            mode="json"
        )
    return compact_by_tag


class TrainRunner:
    def __init__(
        self,
        model: GR00T_N1_5,
        training_args: TrainingArguments,
        train_dataset: LeRobotSingleDataset | LeRobotMixtureDataset,
        eval_dataset: Dataset | None = None,
        resume_from_checkpoint: bool = False,
        use_step_weights: bool = False,
        step_weights_path: str = "",
        eval_seed: int = 42,
    ):
        self.training_args = training_args
        self.output_dir = Path(training_args.output_dir)
        self.exp_cfg_dir = self.output_dir / "experiment_cfg"
        self.exp_cfg_dir.mkdir(parents=True, exist_ok=True)
        self.resume_from_checkpoint = resume_from_checkpoint
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        # Set up training arguments
        training_args.run_name = (
            training_args.output_dir.split("/")[-1]
            if training_args.run_name is None
            else training_args.run_name
        )
        print(f"Run name: {training_args.run_name}")

        data_collator = DefaultDataCollator()

        step_weights_dict = None
        if use_step_weights and step_weights_path:
            if os.path.exists(step_weights_path):
                with open(step_weights_path, "r", encoding="utf-8") as f:
                    try:
                        raw_data = json.load(f) 
                        
                        step_weights_dict = {
                            str(ep_idx): {
                                "weights": [float(w) for w in ep_val.get("weights", [])]
                            }
                            for ep_idx, ep_val in raw_data.items()
                        }
                        print(f"use episode weight = True")
                    except (json.JSONDecodeError, KeyError, TypeError) as e:
                        print(f"Error parsing weight file: {e}")
                        step_weights_dict = None  #
            else:
                print(f"Episode weight file not found at {step_weights_path}")

        # Make sure model_dtype and training_args dtype are compatible
        compute_dtype = torch.bfloat16 if training_args.bf16 else torch.float32
        set_seed(training_args.seed)
        # Create trainer
        trainer = self.create_trainer(
            model=model,
            training_args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            compute_dtype=compute_dtype,
            eval_seed=eval_seed,
        )
        self.trainer = trainer

        # write the metadata to the experiment config dir
        self.rank = int(os.environ.get("RANK", 0))
        if self.rank == 0:
            metadata_json = {}
            if os.path.exists(self.exp_cfg_dir / "metadata.json"):
                with open(self.exp_cfg_dir / "metadata.json", "r") as f:
                    metadata_json = json.load(f)
            if isinstance(train_dataset, LeRobotSingleDataset):
                current_metadata_json = {
                    train_dataset.tag: train_dataset.metadata.model_dump(mode="json")
                }
            elif isinstance(train_dataset, LeRobotMixtureDataset):
                current_metadata_json = {
                    tag: metadata.model_dump(mode="json")
                    for tag, metadata in train_dataset.merged_metadata.items()
                }
            else:
                raise ValueError(f"Invalid dataset type: {type(train_dataset)}")
            metadata_json.update(current_metadata_json)
            with open(self.exp_cfg_dir / "metadata.json", "w") as f:
                json.dump(metadata_json, f, indent=4)

            valid_metadata_path = self.exp_cfg_dir / "metadata_valid-index.json"
            export_spec = _get_valid_index_export_spec(train_dataset)
            if export_spec is None:
                # Avoid accidentally deploying a stale compact metadata file when an
                # existing output directory is reused without valid_index enabled.
                valid_metadata_path.unlink(missing_ok=True)
            else:
                valid_metadata = _build_valid_index_metadata(
                    current_metadata_json,
                    export_spec,
                )
                with open(valid_metadata_path, "w") as f:
                    json.dump(valid_metadata, f, indent=4)
                print(f"Saved valid-index deployment metadata to {valid_metadata_path}")

        # Set up reporting
        report_to = training_args.report_to
        if report_to == "wandb":
            # Set the environment variables for wandb
            if "WANDB_PROJECT" not in os.environ:
                os.environ["WANDB_PROJECT"] = "gr00t-training"
            if "WANDB_RUN_ID" not in os.environ:
                runtime_id = os.environ.get("RUNTIME_ID", None)
                if runtime_id:
                    os.environ["WANDB_RUN_ID"] = runtime_id
            os.environ["WANDB_DIR"] = training_args.output_dir

            wandb_config_file = self.output_dir / "wandb_config.json"
            with open(wandb_config_file, "w") as f:
                json.dump(
                    {
                        "project": os.environ.get("WANDB_PROJECT", ""),
                        "run_id": os.environ.get("WANDB_RUN_ID", ""),
                    },
                    f,
                )
            training_args.report_to = ["wandb"]
        elif report_to == "azure_ml":
            print("azure_ml logging is enabled.")
        else:  # Default to tensorboard
            tensorboard_dir = Path(training_args.output_dir) / "runs"
            tensorboard_dir.mkdir(parents=True, exist_ok=True)
            print(f"TensorBoard logs will be saved to: {tensorboard_dir}")
            training_args.report_to = ["tensorboard"]

    def create_trainer(
        self,
        model,
        training_args,
        train_dataset,
        eval_dataset,
        data_collator,
        compute_dtype,
        eval_seed,
        global_batch_size=None,
    ):
        # Set the gradient accumulation steps if global_batch_size is provided
        if global_batch_size is not None:
            bs = training_args.per_device_train_batch_size
            num_gpus = torch.cuda.device_count()
            grad_acc = max(1, global_batch_size // (bs * num_gpus))
            training_args.gradient_accumulation_steps = grad_acc
            print(
                f"Set global batch size to {global_batch_size}, set gradient accumulation steps to {grad_acc}"
            )

        # Create the trainer
        trainer = DualBrainTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            compute_dtype=compute_dtype,
            eval_seed=eval_seed,
        )

        # Add checkpoint format callback to ensure experiment_cfg is copied to each checkpoint
        run_name = training_args.run_name
        ckpt_format_callback = CheckpointFormatCallback(
            run_name=run_name, exp_cfg_dir=self.exp_cfg_dir
        )
        trainer.add_callback(ckpt_format_callback)

        # Log dataloader information
        train_dl_len = len(trainer.get_train_dataloader())
        eval_dl_len = len(trainer.get_eval_dataloader()) if eval_dataset is not None else None

        dataloader_info = (
            f"train dataloader length: {train_dl_len}\n"
            f"train dataset length: {len(trainer.train_dataset)}\n"
        )
        if eval_dl_len is not None:
            dataloader_info += (
                f"eval dataloader length: {eval_dl_len}\n"
                f"eval dataset length: {len(trainer.eval_dataset)}\n"
            )
        dataloader_info += (
            f"GPU memory before training: "
            f"{torch.cuda.memory_allocated() / 1024 / 1024 / 1024} GB"
        )
        print(dataloader_info, flush=True)
        return trainer

    def train(self):
        # Start training
        self.trainer.train(resume_from_checkpoint=self.resume_from_checkpoint)
        if (
            self.trainer.eval_dataset is not None
            and self.trainer.last_trajectory_eval_step != self.trainer.state.global_step
        ):
            print("Evaluating")
            self.trainer.evaluate()
        self.trainer.save_state()

        safe_save_model_for_hf_trainer(
            trainer=self.trainer,
            output_dir=self.training_args.output_dir,
        )
