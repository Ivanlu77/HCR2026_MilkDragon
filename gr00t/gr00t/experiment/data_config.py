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

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

from gr00t.data.dataset import ModalityConfig
from gr00t.data.transform.base import ComposedModalityTransform, ModalityTransform
from gr00t.data.transform.concat import ConcatTransform
from gr00t.data.transform.state_action import (
    StateActionSinCosTransform,
    StateActionToTensor,
    StateActionTransform,
)
from gr00t.data.transform.video import (
    VideoColorJitter,
    VideoCrop,
    VideoResize,
    VideoToNumpy,
    VideoToTensor,
    VideoSideNoise
)
from gr00t.model.transforms import GR00TTransform


from gr00t.data.schema import DatasetStatisticalValues, StateActionMetadata
from pydantic import PrivateAttr
import numpy as np
import json
from pathlib import Path
import multiprocessing as mp
import os
import yaml
def _relative_rot6d_to_matrix(rot_6d):
    raw = np.asarray(rot_6d, dtype=np.float64).reshape(2, 3)
    first = raw[0]
    second = raw[1]
    first = first / max(np.linalg.norm(first), 1e-8)
    second = second - np.dot(first, second) * first
    second = second / max(np.linalg.norm(second), 1e-8)
    third = np.cross(first, second)
    third = third / max(np.linalg.norm(third), 1e-8)
    second = np.cross(third, first)
    return np.stack([first, second, third], axis=1)


def _relative_matrix_to_rot6d(rotation):
    rotation = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    return np.concatenate([rotation[:, 0], rotation[:, 1]], axis=0).astype(np.float32)

def _compute_relative_stats_for_trajectory(worker_args):
    import pandas as pd

    parquet_path = (
        Path(worker_args["dataset_path"])
        / worker_args["data_path_pattern"].format(
            episode_chunk=worker_args["trajectory_id"] // worker_args["chunk_size"],
            episode_index=worker_args["trajectory_id"],
        )
    )
    traj_df = pd.read_parquet(parquet_path)

    sampled = np.asarray(worker_args["sampled_indices"], dtype=np.int64)
    action_delta_indices = np.asarray(worker_args["action_delta_indices"], dtype=np.int64)
    state_delta_indices = np.asarray(worker_args["state_delta_indices"], dtype=np.int64)

    sample_positions = np.arange(len(sampled), dtype=np.int64)[:, None]
    action_positions = np.clip(sample_positions + action_delta_indices[None, :], 0, len(sampled) - 1)
    state_positions = np.clip(sample_positions + state_delta_indices[None, :], 0, len(sampled) - 1)

    action_step_indices = sampled[action_positions]
    state_step_indices = sampled[state_positions]

    def _slice_column(column_name, start, end):
        values = np.stack(traj_df[column_name].to_numpy())
        return values[:, start:end]

    state_xyz = _slice_column(
        worker_args["state_xyz_column"],
        worker_args["state_xyz_start"],
        worker_args["state_xyz_end"],
    )
    state_rot = _slice_column(
        worker_args["state_rot_column"],
        worker_args["state_rot_start"],
        worker_args["state_rot_end"],
    )
    action_xyz = _slice_column(
        worker_args["action_xyz_column"],
        worker_args["action_xyz_start"],
        worker_args["action_xyz_end"],
    )
    action_rot = _slice_column(
        worker_args["action_rot_column"],
        worker_args["action_rot_start"],
        worker_args["action_rot_end"],
    )

    anchor_xyz = state_xyz[state_step_indices[:, 0]]
    anchor_rot6d = state_rot[state_step_indices[:, 0]]
    action_xyz_windows = action_xyz[action_step_indices]
    action_rot_windows = action_rot[action_step_indices]

    anchor_rot = np.stack([_relative_rot6d_to_matrix(rot6d) for rot6d in anchor_rot6d], axis=0)
    rel_xyz = np.matmul(
        np.transpose(anchor_rot, (0, 2, 1))[:, None, :, :],
        (action_xyz_windows - anchor_xyz[:, None, :])[..., None],
    ).squeeze(-1).astype(np.float32)

    flat_target_rot = action_rot_windows.reshape(-1, action_rot_windows.shape[-1])
    target_rot = np.stack([_relative_rot6d_to_matrix(rot6d) for rot6d in flat_target_rot], axis=0)
    target_rot = target_rot.reshape(action_rot_windows.shape[0], action_rot_windows.shape[1], 3, 3)
    rel_rot = np.matmul(np.transpose(anchor_rot, (0, 2, 1))[:, None, :, :], target_rot)
    rel_rot6d = np.stack(
        [_relative_matrix_to_rot6d(rotation) for rotation in rel_rot.reshape(-1, 3, 3)],
        axis=0,
    ).reshape(action_rot_windows.shape[0], action_rot_windows.shape[1], -1)

    return {
        "trajectory_id": worker_args["trajectory_id"],
        "rel_xyz": rel_xyz.reshape(-1, rel_xyz.shape[-1]),
        "rel_rot6d": rel_rot6d.reshape(-1, rel_rot6d.shape[-1]).astype(np.float32),
    }
    
class RelativeEEActionTransform(ModalityTransform):
    """Convert absolute EE action chunks to observation-anchor-relative EE chunks.

    The dataset stores absolute action.arm_ee_xyz/action.arm_ee_rot_6d. After the
    dataset applies action_indices, this transform rewrites each future action row
    into a local delta from the current observation EE pose. The transformed
    values are written to delta-action keys so downstream normalization uses the
    relative-action statistics rather than the absolute-EE statistics.
    """

    state_xyz_key: str = "state.arm_ee_xyz"
    state_rot_key: str = "state.arm_ee_rot_6d"
    source_action_xyz_key: str = "action.arm_ee_xyz"
    source_action_rot_key: str = "action.arm_ee_rot_6d"
    target_action_xyz_key: str = "action.arm_delta_xyz_local"
    target_action_rot_key: str = "action.arm_delta_rot_6d_local"
    stats_cache_name: str = "walker_s2_1rgb_v3hand_relative_ee"
    stats_cache_version: str = "v2_mp_exact"
    _prepared_relative_stats: dict[str, DatasetStatisticalValues] | None = PrivateAttr(default=None)

    @staticmethod
    def _subkey(modality_key: str) -> str:
        return modality_key.split(".", 1)[1]

    @staticmethod
    def _compute_statistics(values: np.ndarray) -> DatasetStatisticalValues:
        values = np.asarray(values, dtype=np.float32)
        return DatasetStatisticalValues(
            min=np.min(values, axis=0),
            max=np.max(values, axis=0),
            mean=np.mean(values, axis=0),
            std=np.std(values, axis=0),
            q01=np.quantile(values, 0.01, axis=0),
            q99=np.quantile(values, 0.99, axis=0),
        )

    def _cache_path(self, dataset) -> Path:
        obs_idx = "_".join(str(x) for x in dataset.delta_indices[self.state_xyz_key].tolist())
        act_idx = "_".join(str(x) for x in dataset.delta_indices[self.source_action_xyz_key].tolist())
        speedup = str(dataset.speedup).replace(".", "p")
        return (
            dataset.dataset_path
            / "meta"
            / (
                f"relative_stats.{self.stats_cache_name}.{self.stats_cache_version}"
                f".obs_{obs_idx}.act_{act_idx}.speedup_{speedup}"
                f".strategy_{dataset.speedup_strategy}.seed_{dataset.seed}.json"
            )
        )

    def _load_cached_relative_stats(self, cache_path: Path) -> dict[str, DatasetStatisticalValues] | None:
        if not cache_path.exists():
            return None
        payload = json.loads(cache_path.read_text())
        return {
            self._subkey(self.target_action_xyz_key): DatasetStatisticalValues.model_validate(payload["action"][self._subkey(self.target_action_xyz_key)]),
            self._subkey(self.target_action_rot_key): DatasetStatisticalValues.model_validate(payload["action"][self._subkey(self.target_action_rot_key)]),
        }

    def _compute_relative_stats(self, dataset) -> dict[str, DatasetStatisticalValues]:
        rel_xyz_rows = []
        rel_rot_rows = []
        total_steps = len(dataset.all_steps)
        trajectory_ids = [int(trajectory_id) for trajectory_id in dataset.trajectory_ids]
        print(
            f"[RelativeEEActionTransform] Computing exact relative-action stats over "
            f"{total_steps} training windows from {len(trajectory_ids)} trajectories..."
        )

        state_xyz_meta = dataset.lerobot_modality_meta.get_key_meta(self.state_xyz_key)
        state_rot_meta = dataset.lerobot_modality_meta.get_key_meta(self.state_rot_key)
        action_xyz_meta = dataset.lerobot_modality_meta.get_key_meta(self.source_action_xyz_key)
        action_rot_meta = dataset.lerobot_modality_meta.get_key_meta(self.source_action_rot_key)

        worker_args = []
        for trajectory_id in trajectory_ids:
            sampled = dataset._sampled_indices_by_traj[trajectory_id]
            if len(sampled) == 0:
                continue
            worker_args.append(
                {
                    "dataset_path": str(dataset.dataset_path),
                    "data_path_pattern": dataset.data_path_pattern,
                    "chunk_size": dataset.chunk_size,
                    "trajectory_id": trajectory_id,
                    "sampled_indices": sampled.tolist(),
                    "state_delta_indices": dataset.delta_indices[self.state_xyz_key].tolist(),
                    "action_delta_indices": dataset.delta_indices[self.source_action_xyz_key].tolist(),
                    "state_xyz_column": state_xyz_meta.original_key or "observation.state",
                    "state_xyz_start": state_xyz_meta.start,
                    "state_xyz_end": state_xyz_meta.end,
                    "state_rot_column": state_rot_meta.original_key or "observation.state",
                    "state_rot_start": state_rot_meta.start,
                    "state_rot_end": state_rot_meta.end,
                    "action_xyz_column": action_xyz_meta.original_key or "action",
                    "action_xyz_start": action_xyz_meta.start,
                    "action_xyz_end": action_xyz_meta.end,
                    "action_rot_column": action_rot_meta.original_key or "action",
                    "action_rot_start": action_rot_meta.start,
                    "action_rot_end": action_rot_meta.end,
                }
            )

        worker_count = min(len(worker_args), max(1, min((os.cpu_count() or 1) - 1, 16)))
        print(f"[RelativeEEActionTransform] Using {worker_count} worker processes for relative-action stats.")
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=worker_count) as pool:
            for worker_idx, result in enumerate(
                pool.imap_unordered(_compute_relative_stats_for_trajectory, worker_args),
                start=1,
            ):
                rel_xyz_rows.append(result["rel_xyz"])
                rel_rot_rows.append(result["rel_rot6d"])
                if worker_idx % 50 == 0 or worker_idx == len(worker_args):
                    print(
                        f"[RelativeEEActionTransform] Processed {worker_idx}/{len(worker_args)} trajectories "
                        f"for relative-action stats."
                    )

        rel_xyz_values = np.concatenate(rel_xyz_rows, axis=0)
        rel_rot_values = np.concatenate(rel_rot_rows, axis=0)
        return {
            self._subkey(self.target_action_xyz_key): self._compute_statistics(rel_xyz_values),
            self._subkey(self.target_action_rot_key): self._compute_statistics(rel_rot_values),
        }

    def prepare_with_dataset(self, dataset):
        cache_path = self._cache_path(dataset)
        cached = self._load_cached_relative_stats(cache_path)
        if cached is not None:
            print(f"[RelativeEEActionTransform] Loaded cached relative-action stats from {cache_path}")
            self._prepared_relative_stats = cached
            return

        computed = self._compute_relative_stats(dataset)
        cache_payload = {
            "action": {
                key: stats.model_dump(mode="json")
                for key, stats in computed.items()
            }
        }
        cache_path.write_text(json.dumps(cache_payload, indent=2))
        print(f"[RelativeEEActionTransform] Saved relative-action stats to {cache_path}")
        self._prepared_relative_stats = computed

    def _ensure_target_action_metadata(self, dataset_metadata):
        action_meta = dataset_metadata.modalities.action
        source_xyz_subkey = self._subkey(self.source_action_xyz_key)
        source_rot_subkey = self._subkey(self.source_action_rot_key)
        target_xyz_subkey = self._subkey(self.target_action_xyz_key)
        target_rot_subkey = self._subkey(self.target_action_rot_key)

        if target_xyz_subkey not in action_meta:
            source_xyz_meta = action_meta[source_xyz_subkey]
            action_meta[target_xyz_subkey] = StateActionMetadata(
                absolute=False,
                rotation_type=source_xyz_meta.rotation_type,
                shape=source_xyz_meta.shape,
                continuous=source_xyz_meta.continuous,
            )
        if target_rot_subkey not in action_meta:
            source_rot_meta = action_meta[source_rot_subkey]
            action_meta[target_rot_subkey] = StateActionMetadata(
                absolute=False,
                rotation_type=source_rot_meta.rotation_type,
                shape=source_rot_meta.shape,
                continuous=source_rot_meta.continuous,
            )

    def set_metadata(self, dataset_metadata):
        super().set_metadata(dataset_metadata)
        self._ensure_target_action_metadata(dataset_metadata)

        if self._prepared_relative_stats is None:
            action_stats = dataset_metadata.statistics.action
            target_xyz_subkey = self._subkey(self.target_action_xyz_key)
            target_rot_subkey = self._subkey(self.target_action_rot_key)
            if target_xyz_subkey in action_stats and target_rot_subkey in action_stats:
                self._prepared_relative_stats = {
                    target_xyz_subkey: action_stats[target_xyz_subkey],
                    target_rot_subkey: action_stats[target_rot_subkey],
                }
            else:
                raise RuntimeError(
                    "RelativeEEActionTransform needs dataset-backed relative-action statistics. "
                    "Call prepare_with_dataset() before set_metadata(), or load checkpoint metadata "
                    "that already contains the target relative-action statistics."
                )

        action_stats = dataset_metadata.statistics.action
        for target_subkey, stats in self._prepared_relative_stats.items():
            action_stats[target_subkey] = stats

    @staticmethod
    def _rot6d_to_matrix(rot_6d):
        return _relative_rot6d_to_matrix(rot_6d)

    @staticmethod
    def _matrix_to_rot6d(rotation):
        return _relative_matrix_to_rot6d(rotation)

    def apply(self, data: dict) -> dict:
        required = [
            self.state_xyz_key,
            self.state_rot_key,
            self.source_action_xyz_key,
            self.source_action_rot_key,
        ]
        if not all(key in data for key in required):
            return data

        anchor_xyz = np.asarray(data[self.state_xyz_key], dtype=np.float64)
        anchor_rot6d = np.asarray(data[self.state_rot_key], dtype=np.float64)
        action_xyz = np.asarray(data[self.source_action_xyz_key], dtype=np.float64)
        action_rot6d = np.asarray(data[self.source_action_rot_key], dtype=np.float64)

        # observation_horizon is 1 for this config, but tolerate a leading time dim.
        anchor_xyz = anchor_xyz.reshape(-1, 3)[0]
        anchor_rot = self._rot6d_to_matrix(anchor_rot6d.reshape(-1, 6)[0])

        flat_xyz = action_xyz.reshape(-1, 3)
        flat_rot = action_rot6d.reshape(-1, 6)
        rel_xyz = []
        rel_rot6d = []
        for xyz, rot6d in zip(flat_xyz, flat_rot):
            target_rot = self._rot6d_to_matrix(rot6d)
            rel_xyz.append((anchor_rot.T @ (xyz - anchor_xyz)).astype(np.float32))
            rel_rot6d.append(self._matrix_to_rot6d(anchor_rot.T @ target_rot))

        data[self.target_action_xyz_key] = np.asarray(rel_xyz, dtype=np.float32).reshape(action_xyz.shape)
        data[self.target_action_rot_key] = np.asarray(rel_rot6d, dtype=np.float32).reshape(action_rot6d.shape)
        data.pop(self.source_action_xyz_key, None)
        data.pop(self.source_action_rot_key, None)
        return data
    

@dataclass
class BaseDataConfig(ABC):
    def modality_config(self) -> dict[str, ModalityConfig]:
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        return {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }

    @abstractmethod
    def transform(self) -> ModalityTransform:
        pass


#####################################################################################
# helper functions
#####################################################################################


TRANSFORM_REGISTRY = {
    cls.__name__: cls
    for cls in [
        VideoToTensor,
        VideoResize,
        VideoColorJitter,
        VideoToNumpy,
        StateActionToTensor,
        StateActionTransform,
        ConcatTransform,
        GR00TTransform,
        RelativeEEActionTransform,
        VideoCrop,
    ]
}

def load_transform_config(config):
    transforms = []

    for item in config["transform"]:
        name = item["name"]

        if name not in TRANSFORM_REGISTRY:
            raise ValueError(f"Unknown transform: {name}")

        params = item.get("params", {}).copy()

        # normalization_modes
        normalization_modes = params.pop("normalization_modes", None)
        if normalization_modes is not None:
            apply_to = params.get("apply_to", [])
            params["normalization_modes"] = {
                key: normalization_modes for key in apply_to
            }

        # valid_names --> valid_index
        if name == "GR00TTransform" and "valid_names" in config:
            robot_body_type = config.get("robot_body_type")
            if robot_body_type is None:
                raise ValueError(
                    "robot_body_type is required when valid_names is configured"
                )
            params["valid_index"] = _resolve_valid_index(
                config["valid_names"],
                robot_body_type,
            )

        transform_cls = TRANSFORM_REGISTRY[name]
        transforms.append(transform_cls(**params))

    return ComposedModalityTransform(transforms=transforms)


def import_external_data_config(data_config_str: str) -> Optional[BaseDataConfig]:
    """
    Import and instantiate an external data configuration class.

    Format: "module_path:ClassName" (e.g., "my_configs:RobotConfig")
    Supports nested modules like "package.submodule:ClassName"
    """
    if ":" not in data_config_str:
        return None

    import importlib
    import os
    import sys
    from pathlib import Path

    # Add current working directory to Python path
    current_dir = str(Path(os.getcwd()).absolute())
    if current_dir not in sys.path:
        sys.path.insert(0, current_dir)

    try:
        module_path, class_name = data_config_str.split(":", 1)
        if not module_path or not class_name:
            raise ValueError(f"Invalid format: '{data_config_str}'. Use 'module:ClassName'")

        print(f"Loading external config: {module_path}.{class_name}")

        module = importlib.import_module(module_path)
        if not hasattr(module, class_name):
            available = [
                n
                for n in dir(module)
                if not n.startswith("_") and isinstance(getattr(module, n), type)
            ]
            raise AttributeError(
                f"Class '{class_name}' not found in '{module_path}'. Available: {available}"
            )

        # assert if the class has 'transform' and 'modality_config' methods
        if not hasattr(getattr(module, class_name), "transform"):
            raise AttributeError(f"Class '{class_name}' does not have a 'transform' method")
        if not hasattr(getattr(module, class_name), "modality_config"):
            raise AttributeError(f"Class '{class_name}' does not have a 'modality_config' method")

        return getattr(module, class_name)()

    except (ModuleNotFoundError, AttributeError, ValueError) as e:
        print(f"Config loading failed: {e}")
        print("Example: my_configs:MyConfig, package.submodule:ClassName")
        raise


def load_data_config(data_config_str: str) -> BaseDataConfig:
    """
    Get a data config class from a string.
    >>> load_data_config("so100")
    >>> get_data_config("dir.subdir.my_configs:RobotConfig")
    """
    if data_config_str in DATA_CONFIG_MAP:
        return DATA_CONFIG_MAP[data_config_str]
    data_config_cls = import_external_data_config(data_config_str)
    if data_config_cls is not None:
        return data_config_cls
    # Yellow warning color
    yellow = "\033[93m"
    reset = "\033[0m"
    raise ValueError(
        f"{yellow}Invalid data_config '{data_config_str}'. "
        f"Available options: {list(DATA_CONFIG_MAP.keys())}, "
        f"or use 'module:ClassName' for external configs{reset}"
    )


def build_data_config(data_config, cfg=None) -> BaseDataConfig:

    if isinstance(data_config, BaseDataConfig):
        return data_config

    if isinstance(data_config, str):
        data_config = load_data_config(data_config)

    if isinstance(data_config, type):
        try:
            return data_config(cfg) 
        except TypeError:
            return data_config()   
    raise TypeError(f"Unsupported data_config type: {type(data_config)}")


def _robot_body_params_path() -> Path:
    return Path(__file__).resolve().parents[2] / "srcs" / "robot_body_params.yaml"


def _resolve_group_indices(
    body_params: dict,
    group_name: str,
    robot_body_type: Optional[str],
) -> list[int]:
    config = body_params.get(robot_body_type)
    if config is None:
        raise ValueError(f"Cannot find config {robot_body_type!r} in robot_body_params.yaml")

    group_indices = (config.get("joints", {}).get("indices_info", {}).get(group_name))

    if group_indices is None:
        raise ValueError(
            f"Unknown valid_index group {group_name!r} in {robot_body_type}. "
            f"Please check robot_body_params.yaml indices_info."
        )
    return [int(index) for index in group_indices]

def _resolve_valid_index(
    valid_index: Optional[list],
    robot_body_type: Optional[str] = None,
) -> Optional[list[int]]:
    if valid_index is None or valid_index == []:
        return None

    resolved_indices = []
    body_params = None
    with _robot_body_params_path().open("r", encoding="utf-8") as f:
        body_params = yaml.safe_load(f)
    for item in valid_index:
        if isinstance(item, int):
            resolved_indices.append(item)
            continue

        resolved_indices.extend(_resolve_group_indices(body_params, item, robot_body_type))

    return resolved_indices


###########################################################################################


class FourierGr1ArmsOnlyDataConfig(BaseDataConfig):
    video_keys = ["video.ego_view","video.ego_view_vlm"]
    state_keys = [
        "state.left_arm",
        "state.right_arm",
        "state.left_hand",
        "state.right_hand",
    ]
    action_keys = [
        "action.left_arm",
        "action.right_arm",
        "action.left_hand",
        "action.right_hand",
    ]
    language_keys = ["annotation.human.action.task_description"]
    observation_indices = [0]
    action_indices = list(range(16))

    def transform(self) -> ModalityTransform:
        transforms = [
            # video transforms
            VideoToTensor(apply_to=self.video_keys),
            VideoCrop(apply_to=self.video_keys, scale=0.95),
            VideoResize(apply_to=self.video_keys, height=224, width=224, interpolation="linear"),
            VideoColorJitter(
                apply_to=self.video_keys,
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=self.video_keys),
            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionSinCosTransform(apply_to=self.state_keys),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes={key: "min_max" for key in self.action_keys},
            ),
            # concat transforms
            ConcatTransform(
                video_concat_order=self.video_keys,
                state_concat_order=self.state_keys,
                action_concat_order=self.action_keys,
            ),
            # model-specific transform
            GR00TTransform(
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
                max_state_dim=64,
                max_action_dim=32,
            ),
        ]
        return ComposedModalityTransform(transforms=transforms)


###########################################################################################


class So100DataConfig(BaseDataConfig):
    video_keys = ["video.webcam"]
    state_keys = ["state.single_arm", "state.gripper"]
    action_keys = ["action.single_arm", "action.gripper"]
    language_keys = ["annotation.human.task_description"]
    observation_indices = [0]
    action_indices = list(range(16))

    def transform(self) -> ModalityTransform:
        transforms = [
            # video transforms
            VideoToTensor(apply_to=self.video_keys),
            VideoCrop(apply_to=self.video_keys, scale=0.95),
            VideoResize(apply_to=self.video_keys, height=224, width=224, interpolation="linear"),
            VideoColorJitter(
                apply_to=self.video_keys,
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=self.video_keys),
            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes={key: "min_max" for key in self.state_keys},
            ),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes={key: "min_max" for key in self.action_keys},
            ),
            # concat transforms
            ConcatTransform(
                video_concat_order=self.video_keys,
                state_concat_order=self.state_keys,
                action_concat_order=self.action_keys,
            ),
            # model-specific transform
            GR00TTransform(
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
                max_state_dim=64,
                max_action_dim=32,
            ),
        ]
        return ComposedModalityTransform(transforms=transforms)


###########################################################################################


class So100DualCamDataConfig(So100DataConfig):
    video_keys = ["video.front", "video.wrist"]
    state_keys = ["state.single_arm", "state.gripper"]
    action_keys = ["action.single_arm", "action.gripper"]
    language_keys = ["annotation.human.task_description"]
    observation_indices = [0]
    action_indices = list(range(16))


###########################################################################################


class UnitreeG1DataConfig(BaseDataConfig):
    video_keys = ["video.rs_view"]
    state_keys = ["state.left_arm", "state.right_arm", "state.left_hand", "state.right_hand"]
    action_keys = ["action.left_arm", "action.right_arm", "action.left_hand", "action.right_hand"]
    language_keys = ["annotation.human.task_description"]
    observation_indices = [0]
    action_indices = list(range(16))

    def transform(self) -> ModalityTransform:
        transforms = [
            # video transforms
            VideoToTensor(apply_to=self.video_keys),
            VideoCrop(apply_to=self.video_keys, scale=0.95),
            VideoResize(apply_to=self.video_keys, height=224, width=224, interpolation="linear"),
            VideoColorJitter(
                apply_to=self.video_keys,
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=self.video_keys),
            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes={key: "min_max" for key in self.state_keys},
            ),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes={key: "min_max" for key in self.action_keys},
            ),
            # concat transforms
            ConcatTransform(
                video_concat_order=self.video_keys,
                state_concat_order=self.state_keys,
                action_concat_order=self.action_keys,
            ),
            # model-specific transform
            GR00TTransform(
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
                max_state_dim=64,
                max_action_dim=32,
            ),
        ]
        return ComposedModalityTransform(transforms=transforms)


class UnitreeG1FullBodyDataConfig(UnitreeG1DataConfig):
    video_keys = ["video.rs_view"]
    state_keys = [
        "state.left_leg",
        "state.right_leg",
        "state.waist",
        "state.left_arm",
        "state.right_arm",
        "state.left_hand",
        "state.right_hand",
    ]
    action_keys = ["action.left_arm", "action.right_arm", "action.left_hand", "action.right_hand"]
    language_keys = ["annotation.human.task_description"]
    observation_indices = [0]
    action_indices = list(range(16))


###########################################################################################


class FourierGr1FullUpperBodyDataConfig(BaseDataConfig):
    video_keys = ["video.front_view"]
    state_keys = [
        "state.left_arm",
        "state.right_arm",
        "state.left_hand",
        "state.right_hand",
        "state.waist",
        "state.neck",
    ]
    action_keys = [
        "action.left_arm",
        "action.right_arm",
        "action.left_hand",
        "action.right_hand",
        "action.waist",
        "action.neck",
    ]
    language_keys = ["annotation.human.action.task_description"]
    observation_indices = [0]
    action_indices = list(range(16))

    def transform(self):
        transforms = [
            # video transforms
            VideoToTensor(apply_to=self.video_keys),
            VideoCrop(apply_to=self.video_keys, scale=0.95),
            VideoResize(apply_to=self.video_keys, height=224, width=224, interpolation="linear"),
            VideoColorJitter(
                apply_to=self.video_keys,
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=self.video_keys),
            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes={key: "min_max" for key in self.state_keys},
            ),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes={key: "min_max" for key in self.action_keys},
            ),
            # concat transforms
            ConcatTransform(
                video_concat_order=self.video_keys,
                state_concat_order=self.state_keys,
                action_concat_order=self.action_keys,
            ),
            GR00TTransform(
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
                max_state_dim=64,
                max_action_dim=32,
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)


###########################################################################################


class BimanualPandaGripperDataConfig(BaseDataConfig):
    video_keys = [
        "video.right_wrist_view",
        "video.left_wrist_view",
        "video.front_view",
    ]
    state_keys = [
        "state.right_arm_eef_pos",
        "state.right_arm_eef_quat",
        "state.right_gripper_qpos",
        "state.left_arm_eef_pos",
        "state.left_arm_eef_quat",
        "state.left_gripper_qpos",
    ]
    action_keys = [
        "action.right_arm_eef_pos",
        "action.right_arm_eef_rot",
        "action.right_gripper_close",
        "action.left_arm_eef_pos",
        "action.left_arm_eef_rot",
        "action.left_gripper_close",
    ]

    language_keys = ["annotation.human.action.task_description"]
    observation_indices = [0]
    action_indices = list(range(16))

    # Used in StateActionTransform for normalization and target rotations
    state_normalization_modes = {
        "state.right_arm_eef_pos": "min_max",
        "state.right_gripper_qpos": "min_max",
        "state.left_arm_eef_pos": "min_max",
        "state.left_gripper_qpos": "min_max",
    }
    state_target_rotations = {
        "state.right_arm_eef_quat": "rotation_6d",
        "state.left_arm_eef_quat": "rotation_6d",
    }
    action_normalization_modes = {
        "action.right_gripper_close": "binary",
        "action.left_gripper_close": "binary",
    }

    def transform(self):
        transforms = [
            # video transforms
            VideoToTensor(apply_to=self.video_keys),
            VideoCrop(apply_to=self.video_keys, scale=0.95),
            VideoResize(apply_to=self.video_keys, height=224, width=224, interpolation="linear"),
            VideoColorJitter(
                apply_to=self.video_keys,
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=self.video_keys),
            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes=self.state_normalization_modes,
                target_rotations=self.state_target_rotations,
            ),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=self.action_normalization_modes,
            ),
            # concat transforms
            ConcatTransform(
                video_concat_order=self.video_keys,
                state_concat_order=self.state_keys,
                action_concat_order=self.action_keys,
            ),
            GR00TTransform(
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
                max_state_dim=64,
                max_action_dim=32,
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)


###########################################################################################


class BimanualPandaHandDataConfig(BimanualPandaGripperDataConfig):
    video_keys = [
        "video.right_wrist_view",
        "video.left_wrist_view",
        "video.ego_view",
    ]
    state_keys = [
        "state.right_arm_eef_pos",
        "state.right_arm_eef_quat",
        "state.right_hand",
        "state.left_arm_eef_pos",
        "state.left_arm_eef_quat",
        "state.left_hand",
    ]
    action_keys = [
        "action.right_arm_eef_pos",
        "action.right_arm_eef_rot",
        "action.right_hand",
        "action.left_arm_eef_pos",
        "action.left_arm_eef_rot",
        "action.left_hand",
    ]
    language_keys = ["annotation.human.action.task_description"]
    observation_indices = [0]
    action_indices = list(range(16))

    # Used in StateActionTransform for normalization and target rotations
    state_normalization_modes = {
        "state.right_arm_eef_pos": "min_max",
        "state.right_hand": "min_max",
        "state.left_arm_eef_pos": "min_max",
        "state.left_hand": "min_max",
    }
    action_normalization_modes = {
        "action.right_hand": "min_max",
        "action.left_hand": "min_max",
    }
    state_target_rotations = {
        "state.right_arm_eef_quat": "rotation_6d",
        "state.left_arm_eef_quat": "rotation_6d",
    }


###########################################################################################


class SinglePandaGripperDataConfig(BimanualPandaGripperDataConfig):
    video_keys = [
        "video.left_view",
        "video.right_view",
        "video.wrist_view",
    ]
    state_keys = [
        "state.end_effector_position_relative",
        "state.end_effector_rotation_relative",
        "state.gripper_qpos",
        "state.base_position",
        "state.base_rotation",
    ]
    action_keys = [
        "action.end_effector_position",
        "action.end_effector_rotation",
        "action.gripper_close",
        "action.base_motion",
        "action.control_mode",
    ]

    language_keys = ["annotation.human.action.task_description"]
    observation_indices = [0]
    action_indices = list(range(16))

    # Used in StateActionTransform for normalization and target rotations
    state_normalization_modes = {
        "state.end_effector_position_relative": "min_max",
        "state.end_effector_rotation_relative": "min_max",
        "state.gripper_qpos": "min_max",
        "state.base_position": "min_max",
        "state.base_rotation": "min_max",
    }
    state_target_rotations = {
        "state.end_effector_rotation_relative": "rotation_6d",
        "state.base_rotation": "rotation_6d",
    }
    action_normalization_modes = {
        "action.end_effector_position": "min_max",
        "action.end_effector_rotation": "min_max",
        "action.gripper_close": "binary",
        "action.base_motion": "min_max",
        "action.control_mode": "binary",
    }


###########################################################################################


class FourierGr1ArmsWaistDataConfig(FourierGr1ArmsOnlyDataConfig):
    video_keys = ["video.ego_view"]
    state_keys = [
        "state.left_arm",
        "state.right_arm",
        "state.left_hand",
        "state.right_hand",
        "state.waist",
    ]
    action_keys = [
        "action.left_arm",
        "action.right_arm",
        "action.left_hand",
        "action.right_hand",
        "action.waist",
    ]
    language_keys = ["annotation.human.coarse_action"]
    observation_indices = [0]
    action_indices = list(range(16))

    def transform(self):
        return super().transform()


###########################################################################################


class OxeDroidDataConfig(BaseDataConfig):
    video_keys = [
        "video.exterior_image_1",
        "video.exterior_image_2",
        "video.wrist_image",
    ]
    state_keys = [
        "state.eef_position",
        "state.eef_rotation",
        "state.gripper_position",
    ]
    action_keys = [
        "action.eef_position_delta",
        "action.eef_rotation_delta",
        "action.gripper_position",
    ]
    language_keys = ["annotation.language.language_instruction"]
    observation_indices = [0]
    action_indices = list(range(16))

    def transform(self):
        transforms = [
            # video transforms
            VideoToTensor(apply_to=self.video_keys),
            VideoCrop(apply_to=self.video_keys, scale=0.95),
            VideoResize(apply_to=self.video_keys, height=224, width=224, interpolation="linear"),
            VideoColorJitter(
                apply_to=self.video_keys,
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=self.video_keys),
            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes={
                    "state.eef_position": "min_max",
                    "state.gripper_position": "min_max",
                },
                target_rotations={
                    "state.eef_rotation": "rotation_6d",
                },
            ),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes={
                    "action.gripper_position": "binary",
                },
                target_rotations={"action.eef_rotation_delta": "axis_angle"},
            ),
            # concat transforms
            ConcatTransform(
                video_concat_order=self.video_keys,
                state_concat_order=self.state_keys,
                action_concat_order=self.action_keys,
            ),
            GR00TTransform(
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
                max_state_dim=64,
                max_action_dim=32,
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)


###########################################################################################


class AgibotGenie1DataConfig(BaseDataConfig):
    video_keys = [
        "video.top_head",
        "video.hand_left",
        "video.hand_right",
    ]
    state_keys = [
        "state.left_arm_joint_position",
        "state.right_arm_joint_position",
        "state.left_effector_position",
        "state.right_effector_position",
        "state.head_position",
        "state.waist_position",
    ]
    action_keys = [
        "action.left_arm_joint_position",
        "action.right_arm_joint_position",
        "action.left_effector_position",
        "action.right_effector_position",
        "action.head_position",
        "action.waist_position",
        "action.robot_velocity",
    ]
    language_keys = ["annotation.language.action_text"]
    observation_indices = [0]
    action_indices = list(range(16))

    def transform(self):
        transforms = [
            # video transforms
            VideoToTensor(apply_to=self.video_keys),
            VideoCrop(apply_to=self.video_keys, scale=0.95),
            VideoResize(apply_to=self.video_keys, height=224, width=224, interpolation="linear"),
            VideoColorJitter(
                apply_to=self.video_keys,
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=self.video_keys),
            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes={key: "min_max" for key in self.state_keys},
            ),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes={key: "min_max" for key in self.action_keys},
            ),
            # concat transforms
            ConcatTransform(
                video_concat_order=self.video_keys,
                state_concat_order=self.state_keys,
                action_concat_order=self.action_keys,
            ),
            GR00TTransform(
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
                max_state_dim=64,
                max_action_dim=32,
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)


class WalkerS2BoxAsync(BaseDataConfig):
    # video_keys = ["video.ego_view"]
    video_keys = ["video.sensor_camera_stereo_color_raw"]
    state_keys = [
        "state.joints",
    ]
    action_keys = [
        "action.joint_command",
    ]
    language_keys = ["annotation.human.action.task_description"]
    observation_video_indices = [0] # video取当前帧
    ovservation_state_indices = [0] # state额外取多帧
    action_indices = list(range(20)) # action取后20frame

    def modality_config(self) -> dict[str, ModalityConfig]:
        video_modality = ModalityConfig(
            delta_indices=self.observation_video_indices,
            modality_keys=self.video_keys,
        )

        state_modality = ModalityConfig(
            delta_indices=self.ovservation_state_indices,
            modality_keys=self.state_keys,
        )

        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )

        language_modality = ModalityConfig(
            delta_indices=self.observation_video_indices,
            modality_keys=self.language_keys,
        )

        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }

        return modality_configs

    def transform(self) -> ModalityTransform:
        transforms = [
            # video transforms
            VideoToTensor(apply_to=self.video_keys),
            # NormalFitVideoCorp(apply_to=self.video_keys),
            VideoResize(apply_to=self.video_keys, height=224, width=224, interpolation="linear"),
            VideoColorJitter(
                apply_to=self.video_keys,
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=self.video_keys),
            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            # StateActionSinCosTransform(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes={key: "min_max" for key in self.state_keys},
            ),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes={key: "min_max" for key in self.action_keys},
            ),
            # concat transforms
            ConcatTransform(
                video_concat_order=self.video_keys,
                state_concat_order=self.state_keys,
                action_concat_order=self.action_keys,
            ),
            # model-specific transform
            GR00TTransform(
                state_horizon=len(self.ovservation_state_indices),
                action_horizon=len(self.action_indices),
                max_state_dim=64,
                max_action_dim=32,
                is_async_mode=False,
                valid_index=[0,1,2,3,4,5,6]
            ),
        ]
        return ComposedModalityTransform(transforms=transforms)


class WalkerS2_1RGB_V3HandDataConfig(BaseDataConfig):
    video_keys = ["video.camera","video.camera_vlm"]
    # video_keys = ["video.camera"]
    state_keys = [
        "state.state",
    ]
    action_keys = [
        "action.action",
    ]
    language_keys = ["annotation.human.action.task_description"]
    observation_indices = [0]
    action_indices = list(range(10))  # 改为只采样当前时间步

    def modality_config(self) -> dict[str, ModalityConfig]:
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )

        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )

        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )

        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )

        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }

        return modality_configs

    def transform(self) -> ModalityTransform:
        transforms = [
            # video transforms
            VideoToTensor(apply_to=self.video_keys),
            # VideoCrop(apply_to=self.video_keys, scale=0.95),
            VideoResize(apply_to=self.video_keys, height=224, width=224, interpolation="linear"),
            VideoColorJitter(
                apply_to=self.video_keys,
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=self.video_keys),
            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes={key: "min_max" for key in self.state_keys},
            ),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes={key: "min_max" for key in self.action_keys},
            ),
            # concat transforms
            ConcatTransform(
                video_concat_order=self.video_keys,
                state_concat_order=self.state_keys,
                action_concat_order=self.action_keys,
            ),
            # model-specific transform
            GR00TTransform(
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
                max_state_dim=42,  # 是否需要改成变量，与config中一致
                max_action_dim=42,
                is_async_mode=True

            ),
        ]
        return ComposedModalityTransform(transforms=transforms)
    


###########################################################################################

class UbtUtarsDataConfig(BaseDataConfig):
    video_keys = [
        "video.head_left",
        "video.head_right",
        "video.wrist_left",
        "video.wrist_right",
    ]
    state_keys = [
        "state.left_arm_js",
        "state.left_hand_js",
        "state.right_arm_js",
        "state.right_hand_js",
    ]
    action_keys = [
        "action.left_arm_a",
        "action.left_hand_a",
        "action.right_arm_a",
        "action.right_hand_a",
    ]
    language_keys = ["annotation.human.action.task_description"]
    observation_indices = [0]
    action_indices = list(range(32))

    def transform(self):
        transforms = [
            # video transforms
            VideoToTensor(apply_to=self.video_keys),
            VideoCrop(apply_to=self.video_keys, scale=0.95),
            VideoResize(apply_to=self.video_keys, height=224, width=224, interpolation="linear"),
            VideoColorJitter(
                apply_to=self.video_keys,
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=self.video_keys),
            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes={key: "min_max" for key in self.state_keys},
            ),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes={key: "min_max" for key in self.action_keys},
            ),
            # concat transforms
            ConcatTransform(
                video_concat_order=self.video_keys,
                state_concat_order=self.state_keys,
                action_concat_order=self.action_keys,
            ),
            GR00TTransform(
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
                max_state_dim=64,
                max_action_dim=32,
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)

###########################################################################################

# For Dema task (right arm)
class UbtDemaRightDataConfig(BaseDataConfig):
    video_keys = [
        # "video.head_left",
        "video.head_right",
        # "video.wrist_left",
        "video.wrist_right",
    ]
    state_keys = [
        # "state.left_arm_js",
        # "state.left_hand_js",
        "state.right_arm_js",
        "state.right_hand_js",
    ]
    action_keys = [
        # "action.left_arm_a",
        # "action.left_hand_a",
        "action.right_arm_a",
        "action.right_hand_a",
    ]
    language_keys = ["annotation.human.action.task_description"]
    observation_indices = [0]
    action_indices = list(range(32))

    def transform(self):
        transforms = [
            # video transforms
            VideoToTensor(apply_to=self.video_keys),
            VideoSideNoise(apply_to=self.video_keys, side="left"),
            VideoCrop(apply_to=self.video_keys, scale=0.95),
            VideoResize(apply_to=self.video_keys, height=224, width=224, interpolation="linear"),
            VideoColorJitter(
                apply_to=self.video_keys,
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=self.video_keys),
            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes={key: "min_max" for key in self.state_keys},
            ),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes={key: "min_max" for key in self.action_keys},
            ),
            # concat transforms
            ConcatTransform(
                video_concat_order=self.video_keys,
                state_concat_order=self.state_keys,
                action_concat_order=self.action_keys,
            ),
            GR00TTransform(
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
                max_state_dim=64,
                max_action_dim=32,
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)
    
###########################################################################################

# For Dema task (left arm)
class UbtDemaLeftDataConfig(BaseDataConfig):
    video_keys = [
        # "video.head_left",
        "video.head_right",
        "video.wrist_left",
        # "video.wrist_right",
    ]
    state_keys = [
        "state.left_arm_js",
        "state.left_hand_js",
        # "state.right_arm_js",
        # "state.right_hand_js",
    ]
    action_keys = [
        "action.left_arm_a",
        "action.left_hand_a",
        # "action.right_arm_a",
        # "action.right_hand_a",
    ]
    language_keys = ["annotation.human.action.task_description"]
    observation_indices = [0]
    action_indices = list(range(32))

    def transform(self):
        transforms = [
            # video transforms
            VideoToTensor(apply_to=self.video_keys),
            VideoSideNoise(apply_to=self.video_keys, side="right"),
            VideoCrop(apply_to=self.video_keys, scale=0.95),
            VideoResize(apply_to=self.video_keys, height=224, width=224, interpolation="linear"),
            VideoColorJitter(
                apply_to=self.video_keys,
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=self.video_keys),
            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes={key: "min_max" for key in self.state_keys},
            ),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes={key: "min_max" for key in self.action_keys},
            ),
            # concat transforms
            ConcatTransform(
                video_concat_order=self.video_keys,
                state_concat_order=self.state_keys,
                action_concat_order=self.action_keys,
            ),
            GR00TTransform(
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
                max_state_dim=64,
                max_action_dim=32,
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)
    
###########################################################################################

class WalkerS2_1RGB_V3HandRelativeEEDataConfig(BaseDataConfig):
    video_keys = ["video.camera"]
    state_keys = [
        "state.arm_ee_xyz",
        "state.arm_ee_rot_6d",
        "state.left_hand",
    ]
    source_action_keys = [
        "action.arm_ee_xyz",
        "action.arm_ee_rot_6d",
        "action.left_hand",
    ]
    # Model-facing labels are relative EE deltas so normalization uses delta stats.
    action_keys = [
        "action.arm_delta_xyz_local",
        "action.arm_delta_rot_6d_local",
        "action.left_hand",
    ]
    language_keys = ["annotation.human.action.task_description"]
    observation_indices = [0]
    action_indices = list(range(10))

    def modality_config(self) -> dict[str, ModalityConfig]:
        video_modality = ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.video_keys)
        state_modality = ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.state_keys)
        action_modality = ModalityConfig(delta_indices=self.action_indices, modality_keys=self.source_action_keys)
        language_modality = ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.language_keys)
        return {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }

    def transform(self) -> ModalityTransform:
        transforms = [
            VideoToTensor(apply_to=self.video_keys),
            VideoResize(apply_to=self.video_keys, height=224, width=224, interpolation="linear"),
            VideoColorJitter(
                apply_to=self.video_keys,
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=self.video_keys),
            RelativeEEActionTransform(apply_to=self.source_action_keys),
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes={key: "min_max" for key in self.state_keys},
            ),
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes={key: "min_max" for key in self.action_keys},
            ),
            ConcatTransform(
                video_concat_order=self.video_keys,
                state_concat_order=self.state_keys,
                action_concat_order=self.action_keys,
            ),
            GR00TTransform(
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
                max_state_dim=15,
                max_action_dim=15,
                use_history=False,
            ),
        ]
        return ComposedModalityTransform(transforms=transforms)

###########################################################################################

class WalkerS2_1RGB_V3HandBimanualRelativeEEDataConfig(BaseDataConfig):
    video_keys = ["video.camera"]
    state_keys = [
        "state.left_arm_ee_xyz",
        "state.left_arm_ee_rot_6d",
        "state.left_hand",
        "state.right_arm_ee_xyz",
        "state.right_arm_ee_rot_6d",
        "state.right_hand",
    ]
    source_action_keys = [
        "action.left_arm_ee_xyz",
        "action.left_arm_ee_rot_6d",
        "action.left_hand",
        "action.right_arm_ee_xyz",
        "action.right_arm_ee_rot_6d",
        "action.right_hand",
    ]
    action_keys = [
        "action.left_arm_delta_xyz_local",
        "action.left_arm_delta_rot_6d_local",
        "action.left_hand",
        "action.right_arm_delta_xyz_local",
        "action.right_arm_delta_rot_6d_local",
        "action.right_hand",
    ]
    language_keys = ["annotation.human.action.task_description"]
    observation_indices = [0]
    action_indices = list(range(10))

    def modality_config(self) -> dict[str, ModalityConfig]:
        return {
            "video": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.video_keys),
            "state": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.state_keys),
            "action": ModalityConfig(delta_indices=self.action_indices, modality_keys=self.source_action_keys),
            "language": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.language_keys),
        }
    
    def transform(self) -> ModalityTransform:
        left_relative_action = RelativeEEActionTransform(
            apply_to=[
                "action.left_arm_ee_xyz",
                "action.left_arm_ee_rot_6d",
            ],
            state_xyz_key="state.left_arm_ee_xyz",
            state_rot_key="state.left_arm_ee_rot_6d",
            source_action_xyz_key="action.left_arm_ee_xyz",
            source_action_rot_key="action.left_arm_ee_rot_6d",
            target_action_xyz_key="action.left_arm_delta_xyz_local",
            target_action_rot_key="action.left_arm_delta_rot_6d_local",
            stats_cache_name="walker_s2_1rgb_v3hand_bimanual_relative_ee_left",
        )
        right_relative_action = RelativeEEActionTransform(
            apply_to=[
                "action.right_arm_ee_xyz",
                "action.right_arm_ee_rot_6d",
            ],
            state_xyz_key="state.right_arm_ee_xyz",
            state_rot_key="state.right_arm_ee_rot_6d",
            source_action_xyz_key="action.right_arm_ee_xyz",
            source_action_rot_key="action.right_arm_ee_rot_6d",
            target_action_xyz_key="action.right_arm_delta_xyz_local",
            target_action_rot_key="action.right_arm_delta_rot_6d_local",
            stats_cache_name="walker_s2_1rgb_v3hand_bimanual_relative_ee_right",
        )
        transforms = [
            VideoToTensor(apply_to=self.video_keys),
            VideoResize(apply_to=self.video_keys, height=224, width=224, interpolation="linear"),
            VideoColorJitter(
                apply_to=self.video_keys,
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=self.video_keys),
            left_relative_action,
            right_relative_action,
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes={key: "min_max" for key in self.state_keys},
            ),
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes={key: "min_max" for key in self.action_keys},
            ),
            ConcatTransform(
                video_concat_order=self.video_keys,
                state_concat_order=self.state_keys,
                action_concat_order=self.action_keys,
            ),
            GR00TTransform(
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
                max_state_dim=30,
                max_action_dim=30,
                use_history=False,
            ),
        ]
        return ComposedModalityTransform(transforms=transforms)

###########################################################################################
class WalkerS2_1RGB_V3HandBimanualAbsoluteEEDataConfig(BaseDataConfig):
    video_keys = ["video.camera"]

    state_keys = [
        "state.left_arm_ee_xyz",
        "state.left_arm_ee_rot_6d",
        "state.left_hand",
        "state.right_arm_ee_xyz",
        "state.right_arm_ee_rot_6d",
        "state.right_hand",
    ]
    action_keys = [
        "action.left_arm_ee_xyz",
        "action.left_arm_ee_rot_6d",
        "action.left_hand",
        "action.right_arm_ee_xyz",
        "action.right_arm_ee_rot_6d",
        "action.right_hand",
    ]
    
  
    language_keys = ["annotation.human.action.task_description"]
    observation_indices = [0]
    action_indices = list(range(10))

    def modality_config(self) -> dict[str, ModalityConfig]:
        return {
            "video": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.video_keys),
            "state": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.state_keys),
            "action": ModalityConfig(delta_indices=self.action_indices, modality_keys=self.action_keys),
            "language": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.language_keys),
        }
    
    def transform(self) -> ModalityTransform:
        
        transforms = [
            VideoToTensor(apply_to=self.video_keys),
            VideoResize(apply_to=self.video_keys, height=224, width=224, interpolation="linear"),
            VideoColorJitter(
                apply_to=self.video_keys,
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=self.video_keys),

            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes={key: "min_max" for key in self.state_keys},
            ),
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes={key: "min_max" for key in self.action_keys},
            ),
            ConcatTransform(
                video_concat_order=self.video_keys,
                state_concat_order=self.state_keys,
                action_concat_order=self.action_keys,
            ),
            GR00TTransform(
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
                max_state_dim=30,
                max_action_dim=30,
                use_history=False,
            ),
        ]
        return ComposedModalityTransform(transforms=transforms)
    
###########################################################################################

class UnifiedDataConfig(BaseDataConfig):
    def __init__(self, cfg):
        self.cfg = cfg
        self.video_keys = cfg["video_keys"]
        self.state_keys = cfg["state_keys"]
        self.action_keys = cfg["action_keys"]
        self.language_keys = cfg["language_keys"]

        self.observation_indices = cfg["observation_indices"]
        self.action_indices = cfg["action_indices"]
        self.source_action_keys = cfg.get(
            "source_action_keys",
            self.action_keys,
        )

    def modality_config(self) -> dict[str, ModalityConfig]:
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )

        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )

        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )

        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )

        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }

        return modality_configs

    
    def transform(self) -> ModalityTransform:
        return load_transform_config(self.cfg)

###########################################################################################

DATA_CONFIG_MAP = {
    "fourier_gr1_arms_waist": FourierGr1ArmsWaistDataConfig(),
    "fourier_gr1_arms_only": FourierGr1ArmsOnlyDataConfig(),
    "fourier_gr1_full_upper_body": FourierGr1FullUpperBodyDataConfig(),
    "bimanual_panda_gripper": BimanualPandaGripperDataConfig(),
    "bimanual_panda_hand": BimanualPandaHandDataConfig(),
    "single_panda_gripper": SinglePandaGripperDataConfig(),
    "so100": So100DataConfig(),
    "so100_dualcam": So100DualCamDataConfig(),
    "unitree_g1": UnitreeG1DataConfig(),
    "unitree_g1_full_body": UnitreeG1FullBodyDataConfig(),
    "oxe_droid": OxeDroidDataConfig(),
    "agibot_genie1": AgibotGenie1DataConfig(),
    "ubt_utars": UbtUtarsDataConfig(),
    "ubt_dema_right": UbtDemaRightDataConfig(),
    "ubt_dema_left": UbtDemaLeftDataConfig(),
    "walker_s2_1rgb_v3hand_relative_ee": WalkerS2_1RGB_V3HandRelativeEEDataConfig(),
    "walker_s2_1rgb_v3hand_bimanual_relative_ee": WalkerS2_1RGB_V3HandBimanualRelativeEEDataConfig(),
    "walker_s2_1rgb_v3hand_bimanual_absolute_ee": WalkerS2_1RGB_V3HandBimanualAbsoluteEEDataConfig(),
    "walker_s2_box_async": WalkerS2BoxAsync(),
    "walker_s2_1rgb_v3hand": WalkerS2_1RGB_V3HandDataConfig(),
    "unified_data_config": UnifiedDataConfig,
}
