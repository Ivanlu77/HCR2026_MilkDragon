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


"""
In this file, we define 3 types of datasets:
1. LeRobotSingleDataset: a single dataset for a given embodiment tag
2. LeRobotMixtureDataset: a mixture of datasets for a given list of embodiment tags
3. CachedLeRobotSingleDataset: a single dataset for a given embodiment tag,
                                with caching for the video frames

See `scripts/load_dataset.py` for examples on how to use these datasets.
"""

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from torch.utils.data import Dataset
from tqdm import tqdm

from gr00t.utils.video import get_all_frames, get_frames_by_timestamps

from .embodiment_tags import EmbodimentTag
from .schema import (
    DatasetMetadata,
    DatasetStatisticalValues,
    LeRobotModalityMetadata,
    LeRobotStateActionMetadata,
    StateActionMetadata,
)
from .transform import ComposedModalityTransform

LE_ROBOT_MODALITY_FILENAME = "meta/modality.json"
LE_ROBOT_EPISODE_FILENAME = "meta/episodes.jsonl"
LE_ROBOT_TASKS_FILENAME = "meta/tasks.jsonl"
LE_ROBOT_LANGUAGE_AUGMENTATIONS_FILENAME = "meta/language_augmentations.json"
LE_ROBOT_STEP_WEIGHTS_FILENAME = "meta/step_weights.json"
LE_ROBOT_INFO_FILENAME = "meta/info.json"
LE_ROBOT_STATS_FILENAME = "meta/stats.json"
LE_ROBOT_DATA_FILENAME = "data/*/*.parquet"


def calculate_dataset_statistics(parquet_paths: list[Path]) -> dict:
    """Calculate the dataset statistics of all columns for a list of parquet files."""
    # Dataset statistics
    all_low_dim_data_list = []
    # Collect all the data
    for parquet_path in tqdm(
        sorted(list(parquet_paths)),
        desc="Collecting all parquet files...",
    ):
        # Load the parquet file
        parquet_data = pd.read_parquet(parquet_path)
        parquet_data = parquet_data
        all_low_dim_data_list.append(parquet_data)
    all_low_dim_data = pd.concat(all_low_dim_data_list, axis=0)
    # Compute dataset statistics
    dataset_statistics = {}
    for le_modality in all_low_dim_data.columns:
        print(f"Computing statistics for {le_modality}...")
        # check if the data is the modality is actually a list of numbers
        # skip if it is a string
        if isinstance(all_low_dim_data[le_modality].iloc[0], str):
            print(f"Skipping {le_modality} because it is a string")
            continue

        np_data = np.vstack(
            [np.asarray(x, dtype=np.float32) for x in all_low_dim_data[le_modality]]
        )
        dataset_statistics[le_modality] = {
            "mean": np.mean(np_data, axis=0).tolist(),
            "std": np.std(np_data, axis=0).tolist(),
            "min": np.min(np_data, axis=0).tolist(),
            "max": np.max(np_data, axis=0).tolist(),
            "q01": np.quantile(np_data, 0.01, axis=0).tolist(),
            "q99": np.quantile(np_data, 0.99, axis=0).tolist(),
        }
    return dataset_statistics


class ModalityConfig(BaseModel):
    """Configuration for a modality."""

    delta_indices: list[int]
    """Delta indices to sample relative to the current index. The returned data will correspond to the original data at a sampled base index + delta indices."""
    modality_keys: list[str]
    """The keys to load for the modality in the dataset."""


class LeRobotSingleDataset(Dataset):
    """
    Base dataset class for LeRobot that supports sharding.
    """

    def __init__(
        self,
        dataset_path: Path | str,
        modality_configs: dict[str, ModalityConfig],
        embodiment_tag: str | EmbodimentTag,
        video_backend: str = "torchcodec",
        video_backend_kwargs: dict | None = None,
        transforms: ComposedModalityTransform | None = None,
        num_terminal_frames: int = 4,
        async_frames_num: int = 9,
        speedup: float = 1.0,
        speedup_strategy: str = "uniform",
        seed: int = 42,
        language_augmentation: bool = False,
        language_augmentation_seed: int = 42,
        episode_ids: Sequence[int] | None = None,
        randomize_async_frames: bool = True,
        dataset_index: int = 0,
        use_step_weights: bool = False
    ):
        """
        Initialize the dataset.

        Args:
            dataset_path (Path | str): The path to the dataset.
            modality_configs (dict[str, ModalityConfig]): The configuration for each modality. The keys are the modality names, and the values are the modality configurations.
                See `ModalityConfig` for more details.
            video_backend (str): Backend for video reading.
            video_backend_kwargs (dict): Keyword arguments for the video backend when initializing the video reader.
            transforms (ComposedModalityTransform): The transforms to apply to the dataset.
            embodiment_tag (EmbodimentTag): Overload the embodiment tag for the dataset. e.g. define it as "new_embodiment"
            episode_ids (Sequence[int] | None): Optional episode whitelist. When provided, only
                steps belonging to these episodes are exposed by the dataset.
            randomize_async_frames (bool): Whether asynchronous VLM frame offsets are sampled
                randomly. Disable this for deterministic validation.
            dataset_index (int): Stable source-dataset index used to distinguish identical
                episode IDs from different datasets during validation.
        """
        # first check if the path directory exists
        if not Path(dataset_path).exists():
            raise FileNotFoundError(f"Dataset path {dataset_path} does not exist")

        self.modality_configs = modality_configs
        self.video_backend = video_backend
        self.video_backend_kwargs = video_backend_kwargs if video_backend_kwargs is not None else {}
        self.transforms = (
            transforms if transforms is not None else ComposedModalityTransform(transforms=[])
        )
        # Optional prefix limits populated automatically by LeRobotMixtureDataset.
        # They keep runtime state/action arrays aligned with the metadata used by
        # normalization when source datasets expose different trailing dimensions.
        self._state_action_dim_limits: dict[str, dict[str, int]] = {
            "state": {},
            "action": {},
        }

        self._dataset_path = Path(dataset_path)
        self._dataset_name = self._dataset_path.name
        if isinstance(embodiment_tag, EmbodimentTag):
            self.tag = embodiment_tag.value
        else:
            self.tag = embodiment_tag

        # speedup configuration
        # when >1, dataset will be downsampled by this factor. three strategies are
        # supported:
        #   * "uniform": keep roughly every N-th original index
        #   * "nonuniform": randomly sample indices (reseeded each epoch)
        #   * "adaptive": adaptively sample indices based on the trajectory
        #  bill new add
        self.speedup: float = speedup
        self.speedup_strategy: str = speedup_strategy
        print('use speedup:', self.speedup)
        print('use speedup_strategy:', self.speedup_strategy)
        if self.speedup < 1.0:
            raise ValueError("speedup must be >= 1.0")
        if self.speedup_strategy not in ("uniform", "nonuniform", "adaptive"):
            raise ValueError("speedup_strategy must be 'uniform', 'nonuniform' or 'adaptive'")
        # optional seed for reproducibility when using nonuniform sampling
        self.seed = seed
        self.language_augmentation = bool(language_augmentation)
        self.language_augmentation_seed = int(language_augmentation_seed)
        self._episode_ids = None if episode_ids is None else {int(x) for x in episode_ids}
        self.randomize_async_frames = bool(randomize_async_frames)
        self.dataset_index = int(dataset_index)
        if self._episode_ids is not None and not self._episode_ids:
            raise ValueError("episode_ids must contain at least one episode")
        print('use language_augmentation:', self.language_augmentation)
        
        self._metadata = self._get_metadata(EmbodimentTag(self.tag))
        self._trajectory_ids, self._trajectory_lengths = self._get_trajectories()
        
        # [New Add] RelativeEEActionTransform 需要在 set_metadata() 前访问 dataset：lerobot_modality_meta、data_path_pattern、chunk_size
        # LeRobot-specific config (needed before sampling steps)
        self._lerobot_modality_meta = self._get_lerobot_modality_meta()
        self._lerobot_info_meta = self._get_lerobot_info_meta()
        self._data_path_pattern = self._get_data_path_pattern()
        self._video_path_pattern = self._get_video_path_pattern()
        self._chunk_size = self._get_chunk_size()
        self._language_augmentations = (
            self._get_language_augmentations() if self.language_augmentation else {}
        )
        
        # initialize current trajectory cache used by adaptive sampling
        self.curr_traj_data = None
        self.curr_traj_id = None
        
        self._sampled_indices_by_traj: dict[int, np.ndarray] = {}
        self._sampled_pos_by_traj_and_base: dict[tuple[int, int], int] = {}
        
        self._all_steps = self._get_all_steps()
        self._modality_keys = self._get_modality_keys()
        self._delta_indices = self._get_delta_indices()
        self._max_delta_index = self._get_max_delta_index()

        # NOTE(YL): method to predict the task progress
        if "action.task_progress" in self._modality_keys["action"]:
            print("action.task_progress is in the action modality, task progress will be label")
            self._modality_keys["action"].append("action.task_progress")
            self._metadata.modalities.action["task_progress"] = StateActionMetadata(
                absolute=True, rotation_type=None, shape=(1,), continuous=True
            )
            # assume the task progress is uniformly distributed between 0 and 1
            self._metadata.statistics.action["task_progress"] = DatasetStatisticalValues(
                max=[1.0], min=[0.0], mean=[0.5], std=[0.2887], q01=[0.01], q99=[0.99]
            )

        self.set_transforms_metadata(self.metadata)
        self.set_epoch(0)

        print(f"Initialized dataset {self.dataset_name} with {embodiment_tag}")

        # LeRobot-specific config
        self._lerobot_modality_meta = self._get_lerobot_modality_meta()
        self._lerobot_info_meta = self._get_lerobot_info_meta()
        self._data_path_pattern = self._get_data_path_pattern()
        self._video_path_pattern = self._get_video_path_pattern()
        self._chunk_size = self._get_chunk_size()
        self._tasks = self._get_tasks()
        self.curr_traj_data = None
        self.curr_traj_id = None

        self.async_frames_num = async_frames_num
        self.num_terminal_frames = num_terminal_frames

        step_weights_path = self.dataset_path / LE_ROBOT_STEP_WEIGHTS_FILENAME

        # 2. 调用封装好的核心方法
        self.use_step_weights = use_step_weights  # 传入的 bool 变量
        self._step_weights_dict = None

        if self.use_step_weights:
            self._step_weights_dict = self._get_step_weights_dict(step_weights_path)
            if self._step_weights_dict is not None:
                print(f"{self.dataset_path.parts[-1]}: use episode weight = True")
            else:
                print(f"{self.dataset_path.parts[-1]}: use episode weight = False (Failed to load weights)")

        #import pdb; pdb.set_trace()
        # Check if the dataset is valid
        self._check_integrity()

    @property
    def dataset_path(self) -> Path:
        """The path to the dataset that contains the METADATA_FILENAME file."""
        return self._dataset_path

    @property
    def metadata(self) -> DatasetMetadata:
        """The metadata for the dataset, loaded from metadata.json in the dataset directory"""
        return self._metadata

    @property
    def trajectory_ids(self) -> np.ndarray:
        """The trajectory IDs in the dataset, stored as a 1D numpy array of strings."""
        return self._trajectory_ids

    @property
    def trajectory_lengths(self) -> np.ndarray:
        """The trajectory lengths in the dataset, stored as a 1D numpy array of integers.
        The order of the lengths is the same as the order of the trajectory IDs.
        """
        return self._trajectory_lengths

    @property
    def all_steps(self) -> list[tuple[int, int]]:
        """The trajectory IDs and base indices for all steps in the dataset.LE_ROBOT_LANGUAGE_AUGMENTATIONS_FILENAME = "meta/language_augmentations.json"
        Example:
            self.trajectory_ids: [0, 1, 2]
            self.trajectory_lengths: [3, 2, 4]
            return: [
                ("traj_0", 0), ("traj_0", 1), ("traj_0", 2),
                ("traj_1", 0), ("traj_1", 1),
                ("traj_2", 0), ("traj_2", 1), ("traj_2", 2), ("traj_2", 3)
            ]
        """
        return self._all_steps

    @property
    def modality_keys(self) -> dict:
        """The modality keys for the dataset. The keys are the modality names, and the values are the keys for each modality.

        Example: {
            "video": ["video.image_side_0", "video.image_side_1"],
            "state": ["state.eef_position", "state.eef_rotation"],
            "action": ["action.eef_position", "action.eef_rotation"],
            "language": ["language.human.task"],
            "timestamp": ["timestamp"],
            "reward": ["reward"],
        }
        """
        return self._modality_keys

    @property
    def delta_indices(self) -> dict[str, np.ndarray]:
        """The delta indices for the dataset. The keys are the modality.key, and the values are the delta indices for each modality.key."""
        return self._delta_indices

    def _get_max_delta_index(self) -> int:
        """Calculate the maximum delta index across all modalities.
        Returns:
            int: The maximum delta index value.
        """
        max_delta_index = 0
        for delta_index in self.delta_indices.values():
            max_delta_index = max(max_delta_index, delta_index.max())
        return max_delta_index

    @property
    def max_delta_index(self) -> int:
        """The maximum delta index across all modalities."""
        return self._max_delta_index

    @property
    def dataset_name(self) -> str:
        """The name of the dataset."""
        return self._dataset_name

    @property
    def lerobot_modality_meta(self) -> LeRobotModalityMetadata:
        """The metadata for the LeRobot dataset."""
        return self._lerobot_modality_meta

    @property
    def lerobot_info_meta(self) -> dict:
        """The metadata for the LeRobot dataset."""
        return self._lerobot_info_meta

    @property
    def data_path_pattern(self) -> str:
        """The path pattern for the LeRobot dataset."""
        return self._data_path_pattern

    @property
    def video_path_pattern(self) -> str:
        """The path pattern for the LeRobot dataset."""
        return self._video_path_pattern

    @property
    def chunk_size(self) -> int:
        """The chunk size for the LeRobot dataset."""
        return self._chunk_size

    @property
    def tasks(self) -> pd.DataFrame:
        """The tasks for the dataset."""
        return self._tasks

    def _get_metadata(self, embodiment_tag: EmbodimentTag) -> DatasetMetadata:
        """Get the metadata for the dataset.

        Returns:
            dict: The metadata for the dataset.
        """

        # 1. Modality metadata
        modality_meta_path = self.dataset_path / LE_ROBOT_MODALITY_FILENAME
        assert (
            modality_meta_path.exists()
        ), f"Please provide a {LE_ROBOT_MODALITY_FILENAME} file in {self.dataset_path}"

        # 1.1. State and action modalities
        simplified_modality_meta: dict[str, dict] = {}
        with open(modality_meta_path, "r") as f:
            le_modality_meta = LeRobotModalityMetadata.model_validate(json.load(f))
        for modality in ["state", "action"]:
            simplified_modality_meta[modality] = {}
            le_state_action_meta: dict[str, LeRobotStateActionMetadata] = getattr(
                le_modality_meta, modality
            )
            for subkey in le_state_action_meta:
                state_action_dtype = np.dtype(le_state_action_meta[subkey].dtype)
                if np.issubdtype(state_action_dtype, np.floating):
                    continuous = True
                else:
                    continuous = False
                simplified_modality_meta[modality][subkey] = {
                    "absolute": le_state_action_meta[subkey].absolute,
                    "rotation_type": le_state_action_meta[subkey].rotation_type,
                    "shape": [
                        le_state_action_meta[subkey].end - le_state_action_meta[subkey].start
                    ],
                    "continuous": continuous,
                }

        # 1.2. Video modalities
        le_info_path = self.dataset_path / LE_ROBOT_INFO_FILENAME
        assert (
            le_info_path.exists()
        ), f"Please provide a {LE_ROBOT_INFO_FILENAME} file in {self.dataset_path}"
        with open(le_info_path, "r") as f:
            le_info = json.load(f)
        simplified_modality_meta["video"] = {}
        for new_key in le_modality_meta.video:
            original_key = le_modality_meta.video[new_key].original_key
            if original_key is None:
                original_key = new_key
            le_video_meta = le_info["features"][original_key]
            height = le_video_meta["shape"][le_video_meta["names"].index("height")]
            width = le_video_meta["shape"][le_video_meta["names"].index("width")]
            # NOTE(FH): different lerobot dataset versions have different keys for the number of channels and fps
            try:
                channels = le_video_meta["shape"][le_video_meta["names"].index("channel")]
                fps = le_video_meta["video_info"]["video.fps"]
            except (ValueError, KeyError):
                # channels = le_video_meta["shape"][le_video_meta["names"].index("channels")]
                channels = le_video_meta["info"]["video.channels"]
                fps = le_video_meta["info"]["video.fps"]
            simplified_modality_meta["video"][new_key] = {
                "resolution": [width, height],
                "channels": channels,
                "fps": fps,
            }

        # 2. Dataset statistics
        stats_path = self.dataset_path / LE_ROBOT_STATS_FILENAME
        try:
            with open(stats_path, "r") as f:
                le_statistics = json.load(f)
            for stat in le_statistics.values():
                DatasetStatisticalValues.model_validate(stat)
        except (FileNotFoundError, ValidationError) as e:
            print(f"Failed to load dataset statistics: {e}")
            print(f"Calculating dataset statistics for {self.dataset_name}")
            # Get all parquet files in the dataset paths
            parquet_files = list((self.dataset_path).glob(LE_ROBOT_DATA_FILENAME))
            le_statistics = calculate_dataset_statistics(parquet_files)
            with open(stats_path, "w") as f:
                json.dump(le_statistics, f, indent=4)
        dataset_statistics = {}
        for our_modality in ["state", "action"]:
            dataset_statistics[our_modality] = {}
            for subkey in simplified_modality_meta[our_modality]:
                dataset_statistics[our_modality][subkey] = {}
                state_action_meta = le_modality_meta.get_key_meta(f"{our_modality}.{subkey}")
                assert isinstance(state_action_meta, LeRobotStateActionMetadata)
                le_modality = state_action_meta.original_key
                # LeRobot stats also include scalar bookkeeping fields such as
                # ``count``. They are not per-joint values, so do not slice them
                # using the state/action dimension indices or expose them as
                # normalization statistics.
                for stat_name in ("min", "max", "mean", "std", "q01", "q99"):
                    indices = np.arange(
                        state_action_meta.start,
                        state_action_meta.end,
                    )
                    stat = np.array(le_statistics[le_modality][stat_name])
                    dataset_statistics[our_modality][subkey][stat_name] = stat[indices].tolist()

        # 3. Full dataset metadata
        metadata = DatasetMetadata(
            statistics=dataset_statistics,  # type: ignore
            modalities=simplified_modality_meta,  # type: ignore
            embodiment_tag=embodiment_tag,
        )

        return metadata

    def _get_trajectories(self) -> tuple[np.ndarray, np.ndarray]:
        """Get the trajectories in the dataset."""
        # Get trajectory lengths, IDs, and whitelist from dataset metadata
        episode_path = self.dataset_path / LE_ROBOT_EPISODE_FILENAME
        with open(episode_path, "r") as f:
            episode_metadata = [json.loads(line) for line in f]
        trajectory_ids = []
        trajectory_lengths = []
        for episode in episode_metadata:
            episode_id = int(episode["episode_index"])
            if self._episode_ids is not None and episode_id not in self._episode_ids:
                continue
            trajectory_ids.append(episode_id)
            trajectory_lengths.append(episode["length"])

        if self._episode_ids is not None:
            found_ids = set(trajectory_ids)
            missing_ids = sorted(self._episode_ids - found_ids)
            if missing_ids:
                raise ValueError(
                    f"Requested episode_ids are missing from {episode_path}: {missing_ids}"
                )
        return np.array(trajectory_ids), np.array(trajectory_lengths)

    ### old: origin
    # def _get_all_steps(self) -> list[tuple[int, int]]:
    #     """Get the trajectory IDs and base indices for all steps in the dataset.

    #     Returns:
    #         list[tuple[str, int]]: A list of (trajectory_id, base_index) tuples.

    #     Example:
    #         self.trajectory_ids: [0, 1, 2]
    #         self.trajectory_lengths: [3, 2, 4]
    #         return: [
    #             ("traj_0", 0), ("traj_0", 1), ("traj_0", 2),
    #             ("traj_1", 0), ("traj_1", 1),
    #             ("traj_2", 0), ("traj_2", 1), ("traj_2", 2), ("traj_2", 3)
    #         ]
    #     """
    #     all_steps: list[tuple[int, int]] = []
    #     for trajectory_id, trajectory_length in zip(self.trajectory_ids, self.trajectory_lengths):
    #         for base_index in range(trajectory_length):
    #             all_steps.append((trajectory_id, base_index))
    #     return all_steps
    
    def _get_all_steps(self) -> list[tuple[int, int]]:
        all_steps: list[tuple[int, int]] = []

        # rebuild caches
        self._sampled_indices_by_traj = {}
        self._sampled_pos_by_traj_and_base = {}

        for trajectory_id, trajectory_length in zip(self.trajectory_ids, self.trajectory_lengths):
            if self.speedup_strategy == "adaptive":
                sampled = self._adaptive_indices(trajectory_length, trajectory_id)
            else:
                sampled = self._downsample_indices(trajectory_length, trajectory_id) #enter here default.

            sampled = np.asarray(sampled, dtype=int)
            self._sampled_indices_by_traj[int(trajectory_id)] = sampled

            for pos, base_index in enumerate(sampled):
                self._sampled_pos_by_traj_and_base[(int(trajectory_id), int(base_index))] = pos
                all_steps.append((int(trajectory_id), int(base_index)))

        return all_steps 

    def _downsample_indices(self, length: int, trajectory_id: int | None = None) -> np.ndarray:
        # compatibility alias for adaptive call
        if self.speedup_strategy == "adaptive":
            assert trajectory_id is not None, "trajectory_id required for adaptive sampling"
            return self._adaptive_indices(length, trajectory_id)
        # rest of method unchanged
        if self.speedup <= 1.0:
            return np.arange(length)
        # number of points to keep
        keep = int(np.ceil(length / self.speedup))
        if self.speedup_strategy == "uniform":
            # floor because indices must be integers; ensure last index is length-1
            idx = np.floor(np.arange(keep) * self.speedup).astype(int)
            idx[-1] = length - 1
            #print('idx', idx)
            return idx
        elif self.speedup_strategy == "nonuniform":
            rng = np.random.default_rng(self.seed + self.epoch)
            idx = rng.choice(length, size=keep, replace=False)
            return np.sort(idx)
        else:  # adaptive
            # should never hit because handled above
            return self._adaptive_indices(length, trajectory_id)

    def _adaptive_indices(self, length: int, trajectory_id: int) -> np.ndarray:
        """Generate indices with higher resolution in quickly changing regions.
        Points with larger change are more likely to be included when downsampling by ``speedup``.
        """
        if not hasattr(self, "_adaptive_debug_printed"):
            print("[DEBUG] DATASET VERSION: 2026-03-16 adaptive fix v2")
            self._adaptive_debug_printed = True        

        if self.speedup <= 1.0:
            return np.arange(length, dtype=int)

        traj = self.get_trajectory_data(trajectory_id)

        state_cols = []
        for k, v in self._lerobot_modality_meta.state.items():
            orig = v.original_key if v.original_key is not None else k
            if orig in traj.columns:
                state_cols.append(orig)

        features = []
        for col in state_cols:
            x = traj[col]
            x = np.stack(x.to_numpy()).astype(np.float32) if x.dtype == object else traj[col].to_numpy().astype(np.float32)[:, None]
            features.append(x)

        if not features:
            keep = int(np.ceil(length / self.speedup))
            idx = np.floor(np.arange(keep) * self.speedup).astype(int)
            idx[-1] = length - 1
            return np.unique(idx)

        arr = np.concatenate(features, axis=1)
        diffs = np.linalg.norm(np.diff(arr, axis=0), axis=1)
        diffs = np.concatenate([[0.0], diffs])

        importance = diffs + 1e-6
        cum = np.cumsum(importance)
        cum = cum / cum[-1]

        keep = int(np.ceil(length / self.speedup))
        targets = np.linspace(0.0, 1.0, keep)
        idx = np.searchsorted(cum, targets)
        idx[0] = 0
        idx[-1] = length - 1

        #import pdb; pdb.set_trace()
        return np.unique(np.clip(idx, 0, length - 1))
    
    def _get_modality_keys(self) -> dict:
        """Get the modality keys for the dataset.
        The keys are the modality names, and the values are the keys for each modality.
        See property `modality_keys` for the expected format.
        """
        modality_keys = defaultdict(list)
        for modality, config in self.modality_configs.items():
            modality_keys[modality] = config.modality_keys
        return modality_keys

    def _get_delta_indices(self) -> dict[str, np.ndarray]:
        """Restructure the delta indices to use modality.key as keys instead of just the modalities."""
        delta_indices: dict[str, np.ndarray] = {}
        for config in self.modality_configs.values():
            for key in config.modality_keys:
                delta_indices[key] = np.array(config.delta_indices)
        return delta_indices

    def _get_lerobot_modality_meta(self) -> LeRobotModalityMetadata:
        """Get the metadata for the LeRobot dataset."""
        modality_meta_path = self.dataset_path / LE_ROBOT_MODALITY_FILENAME
        assert (
            modality_meta_path.exists()
        ), f"Please provide a {LE_ROBOT_MODALITY_FILENAME} file in {self.dataset_path}"
        with open(modality_meta_path, "r") as f:
            modality_meta = LeRobotModalityMetadata.model_validate(json.load(f))
        return modality_meta

    def _get_lerobot_info_meta(self) -> dict:
        """Get the metadata for the LeRobot dataset."""
        info_meta_path = self.dataset_path / LE_ROBOT_INFO_FILENAME
        with open(info_meta_path, "r") as f:
            info_meta = json.load(f)
        return info_meta

    def _get_data_path_pattern(self) -> str:
        """Get the data path pattern for the LeRobot dataset."""
        return self.lerobot_info_meta["data_path"]

    def _get_video_path_pattern(self) -> str:
        """Get the video path pattern for the LeRobot dataset."""
        return self.lerobot_info_meta["video_path"]

    def _get_chunk_size(self) -> int:
        """Get the chunk size for the LeRobot dataset."""
        return self.lerobot_info_meta["chunks_size"]

    def _get_tasks(self) -> pd.DataFrame:
        """Get the tasks for the dataset."""
        tasks_path = self.dataset_path / LE_ROBOT_TASKS_FILENAME
        with open(tasks_path, "r") as f:
            tasks = [json.loads(line) for line in f]
        df = pd.DataFrame(tasks)
        return df.set_index("task_index")

    def _get_step_weights_dict(self, step_weights_path: Path | str) -> dict | None:
        """
        Load and parse the step weights for each episode from the specified JSON file.
        
        Returns:
            dict: A dictionary mapping episode index (str) to a dict containing 'weights' (list[float]).
            None: If the file does not exist or parsing fails.
        """
        weights_path = Path(step_weights_path)
        if not weights_path.exists():
            print(f"Episode weight file not found at {weights_path}")
            return None

        try:
            with open(weights_path, "r", encoding="utf-8") as f:
                raw_data = json.load(f)
            
            processed_weights = {
                str(ep_idx): {
                    "weights": [float(w) for w in ep_val.get("weights", [])]
                }
                for ep_idx, ep_val in raw_data.items()
            }
            print(f"Successfully loaded episode weights from {weights_path}")
            return processed_weights

        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
            print(f"Error parsing weight file {weights_path}: {e}")
            return None
    
    def _get_language_augmentations(self) -> dict[int, dict[str, np.ndarray | list[str]]]:
        """Load per-task prompt variants for deterministic runtime language augmentation."""
        aug_path = self.dataset_path / LE_ROBOT_LANGUAGE_AUGMENTATIONS_FILENAME
        if not aug_path.exists():
            raise FileNotFoundError(
                f"language_augmentation=True but {LE_ROBOT_LANGUAGE_AUGMENTATIONS_FILENAME} "
                f"does not exist in {self.dataset_path}"
            )

        with open(aug_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if not isinstance(payload, dict):
            raise ValueError(f"{aug_path} must be a JSON object keyed by task_index")

        augmentations: dict[int, dict[str, np.ndarray | list[str]]] = {}
        for raw_task_index, raw_entry in payload.items():
            task_index = int(raw_task_index)
            if isinstance(raw_entry, list):
                raw_prompts = raw_entry
                raw_weights = [1.0] * len(raw_prompts)
            elif isinstance(raw_entry, dict):
                raw_prompts = raw_entry.get("prompts")
                raw_weights = raw_entry.get("weights")
            else:
                raise ValueError(
                    f"{aug_path} task {task_index} must be a prompt list or a "
                    "weighted object with 'prompts' and 'weights'"
                )

            if not isinstance(raw_prompts, list) or len(raw_prompts) == 0:
                raise ValueError(f"{aug_path} task {task_index} must contain a non-empty prompt list")
            variants = [str(item) for item in raw_prompts]
            if any(not item.strip() for item in variants):
                raise ValueError(f"{aug_path} task {task_index} contains an empty prompt")

            if not isinstance(raw_weights, list) or len(raw_weights) != len(variants):
                raise ValueError(
                    f"{aug_path} task {task_index} weights must be a list with "
                    f"{len(variants)} entries"
                )
            weights = np.asarray(raw_weights, dtype=np.float64)
            if not np.all(np.isfinite(weights)):
                raise ValueError(f"{aug_path} task {task_index} contains non-finite weights")
            if np.any(weights < 0):
                raise ValueError(f"{aug_path} task {task_index} contains negative weights")
            weight_sum = float(weights.sum())
            if weight_sum <= 0:
                raise ValueError(f"{aug_path} task {task_index} weights must sum to a positive value")

            cumulative_weights = np.cumsum(weights / weight_sum)
            cumulative_weights[-1] = 1.0
            augmentations[task_index] = {
                "prompts": variants,
                "cumulative_weights": cumulative_weights,
            }
            #print('augmentations:')
            #print(augmentations)
        return augmentations

    def _select_language_variant(
        self,
        *,
        task_index: int,
        trajectory_id: int,
        base_index: int,
        step_index: int,
        default_prompt: str,
    ) -> str:
        if not self.language_augmentation:
            return default_prompt

        augmentation = self._language_augmentations.get(int(task_index))
        if not augmentation:
            return default_prompt
        variants = augmentation["prompts"]
        cumulative_weights = augmentation["cumulative_weights"]
        

        payload = (
            f"{self.language_augmentation_seed}|{self.epoch}|{int(trajectory_id)}|"
            f"{int(base_index)}|{int(step_index)}|{int(task_index)}" #这个 payload 就是“随机数的输入种子”。只要这些值不变，后面得到的随机数就不变。
        ).encode("utf-8")
        digest = hashlib.blake2b(payload, digest_size=8).digest()
        unit_value = int.from_bytes(digest, byteorder="little", signed=False) / float(1 << 64) #unit_value ∈ [0, 1)

        cumulative_weights = cumulative_weights/cumulative_weights.sum()
        cumulative_weights = np.cumsum(cumulative_weights) ###把[1,1,1..1] -> [0.125,0.25,...1]
        variant_index = int(np.searchsorted(cumulative_weights, unit_value, side="right"))
        variant_index = min(variant_index, len(variants) - 1)
        return variants[variant_index]
    
    def _check_integrity(self):
        """Use the config to check if the keys are valid and detect silent data corruption."""
        ERROR_MSG_HEADER = f"Error occurred in initializing dataset {self.dataset_name}:\n"

        for modality_config in self.modality_configs.values():
            for key in modality_config.modality_keys:
                if key == "lapa_action" or key == "dream_actions":
                    continue  # no need for any metadata for lapa actions because it comes normalized
                # Check if the key is valid
                if key == "action.task_progress":
                    continue

                try:
                    self.lerobot_modality_meta.get_key_meta(key)
                except Exception as e:
                    raise ValueError(
                        ERROR_MSG_HEADER + f"Unable to find key {key} in modality metadata:\n{e}"
                    )

    def set_transforms_metadata(self, metadata: DatasetMetadata):
        """Set the metadata for the transforms. This is useful for transforms that need to know the metadata, such as the normalization values."""
        self._prepare_transforms_dataset_context(self.transforms) 
        self.transforms.set_metadata(metadata)

    def align_state_action_dims(self, target_dims: dict[str, dict[str, int]]) -> None:
        """Prefix-crop state/action metadata and runtime arrays to common dimensions.

        ``target_dims`` is computed by :class:`LeRobotMixtureDataset`; it is not a
        user-facing configuration.  Rebuilding the pydantic model from a deep dump
        avoids mutating metadata objects that may still be referenced elsewhere.
        """
        metadata_dict = self._metadata.model_dump(mode="json")

        for modality in ("state", "action"):
            modality_targets = target_dims.get(modality, {})
            modality_metadata = metadata_dict["modalities"][modality]
            modality_statistics = metadata_dict["statistics"][modality]

            for key, target_dim_value in modality_targets.items():
                target_dim = int(target_dim_value)
                if key not in modality_metadata or key not in modality_statistics:
                    raise ValueError(
                        f"Cannot align missing field {modality}.{key} in dataset "
                        f"{self.dataset_name}"
                    )

                shape = modality_metadata[key]["shape"]
                if len(shape) != 1:
                    raise ValueError(
                        f"Automatic dimension alignment only supports 1D fields, got "
                        f"{modality}.{key} shape {shape} in dataset {self.dataset_name}"
                    )
                source_dim = int(shape[0])
                if target_dim <= 0 or target_dim > source_dim:
                    raise ValueError(
                        f"Cannot align {modality}.{key} from {source_dim} to "
                        f"{target_dim} in dataset {self.dataset_name}"
                    )

                if source_dim != target_dim:
                    print(
                        f"[MixtureDataset] Cropping {self.dataset_name} "
                        f"{modality}.{key}: {source_dim} -> {target_dim}"
                    )

                modality_metadata[key]["shape"] = [target_dim]
                for statistic_name in ("min", "max", "mean", "std", "q01", "q99"):
                    values = modality_statistics[key][statistic_name]
                    if len(values) < target_dim:
                        raise ValueError(
                            f"Statistic {statistic_name} for {modality}.{key} in "
                            f"dataset {self.dataset_name} has {len(values)} values, "
                            f"expected at least {target_dim}"
                        )
                    modality_statistics[key][statistic_name] = values[:target_dim]

        self._metadata = DatasetMetadata.model_validate(metadata_dict)
        self._state_action_dim_limits = {
            modality: {key: int(dim) for key, dim in target_dims.get(modality, {}).items()}
            for modality in ("state", "action")
        }

    def _prepare_transforms_dataset_context(self, transform):
        ###这一步会让 RelativeEEActionTransform.prepare_with_dataset() 扫 parquet，计算 relative delta 的 min/max/mean/std/q01/q99，并写 cache 到 meta/relative_stats...json。
        prepare_fn = getattr(transform, "prepare_with_dataset", None)
        if callable(prepare_fn):
            prepare_fn(self)
        child_transforms = getattr(transform, "transforms", None)
        if child_transforms is not None:
            for child_transform in child_transforms:
                self._prepare_transforms_dataset_context(child_transform)
                
    def set_epoch(self, epoch: int):
        """Set the epoch for the dataset.

        Args:
            epoch (int): The epoch to set.
        """
        self.epoch = epoch

    def __len__(self) -> int:
        """Get the total number of data points in the dataset.

        Returns:
            int: the total number of data points in the dataset.
        """
        return len(self.all_steps)

    def __str__(self) -> str:
        """Get the description of the dataset."""
        return f"{self.dataset_name} ({len(self)} steps)"

    def __getitem__(self, index: int) -> dict:
        """Get the data for a single step in a trajectory.

        Args:
            index (int): The index of the step to get.

        Returns:
            dict: The data for the step.
        """
        trajectory_id, base_index = self.all_steps[index]
        transformed = self.transforms(self.get_step_data(trajectory_id, base_index))
        # Keep the episode identity after modality transforms so validation can aggregate
        # per-step action errors into a per-trajectory metric.
        transformed["episode_index"] = np.asarray(trajectory_id, dtype=np.int64)
        transformed["dataset_index"] = np.asarray(self.dataset_index, dtype=np.int64)
        action_keys = self.modality_keys["action"]
        if action_keys:
            action_step_indices = base_index + self.delta_indices[action_keys[0]]
            trajectory_index = self.get_trajectory_index(trajectory_id)
            trajectory_length = int(self.trajectory_lengths[trajectory_index])
            transformed["action_time_mask"] = np.asarray(
                (action_step_indices >= 0) & (action_step_indices < trajectory_length),
                dtype=bool,
            )
        return transformed

    def get_step_data(self, trajectory_id: int, base_index: int) -> dict:
        """Get the RAW data for a single step in a trajectory. No transforms are applied.

        Args:
            trajectory_id (int): The name of the trajectory.
            base_index (int): The base step index in the trajectory.

        Returns:
            dict: The RAW data for the step.

        Example return:
            {
                "video": {
                    "video.image_side_0": [B, T, H, W, C],
                    "video.image_side_1": [B, T, H, W, C],
                },
                "state": {
                    "state.eef_position": [B, T, state_dim],
                    "state.eef_rotation": [B, T, state_dim],
                },
                "action": {
                    "action.eef_position": [B, T, action_dim],
                    "action.eef_rotation": [B, T, action_dim],
                },
            }
        """
        data = {}
        # Get the data for all modalities
        self.curr_traj_data = self.get_trajectory_data(trajectory_id)
        for modality in self.modality_keys:
            # Get the data corresponding to each key in the modality
            for key in self.modality_keys[modality]:
                data[key] = self.get_data_by_modality(trajectory_id, modality, key, base_index)
        
        trajectory_index = self.get_trajectory_index(trajectory_id)
        trajectory_length_val = int(self.trajectory_lengths[trajectory_index])
        
        # Compute task status labels: 1 if base_index is in last num_terminal_frames of trajectory
        terminal_start_idx = trajectory_length_val - self.num_terminal_frames
        is_terminal = 1.0 if base_index >= terminal_start_idx else 0.0
        data["task_status"] = np.array([is_terminal]) 
        #print(f"[DEBUG] get_step_data: base_index={base_index}, trajectory_length={trajectory_length_val}, terminal_start={terminal_start_idx}, is_terminal={is_terminal}")
 
        weight_scaler = self.get_step_data_weight(trajectory_id, base_index)
        data["weight"] = np.array([weight_scaler], dtype=np.float32)

        return data

    def get_step_data_weight(self, trajectory_id: int, base_index: int) -> float:
        """根据 trajectory_id 和 base_index 获取对应步骤的权重标量。
        如果未启用权重或找不到对应权重，默认返回 1.0。
        """
        if not getattr(self, "use_step_weights", False) or self._step_weights_dict is None:
            return 1.0
        
        traj_key = str(trajectory_id)
        
        if traj_key in self._step_weights_dict:
            weights_list = self._step_weights_dict[traj_key].get("weights", [])
            
            if 0 <= base_index < len(weights_list):
                return float(weights_list[base_index])
            else:
                return 1.0
        
        return 1.0

    def get_trajectory_data(self, trajectory_id: int) -> pd.DataFrame:
        """Get the data for a trajectory."""
        if self.curr_traj_id == trajectory_id and self.curr_traj_data is not None:
            return self.curr_traj_data
        else:
            chunk_index = self.get_episode_chunk(trajectory_id)
            parquet_path = self.dataset_path / self.data_path_pattern.format(
                episode_chunk=chunk_index, episode_index=trajectory_id
            )
            assert parquet_path.exists(), f"Parquet file not found at {parquet_path}"
            return pd.read_parquet(parquet_path)

    def get_trajectory_index(self, trajectory_id: int) -> int:
        """Get the index of the trajectory in the dataset by the trajectory ID.
        This is useful when you need to get the trajectory length or sampling weight corresponding to the trajectory ID.

        Args:
            trajectory_id (str): The ID of the trajectory.

        Returns:
            int: The index of the trajectory in the dataset.
        """
        trajectory_indices = np.where(self.trajectory_ids == trajectory_id)[0]
        if len(trajectory_indices) != 1:
            raise ValueError(
                f"Error finding trajectory index for {trajectory_id}, found {trajectory_indices=}"
            )
        return trajectory_indices[0]

    def get_episode_chunk(self, ep_index: int) -> int:
        """Get the chunk index for an episode index."""
        return ep_index // self.chunk_size

    def retrieve_data_and_pad(
        self,
        array: np.ndarray,
        step_indices: np.ndarray,
        max_length: int,
        padding_strategy: str = "first_last",
    ) -> np.ndarray:
        """Retrieve the data from the dataset and pad it if necessary.
        Args:
            array (np.ndarray): The array to retrieve the data from.
            step_indices (np.ndarray): The step indices to retrieve the data for.
            max_length (int): The maximum length of the data.
            padding_strategy (str): The padding strategy, either "first" or "last".
        """
        # Get the padding indices
        front_padding_indices = step_indices < 0
        end_padding_indices = step_indices >= max_length
        padding_positions = np.logical_or(front_padding_indices, end_padding_indices)
        # Retrieve the data with the non-padding indices
        # If there exists some padding, Given T step_indices, the shape of the retrieved data will be (T', ...) where T' < T
        raw_data = array[step_indices[~padding_positions]]
        assert isinstance(raw_data, np.ndarray), f"{type(raw_data)=}"
        # This is the shape of the output, (T, ...)
        if raw_data.ndim == 1:
            expected_shape = (len(step_indices),)
        else:
            expected_shape = (len(step_indices), *array.shape[1:])

        # Pad the data
        output = np.zeros(expected_shape)
        # Assign the non-padded data
        output[~padding_positions] = raw_data
        # If there exists some padding, pad the data
        if padding_positions.any():
            if padding_strategy == "first_last":
                # Use first / last step data to pad
                front_padding_data = array[0]
                end_padding_data = array[-1]
                output[front_padding_indices] = front_padding_data
                output[end_padding_indices] = end_padding_data
            elif padding_strategy == "zero":
                # Use zero padding
                output[padding_positions] = 0
            else:
                raise ValueError(f"Invalid padding strategy: {padding_strategy}")
        return output

    def get_video_path(self, trajectory_id: int, key: str) -> Path:
        chunk_index = self.get_episode_chunk(trajectory_id)
        original_key = self.lerobot_modality_meta.video[key].original_key
        if original_key is None:
            original_key = key
        video_filename = self.video_path_pattern.format(
            episode_chunk=chunk_index, episode_index=trajectory_id, video_key=original_key
        )
        return self.dataset_path / video_filename

    def _get_step_indices_from_sampled_timeline(
        self,
        trajectory_id: int,
        base_index: int,
        delta_indices: np.ndarray,
    ) -> np.ndarray:
        sampled = self._sampled_indices_by_traj[int(trajectory_id)]
        sample_pos = self._sampled_pos_by_traj_and_base[(int(trajectory_id), int(base_index))]

        target_pos = sample_pos + delta_indices
        target_pos = np.clip(target_pos, 0, len(sampled) - 1)

        return sampled[target_pos]
    
    def _get_step_indices(
        self,
        trajectory_id: int,
        base_index: int,
        delta_indices: np.ndarray,
    ) -> np.ndarray:
        if self.speedup_strategy in ("uniform", "nonuniform", "adaptive"):
            return self._get_step_indices_from_sampled_timeline(
                trajectory_id=trajectory_id,
                base_index=base_index,
                delta_indices=delta_indices,
            )
        return delta_indices + base_index
    
    def get_video(
        self,
        trajectory_id: int,
        key: str,
        base_index: int,
    ) -> np.ndarray:
        """Get the video frames for a trajectory by a base index.

        Args:
            dataset (BaseSingleDataset): The dataset to retrieve the data from.
            trajectory_id (str): The ID of the trajectory.
            key (str): The key of the video.
            base_index (int): The base index of the trajectory.

        Returns:
            np.ndarray: The video frames for the trajectory and frame indices. Shape: (T, H, W, C)
        """
        # Get the step indices
        #step_indices = self.delta_indices[key] + base_index
        # if "_vlm" in key:
        #     random_indices = np.random.randint(-self.async_frames_num, 1, size=step_indices.shape)
        #     # print("step indices ",trajectory_id,step_indices,random_indices,self.delta_indices[key],random_indices + base_index)
        #     step_indices = random_indices + base_index
        
        #bill change for speed-up
        step_indices = self._get_step_indices(
            trajectory_id=trajectory_id,
            base_index=base_index,
            delta_indices=self.delta_indices[key],
        ) ###bill add
        if "_vlm" in key:
            if self.randomize_async_frames:
                random_indices = np.random.randint(
                    -self.async_frames_num, 1, size=step_indices.shape
                )
            else:
                random_indices = np.zeros_like(step_indices)
            step_indices = random_indices + step_indices
        # print(f"{step_indices=}")
        # Get the trajectory index
        trajectory_index = self.get_trajectory_index(trajectory_id)
        # Ensure the indices are within the valid range
        # This is equivalent to padding the video with extra frames at the beginning and end
        step_indices = np.maximum(step_indices, 0)
        step_indices = np.minimum(step_indices, self.trajectory_lengths[trajectory_index] - 1)
        assert key.startswith("video."), f"Video key must start with 'video.', got {key}"
        # Get the sub-key
        key = key.replace("video.", "")
        video_path = self.get_video_path(trajectory_id, key)
        # Get the action/state timestamps for each frame in the video
        assert self.curr_traj_data is not None, f"No data found for {trajectory_id=}"
        assert "timestamp" in self.curr_traj_data.columns, f"No timestamp found in {trajectory_id=}"
        timestamp: np.ndarray = self.curr_traj_data["timestamp"].to_numpy()
        # Get the corresponding video timestamps from the step indices
        video_timestamp = timestamp[step_indices]

        return get_frames_by_timestamps(
            video_path.as_posix(),
            video_timestamp,
            video_backend=self.video_backend,
            video_backend_kwargs=self.video_backend_kwargs,
        )

    def get_state_or_action(
        self,
        trajectory_id: int,
        modality: str,
        key: str,
        base_index: int,
    ) -> np.ndarray:
        """Get the state or action data for a trajectory by a base index.
        If the step indices are out of range, pad with the data:
            if the data is stored in absolute format, pad with the first or last step data;
            otherwise, pad with zero.

        Args:
            dataset (BaseSingleDataset): The dataset to retrieve the data from.
            trajectory_id (int): The ID of the trajectory.
            modality (str): The modality of the data.
            key (str): The key of the data.
            base_index (int): The base index of the trajectory.

        Returns:
            np.ndarray: The data for the trajectory and step indices.
        """
        # Get the step indices
        step_indices = self.delta_indices[key] + base_index
        # Get the trajectory index
        trajectory_index = self.get_trajectory_index(trajectory_id)
        # Get the maximum length of the trajectory
        max_length = self.trajectory_lengths[trajectory_index]

        # this handles action.task_progress if specified
        if key == "action.task_progress":
            # Get frame_index array and apply proper bounds checking and padding
            frame_index_array = self.curr_traj_data["frame_index"].to_numpy()
            # Use retrieve_data_and_pad to handle out-of-bounds indices
            frame_index = self.retrieve_data_and_pad(
                array=frame_index_array,
                step_indices=step_indices,
                max_length=max_length,
                padding_strategy="first_last",  # Use first/last for task progress
            )
            # get the task progress by using "frame index / trajectory length"
            progress = frame_index / max_length
            progress = progress.reshape(-1, 1)
            return progress

        assert key.startswith(modality + "."), f"{key} must start with {modality + '.'}, got {key}"
        # Get the sub-key, e.g. state.joint_angles -> joint_angles
        key = key.replace(modality + ".", "")
        # Get the lerobot key
        le_state_or_action_cfg = getattr(self.lerobot_modality_meta, modality)
        le_key = le_state_or_action_cfg[key].original_key
        if le_key is None:
            le_key = key
        # Get the data array, shape: (T, D)
        assert self.curr_traj_data is not None, f"No data found for {trajectory_id=}"
        assert le_key in self.curr_traj_data.columns, f"No {le_key} found in {trajectory_id=}"
        data_array: np.ndarray = np.stack(self.curr_traj_data[le_key])  # type: ignore
        if data_array.ndim == 1:
            assert (
                data_array.shape[0] == max_length
            ), f"Expected 1D array with length {max_length}, got {data_array.shape} array"
            data_array = data_array.reshape(-1, 1)
        assert data_array.ndim == 2, f"Expected 2D array, got {data_array.shape} array"
        le_indices = np.arange(
            le_state_or_action_cfg[key].start,
            le_state_or_action_cfg[key].end,
        )
        data_array = data_array[:, le_indices]
        target_dim = self._state_action_dim_limits.get(modality, {}).get(key)
        if target_dim is not None:
            if data_array.shape[-1] < target_dim:
                raise ValueError(
                    f"Runtime field {modality}.{key} in dataset {self.dataset_name} "
                    f"has dimension {data_array.shape[-1]}, smaller than the common "
                    f"dimension {target_dim}"
                )
            data_array = data_array[:, :target_dim]
        # Get the state or action configuration
        state_or_action_cfg = getattr(self.metadata.modalities, modality)[key]

        # Pad the data
        return self.retrieve_data_and_pad(
            array=data_array,
            step_indices=step_indices,
            max_length=max_length,
            padding_strategy="first_last" if state_or_action_cfg.absolute else "zero",
        )

    def get_language(
        self,
        trajectory_id: int,
        key: str,
        base_index: int,
    ) -> list[str]:
        """Get the language annotation data for a trajectory by step indices.

        Args:
            dataset (BaseSingleDataset): The dataset to retrieve the data from.
            trajectory_id (int): The ID of the trajectory.
            key (str): The key of the annotation.
            base_index (int): The base index of the trajectory.

        Returns:
            list[str]: The annotation data for the trajectory and step indices. If no matching data is found, return empty strings.
        """
        assert self.curr_traj_data is not None, f"No data found for {trajectory_id=}"
        # Get the step indices
        step_indices = self.delta_indices[key] + base_index
        # Get the trajectory index
        trajectory_index = self.get_trajectory_index(trajectory_id)
        # Get the maximum length of the trajectory
        max_length = self.trajectory_lengths[trajectory_index]
        # Get the end times corresponding to the closest indices
        step_indices = np.maximum(step_indices, 0)
        step_indices = np.minimum(step_indices, max_length - 1)
        # Get the annotations
        task_indices: list[int] = []
        assert key.startswith(
            "annotation."
        ), f"Language key must start with 'annotation.', got {key}"
        subkey = key.replace("annotation.", "")
        annotation_meta = self.lerobot_modality_meta.annotation
        assert annotation_meta is not None, f"Annotation metadata is None for {subkey}"
        assert (
            subkey in annotation_meta
        ), f"Annotation key {subkey} not found in metadata, available annotation keys: {annotation_meta.keys()}"
        subkey_meta = annotation_meta[subkey]
        original_key = subkey_meta.original_key
        if original_key is None:
            original_key = key
        prompts: list[str] = []
        for i in range(len(step_indices)):
            step_index = int(step_indices[i])
            task_index = int(self.curr_traj_data[original_key][step_index].item())
            default_prompt = str(self.tasks.loc[task_index]["task"])
            prompts.append(
                self._select_language_variant(
                    task_index=task_index,
                    trajectory_id=trajectory_id,
                    base_index=base_index,
                    step_index=step_index,
                    default_prompt=default_prompt,
                )
            )
        #import pdb; pdb.set_trace()
        return prompts
        #for i in range(len(step_indices)):
            #task_indices.append(self.curr_traj_data[original_key][step_indices[i]].item())
        #return self.tasks.loc[task_indices]["task"].tolist()

    def get_data_by_modality(
        self,
        trajectory_id: int,
        modality: str,
        key: str,
        base_index: int,
    ):
        """Get the data corresponding to the modality for a trajectory by a base index.
        This method will call the corresponding helper method based on the modality.
        See the helper methods for more details.
        NOTE: For the language modality, the data is padded with empty strings if no matching data is found.

        Args:
            dataset (BaseSingleDataset): The dataset to retrieve the data from.
            trajectory_id (int): The ID of the trajectory.
            modality (str): The modality of the data.
            key (str): The key of the data.
            base_index (int): The base index of the trajectory.
        """
        if modality == "video":
            return self.get_video(trajectory_id, key, base_index)
        elif modality == "state" or modality == "action":
            return self.get_state_or_action(trajectory_id, modality, key, base_index)
        elif modality == "language":
            return self.get_language(trajectory_id, key, base_index)
        else:
            raise ValueError(f"Invalid modality: {modality}")


class CachedLeRobotSingleDataset(LeRobotSingleDataset):
    def __init__(self, img_resize: tuple[int, int] | None = None, *args, **kwargs):
        """
        This class caches the video frames for each trajectory and key.
        It is recommended to use this class if the video frames need to be accessed multiple times.

        Args:
            resize_img (tuple[int, int], optional): The size to resize the video frames to reduce memory usage.
        """
        # Convert img_resize to tuple if it is not already
        if img_resize is not None and not isinstance(img_resize, tuple):
            img_resize = tuple(img_resize)
            assert len(img_resize) == 2, f"Expected tuple of length 2, got {img_resize}"
        self.img_resize = img_resize

        # Initialize img_resize attribute first to ensure it exists
        super().__init__(*args, **kwargs)
        cached_frames: dict[str, np.ndarray] = {}

        for key in self.modality_keys["video"]:
            all_frames = []
            key = key.replace("video.", "")
            for trajectory_id, trajectory_length in tqdm(
                zip(self.trajectory_ids, self.trajectory_lengths),
                total=len(self.trajectory_ids),
                desc=f"Caching {key} frames",
            ):
                video_path = self.get_video_path(trajectory_id, key)
                frames = get_all_frames(
                    video_path.as_posix(),
                    video_backend=self.video_backend,
                    video_backend_kwargs=self.video_backend_kwargs,
                    resize_size=img_resize,
                )
                assert frames.ndim == 4, f"Expected 4D array, got {frames.shape} array"
                assert frames.shape[3] == 3, f"Expected 3 channels, got {frames.shape[3]} channels"
                # assert (
                #     frames.shape[0] == trajectory_length
                # ), f"Expected {trajectory_length} frames, got {frames.shape[0]} frames"
                all_frames.append(frames)
            cached_frames[key] = np.concatenate(all_frames, axis=0)
            print(f"{key}: {cached_frames[key].shape}")
        self.cached_frames = cached_frames
        self.start_indices = np.cumsum(self.trajectory_lengths) - self.trajectory_lengths

    def get_video(self, trajectory_id: int, key: str, base_index: int) -> np.ndarray:
        step_indices = self.delta_indices[key] + base_index
        # Get the trajectory index
        trajectory_index = self.get_trajectory_index(trajectory_id)
        # Ensure the indices are within the valid range
        # This is equivalent to padding the video with extra frames at the beginning and end
        step_indices = np.maximum(step_indices, 0)
        step_indices = np.minimum(step_indices, self.trajectory_lengths[trajectory_index] - 1)
        assert key.startswith("video."), f"Video key must start with 'video.', got {key}"
        # Get the sub-key
        key = key.replace("video.", "")
        # Calculate the absolute indices
        absolute_indices = self.start_indices[trajectory_index] + step_indices
        return self.cached_frames[key][absolute_indices]

    def get_step_data(self, trajectory_id: int, base_index: int) -> dict:
        """Get the RAW data for a single step. No transforms are applied.

        Args:
            trajectory_id (str): The ID of the trajectory.
            base_index (int): The base index of the step.

        Returns:
            dict: The data for the step.
        """
        data = {}
        self.curr_traj_data = self.get_trajectory_data(trajectory_id)
        # Get the data for all modalities
        for modality in self.modality_keys:
            # Get the data corresponding to each key in the modality
            for key in self.modality_keys[modality]:
                data[key] = self.get_data_by_modality(trajectory_id, modality, key, base_index)
        return data

    def set_transforms_metadata(self, metadata: DatasetMetadata):
        """Set the metadata for the transforms. This is useful for transforms that need to know the metadata, such as the normalization values."""
        if self.img_resize is not None:
            all_video_keys = [key for key in self.modality_keys["video"]]
            for key in metadata.modalities.video:
                if key in all_video_keys:
                    metadata.modalities.video[key].resolution = self.img_resize
        super().set_transforms_metadata(metadata)


def safe_hash(input_tuple):
    # keep 128 bits of the hash
    tuple_string = repr(input_tuple).encode("utf-8")
    sha256 = hashlib.sha256()
    sha256.update(tuple_string)

    seed = int(sha256.hexdigest(), 16)

    return seed & 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF


class MixtureSpecElement(BaseModel):
    dataset_path: list[Path] | Path = Field(..., description="The path to the dataset.")
    dataset_weight: float = Field(..., description="The weight of the dataset in the mixture.")
    distribute_weights: bool = Field(
        default=False,
        description="Whether to distribute the weights of the dataset across all the paths. If True, the weights will be evenly distributed across all the paths.",
    )
    
class LeRobotMixtureDataset(Dataset):
    """
    A mixture of multiple datasets. This class samples a single dataset based on the dataset weights 
    and then calls the `__getitem__` method of the sampled dataset.
    It pre-allocates step-level index mappings at the start of each epoch to ensure worker-safe parallelism.
    """

    def __init__(
        self,
        data_mixture: Sequence[tuple["LeRobotSingleDataset", float]],
        mode: str,
        balance_dataset_weights: bool = True,
        balance_trajectory_weights: bool = True,
        seed: int = 42,
        metadata_config: dict = {
            "percentile_mixing_method": "min_max",
        },
    ):
        """
        Initialize the mixture dataset.
        """
        datasets: list[LeRobotSingleDataset] = []
        dataset_sampling_weights: list[float] = []
        for dataset, weight in data_mixture:
            datasets.append(dataset)
            dataset_sampling_weights.append(weight)
        self.datasets = datasets
        self.balance_dataset_weights = balance_dataset_weights
        self.balance_trajectory_weights = balance_trajectory_weights
        self.seed = seed
        self.mode = mode

        # 1. Dataset lengths
        self._dataset_lengths = np.array([len(dataset) for dataset in self.datasets])

        # 2. Dataset sampling weights
        self._dataset_sampling_weights = np.array(dataset_sampling_weights, dtype=np.float64)
        if self.balance_dataset_weights:
            self._dataset_sampling_weights *= self._dataset_lengths
        self._dataset_sampling_weights /= self._dataset_sampling_weights.sum()

        # 3. Trajectory sampling weights
        self._trajectory_sampling_weights: list[np.ndarray] = []
        for dataset in self.datasets:
            trajectory_sampling_weights = np.ones(len(dataset.trajectory_lengths), dtype=np.float64)
            if self.balance_trajectory_weights:
                trajectory_sampling_weights *= dataset.trajectory_lengths
            trajectory_sampling_weights /= trajectory_sampling_weights.sum()
            self._trajectory_sampling_weights.append(trajectory_sampling_weights)

        # 4. Primary dataset indices
        self._primary_dataset_indices = np.array(dataset_sampling_weights) == 1.0
        if not np.any(self._primary_dataset_indices):
            raise ValueError(
                "No primary dataset found, please at least set one dataset's weight to 1.0"
            )

        # 预先存储每个数据集的所有 step 索引，用于构建打乱队列
        self._dataset_all_samples: list[list[tuple[int, int]]] = []
        for dataset in self.datasets:
            samples = []
            for traj_idx, traj_id in enumerate(dataset.trajectory_ids):
                traj_len = dataset.trajectory_lengths[traj_idx]
                for step_idx in range(traj_len):
                    samples.append((traj_id, step_idx))
            self._dataset_all_samples.append(samples)

        self.common_state_action_dims_by_tag = self._compute_common_state_action_dims()
        for dataset in self.datasets:
            dataset.align_state_action_dims(
                self.common_state_action_dims_by_tag[dataset.tag]
            )

        self.update_metadata(metadata_config)

        # 用于保存当前 epoch 事先映射好的样本序列
        self.epoch_mapping: list[tuple[int, int, int]] = []
        
        # 初始化第 0 个 Epoch 的映射
        self.set_epoch(0)

    def set_epoch(self, epoch: int):
        """Set the epoch for the dataset and pre-generate the mapping for the entire epoch.

        Args:
            epoch (int): The epoch to set.
        """
        self.epoch = epoch
        total_epoch_steps = len(self)

        # 针对 train 和 test/val 模式采用不同的 RNG Seed
        epoch_seed = self.seed + epoch if self.mode == "train" else self.seed
        rng = np.random.default_rng(epoch_seed)

        # 为每个子数据集初始化打乱后的队列表（存放 idx 指针）
        queues: list[np.ndarray] = []
        pointers: list[int] = []

        for samples in self._dataset_all_samples:
            shuffled_indices = rng.permutation(len(samples))
            queues.append(shuffled_indices)
            pointers.append(0)

        # 事先排布整个 Epoch 的采样映射表
        # 根据数据集权重按概率抽取 dataset_idx，然后从对应的子队列中 pop 头部数据
        epoch_mapping = []
        num_datasets = len(self.datasets)

        # 随机抽取每个 Step 所属的 Dataset
        sampled_dataset_indices = rng.choice(
            num_datasets, 
            size=total_epoch_steps, 
            p=self.dataset_sampling_weights
        )

        for dataset_index in sampled_dataset_indices:
            ptr = pointers[dataset_index]
            queue = queues[dataset_index]

            # 当某个子数据集队列用尽时，重新打乱并重置指针
            if ptr >= len(queue):
                queue = rng.permutation(len(self._dataset_all_samples[dataset_index]))
                queues[dataset_index] = queue
                ptr = 0

            # 获取队列顶部的真实 (trajectory_id, base_index)
            sample_idx = queue[ptr]
            pointers[dataset_index] = ptr + 1

            trajectory_id, base_index = self._dataset_all_samples[dataset_index][sample_idx]
            epoch_mapping.append((dataset_index, trajectory_id, base_index))

        self.epoch_mapping = epoch_mapping

    def sample_step(self, index: int) -> tuple["LeRobotSingleDataset", int, int]:
        """Sample a single step using the pre-generated epoch mapping."""
        dataset_index, trajectory_id, base_index = self.epoch_mapping[index]
        return self.datasets[dataset_index], trajectory_id, base_index

    def __getitem__(self, index: int) -> dict:
        """Get the data for a single step.

        Args:
            index (int): The index of the step to get.

        Returns:
            dict: The transformed step data.
        """
        dataset, trajectory_name, step = self.sample_step(index)
        return dataset.transforms(dataset.get_step_data(trajectory_name, step))

    def __len__(self) -> int:
        """Get the length of a single epoch in the mixture."""
        return int(
            (self.dataset_lengths / self.dataset_sampling_weights)[
                self.primary_dataset_indices
            ].max()
        )

    # ------------------ 以下为原有未改动的方法 ------------------

    def _compute_common_state_action_dims(self) -> dict[str, dict[str, dict[str, int]]]:
        datasets_by_tag: dict[str, list[LeRobotSingleDataset]] = defaultdict(list)
        for dataset in self.datasets:
            datasets_by_tag[dataset.tag].append(dataset)

        common_dims_by_tag: dict[str, dict[str, dict[str, int]]] = {}
        for tag, datasets in datasets_by_tag.items():
            common_dims: dict[str, dict[str, int]] = {"state": {}, "action": {}}
            for modality in ("state", "action"):
                reference_configs = getattr(datasets[0].metadata.modalities, modality)
                reference_keys = set(reference_configs.keys())

                for dataset in datasets[1:]:
                    dataset_configs = getattr(dataset.metadata.modalities, modality)
                    dataset_keys = set(dataset_configs.keys())
                    if dataset_keys != reference_keys:
                        raise ValueError(
                            f"Datasets with embodiment tag {tag!r} must have identical "
                            f"{modality} keys; got {sorted(reference_keys)} and "
                            f"{sorted(dataset_keys)} from dataset {dataset.dataset_name}"
                        )

                for key in sorted(reference_keys):
                    configs = [
                        getattr(dataset.metadata.modalities, modality)[key]
                        for dataset in datasets
                    ]
                    shapes = [config.shape for config in configs]
                    if any(len(shape) != 1 for shape in shapes):
                        raise ValueError(
                            f"Automatic dimension alignment only supports 1D fields, "
                            f"got {modality}.{key} shapes {shapes}"
                        )

                    reference_semantics = (
                        configs[0].absolute,
                        configs[0].rotation_type,
                        configs[0].continuous,
                    )
                    for dataset, config in zip(datasets[1:], configs[1:]):
                        semantics = (config.absolute, config.rotation_type, config.continuous)
                        if semantics != reference_semantics:
                            raise ValueError(
                                f"Cannot align semantically different field {modality}.{key}: "
                                f"dataset {dataset.dataset_name} has {semantics}, expected "
                                f"{reference_semantics}"
                            )

                    common_dims[modality][key] = min(int(shape[0]) for shape in shapes)

            common_dims_by_tag[tag] = common_dims

        return common_dims_by_tag

    @property
    def dataset_lengths(self) -> np.ndarray:
        return self._dataset_lengths

    @property
    def dataset_sampling_weights(self) -> np.ndarray:
        return self._dataset_sampling_weights

    @property
    def trajectory_sampling_weights(self) -> list[np.ndarray]:
        return self._trajectory_sampling_weights

    @property
    def primary_dataset_indices(self) -> np.ndarray:
        return self._primary_dataset_indices

    def __str__(self) -> str:
        dataset_descriptions = []
        for dataset, weight in zip(self.datasets, self.dataset_sampling_weights):
            dataset_description = {
                "Dataset": str(dataset),
                "Sampling weight": float(weight),
            }
            dataset_descriptions.append(dataset_description)
        return json.dumps({"Mixture dataset": dataset_descriptions}, indent=2)

    @staticmethod
    def compute_overall_statistics(
        per_task_stats: list[dict[str, dict[str, list[float] | np.ndarray]]],
        dataset_sampling_weights: list[float] | np.ndarray,
        percentile_mixing_method: str = "weighted_average",
    ) -> dict[str, dict[str, list[float]]]:
        dataset_sampling_weights = np.array(dataset_sampling_weights)
        normalized_weights = dataset_sampling_weights / dataset_sampling_weights.sum()

        overall_stats: dict[str, dict[str, list[float]]] = {}
        modality_keys = per_task_stats[0].keys()

        for modality in modality_keys:
            num_dims = len(per_task_stats[0][modality]["mean"])

            for task_idx, task_stats in enumerate(per_task_stats):
                if modality not in task_stats:
                    raise ValueError(
                        f"Missing statistics for {modality} in dataset index {task_idx}"
                    )
                actual_dims = len(task_stats[modality]["mean"])
                if actual_dims != num_dims:
                    raise ValueError(
                        f"Inconsistent statistics dimension for {modality}: expected "
                        f"{num_dims}, got {actual_dims} in dataset index {task_idx}"
                    )

            weighted_means = np.zeros(num_dims)
            weighted_squares = np.zeros(num_dims)

            min_list = []
            max_list = []
            q01_list = []
            q99_list = []

            for task_idx, task_stats in enumerate(per_task_stats):
                w_i = normalized_weights[task_idx]
                stats = task_stats[modality]
                means = np.array(stats["mean"])
                stds = np.array(stats["std"])

                weighted_means += w_i * means
                weighted_squares += w_i * (stds**2 + means**2)

                min_list.append(stats["min"])
                max_list.append(stats["max"])
                q01_list.append(stats["q01"])
                q99_list.append(stats["q99"])

            overall_mean = weighted_means.tolist()
            overall_variance = weighted_squares - weighted_means**2
            overall_std = np.sqrt(overall_variance).tolist()

            overall_min = np.min(np.array(min_list), axis=0).tolist()
            overall_max = np.max(np.array(max_list), axis=0).tolist()

            q01_array = np.array(q01_list)
            q99_array = np.array(q99_list)
            if percentile_mixing_method == "weighted_average":
                weighted_q01 = np.average(q01_array, axis=0, weights=normalized_weights).tolist()
                weighted_q99 = np.average(q99_array, axis=0, weights=normalized_weights).tolist()
            elif percentile_mixing_method == "min_max":
                weighted_q01 = np.min(q01_array, axis=0).tolist()
                weighted_q99 = np.max(q99_array, axis=0).tolist()
            else:
                raise ValueError(f"Invalid percentile mixing method: {percentile_mixing_method}")

            overall_stats[modality] = {
                "min": overall_min,
                "max": overall_max,
                "mean": overall_mean,
                "std": overall_std,
                "q01": weighted_q01,
                "q99": weighted_q99,
            }

        return overall_stats

    @staticmethod
    def merge_metadata(
        metadatas: list["DatasetMetadata"],
        dataset_sampling_weights: list[float],
        percentile_mixing_method: str,
    ) -> "DatasetMetadata":
        metadata_dicts = [metadata.model_dump(mode="json") for metadata in metadatas]
        merged_metadata = {}

        assert all(
            metadata.embodiment_tag == metadatas[0].embodiment_tag for metadata in metadatas
        ), "All metadata must have the same embodiment tag"
        merged_metadata["embodiment_tag"] = metadatas[0].embodiment_tag

        dataset_statistics = {}
        dataset_statistics["state"] = LeRobotMixtureDataset.compute_overall_statistics(
            per_task_stats=[m["statistics"]["state"] for m in metadata_dicts],
            dataset_sampling_weights=dataset_sampling_weights,
            percentile_mixing_method=percentile_mixing_method,
        )
        dataset_statistics["action"] = LeRobotMixtureDataset.compute_overall_statistics(
            per_task_stats=[m["statistics"]["action"] for m in metadata_dicts],
            dataset_sampling_weights=dataset_sampling_weights,
            percentile_mixing_method=percentile_mixing_method,
        )
        merged_metadata["statistics"] = dataset_statistics

        modality_configs = defaultdict(set)
        for metadata in metadata_dicts:
            for modality, configs in metadata["modalities"].items():
                modality_configs[modality].add(json.dumps(configs))
        merged_metadata["modalities"] = {}
        for modality, configs in modality_configs.items():
            assert (
                len(configs) == 1
            ), f"Multiple modality configs for modality {modality}: {list(configs)}"
            merged_metadata["modalities"][modality] = json.loads(configs.pop())

        return DatasetMetadata.model_validate(merged_metadata)

    def update_metadata(self, metadata_config: dict) -> None:
        self.tag = EmbodimentTag.NEW_EMBODIMENT.value
        self.merged_metadata: dict[str, DatasetMetadata] = {}
        all_metadatas: dict[str, list[DatasetMetadata]] = {}
        for dataset in self.datasets:
            if dataset.tag not in all_metadatas:
                all_metadatas[dataset.tag] = []
            all_metadatas[dataset.tag].append(dataset.metadata)
        for tag, metadatas in all_metadatas.items():
            self.merged_metadata[tag] = self.merge_metadata(
                metadatas=metadatas,
                dataset_sampling_weights=self.dataset_sampling_weights.tolist(),
                percentile_mixing_method=metadata_config["percentile_mixing_method"],
            )
        for dataset in self.datasets:
            dataset.set_transforms_metadata(self.merged_metadata[dataset.tag])
