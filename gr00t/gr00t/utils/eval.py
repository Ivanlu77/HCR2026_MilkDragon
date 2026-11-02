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
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from gr00t.data.dataset import LeRobotSingleDataset
from gr00t.experiment.data_config import RelativeEEActionTransform
from gr00t.model.policy import BasePolicy

# numpy print precision settings 3, dont use exponential notation
np.set_printoptions(precision=3, suppress=True)


def download_from_hg(repo_id: str, repo_type: str) -> str:
    """
    Download the model/dataset from the hugging face hub.
    return the path to the downloaded
    """
    from huggingface_hub import snapshot_download

    repo_path = snapshot_download(repo_id, repo_type=repo_type)
    return repo_path


def _iter_transforms(transform):
    if transform is None:
        return
    yield transform
    for child in getattr(transform, "transforms", []) or []:
        yield from _iter_transforms(child)


def _relative_ee_transforms_from_policy(policy: BasePolicy) -> list[RelativeEEActionTransform]:
    modality_transform = getattr(policy, "modality_transform", None)
    return [
        transform
        for transform in _iter_transforms(modality_transform)
        if isinstance(transform, RelativeEEActionTransform)
    ]


def _relative_ee_key_map(relative_transforms: list[RelativeEEActionTransform]) -> dict[str, str]:
    key_map = {}
    for transform in relative_transforms:
        source_xyz = transform.source_action_xyz_key.split(".", 1)[1]
        source_rot = transform.source_action_rot_key.split(".", 1)[1]
        target_xyz = transform.target_action_xyz_key.split(".", 1)[1]
        target_rot = transform.target_action_rot_key.split(".", 1)[1]
        key_map[source_xyz] = target_xyz
        key_map[source_rot] = target_rot
    return key_map


def _convert_absolute_ee_data_point_to_relative(
    data_point: dict,
    relative_transforms: list[RelativeEEActionTransform],
) -> dict:
    """Add GT local relative EE delta actions using RelativeEEActionTransform."""
    converted = dict(data_point)
    for transform in relative_transforms:
        converted = transform.apply(converted)
    return converted


def _relative_ee_modality_keys(
    modality_keys: list,
    action_chunk: dict,
    gt_data_point: dict,
    key_map: dict[str, str],
) -> list:
    """Use delta EE keys for MSE when both prediction and GT contain them."""
    relative_keys = [key_map.get(key, key) for key in modality_keys]
    if all(f"action.{key}" in action_chunk and f"action.{key}" in gt_data_point for key in relative_keys):
        return relative_keys
    return modality_keys


def _clamp_eval_steps(dataset: LeRobotSingleDataset, traj_id: int, steps: int) -> int:
    trajectory_index = dataset.get_trajectory_index(traj_id)
    trajectory_length = int(dataset.trajectory_lengths[trajectory_index])
    eval_steps = min(int(steps), trajectory_length)
    if eval_steps < steps:
        print(
            f"Requested steps={steps} exceeds trajectory {traj_id} length={trajectory_length}; "
            f"using steps={eval_steps}."
        )
    if eval_steps <= 0:
        raise ValueError(f"Trajectory {traj_id} has no valid steps for evaluation.")
    return eval_steps


def _filter_eval_dimensions(
    gt_action_across_time: np.ndarray,
    pred_action_across_time: np.ndarray,
    state_joints_across_time: np.ndarray,
    eval_valid_index: list[int] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int] | None]:
    action_dim = gt_action_across_time.shape[1]
    if eval_valid_index is None:
        return gt_action_across_time, pred_action_across_time, state_joints_across_time, None

    gt_action_across_time = gt_action_across_time[:, eval_valid_index]
    pred_action_across_time = pred_action_across_time[:, eval_valid_index]
    if state_joints_across_time.shape == (gt_action_across_time.shape[0], action_dim):
        state_joints_across_time = state_joints_across_time[:, eval_valid_index]
    print(f"Evaluating and plotting action dimensions: {eval_valid_index}")
    return gt_action_across_time, pred_action_across_time, state_joints_across_time, eval_valid_index


def calc_mse_for_single_trajectory(
    policy: BasePolicy,
    dataset: LeRobotSingleDataset,
    traj_id: int,
    modality_keys: list,
    steps=300,
    action_horizon=16,
    relative_eef_flag = False,
    eval_valid_index=None,
    plot=False,
    plot_state=False,
    save_plot_path=None,
):
    state_joints_across_time = []
    gt_action_across_time = []
    pred_action_across_time = []
    relative_transforms = _relative_ee_transforms_from_policy(policy) if relative_eef_flag else []
    relative_key_map = _relative_ee_key_map(relative_transforms) if relative_eef_flag else {}
    if relative_eef_flag and not relative_transforms:
        print("relative_eef_flag=True, but no RelativeEEActionTransform was found in policy transforms.")
    
    steps = _clamp_eval_steps(dataset, traj_id, steps)
    for step_count in range(steps):
        data_point = None
        if plot_state:
            data_point = dataset.get_step_data(traj_id, step_count)
            concat_state = np.concatenate(
                [data_point[f"state.{key}"][0] for key in modality_keys], axis=0
            )
            state_joints_across_time.append(concat_state)

        if step_count % action_horizon == 0:
            if data_point is None:
                data_point = dataset.get_step_data(traj_id, step_count)

            print("inferencing at step: ", step_count)
            action_chunk = policy.get_action(data_point)
            if relative_eef_flag:
                gt_data_point = _convert_absolute_ee_data_point_to_relative(
                    data_point, relative_transforms
                )
                eval_modality_keys = _relative_ee_modality_keys(
                    modality_keys, action_chunk, gt_data_point, relative_key_map
                )
            else:
                gt_data_point = data_point
                eval_modality_keys = modality_keys
            for j in range(action_horizon):
                # NOTE: concat_pred_action = action[f"action.{modality_keys[0]}"][j]
                # the np.atleast_1d is to ensure the action is a 1D array, handle where single value is returned
                concat_pred_action = np.concatenate(
                    [np.atleast_1d(action_chunk[f"action.{key}"][j]) for key in eval_modality_keys],
                    axis=0,
                )
                pred_action_across_time.append(concat_pred_action)
                concat_gt_action = np.concatenate(
                    [gt_data_point[f"action.{key}"][j] for key in eval_modality_keys], axis=0
                )
                gt_action_across_time.append(concat_gt_action)

    # plot the joints
    state_joints_across_time = np.array(state_joints_across_time)[:steps]
    gt_action_across_time = np.array(gt_action_across_time)[:steps]
    pred_action_across_time = np.array(pred_action_across_time)[:steps]
    assert gt_action_across_time.shape == pred_action_across_time.shape

    (
        gt_action_across_time,
        pred_action_across_time,
        state_joints_across_time,
        eval_valid_index,
    ) = _filter_eval_dimensions(
        gt_action_across_time,
        pred_action_across_time,
        state_joints_across_time,
        eval_valid_index,
    )

    # calc MSE across time
    mse = np.mean((gt_action_across_time - pred_action_across_time) ** 2)
    print("Unnormalized Action MSE across single traj:", mse)

    print("state_joints vs time", state_joints_across_time.shape)
    print("gt_action_joints vs time", gt_action_across_time.shape)
    print("pred_action_joints vs time", pred_action_across_time.shape)

    # raise error when pred action has NaN
    if np.isnan(pred_action_across_time).any():
        raise ValueError("Pred action has NaN")

    # num_of_joints = state_joints_across_time.shape[1]
    action_dim = gt_action_across_time.shape[1]

    if plot or save_plot_path is not None:
        info = {
            "state_joints_across_time": state_joints_across_time,
            "gt_action_across_time": gt_action_across_time,
            "pred_action_across_time": pred_action_across_time,
            "modality_keys": eval_modality_keys if "eval_modality_keys" in locals() else modality_keys,
            "traj_id": traj_id,
            "mse": mse,
            "action_dim": action_dim,
            "action_horizon": action_horizon,
            "steps": steps,
            "action_dim_labels": eval_valid_index,
        }
        plot_trajectory(info, save_plot_path)

    return mse

def calc_mse_for_single_trajectory_rtc(
    policy: BasePolicy,
    dataset: LeRobotSingleDataset,
    traj_id: int,
    modality_keys: list,
    steps=300,
    action_horizon=16,
    relative_eef_flag = False,
    eval_valid_index=None,
    rtc_type = 'simplertc', 
    execution_horizon=10,
    inference_delay=0,
    prefix_attention_schedule="EXP",
    max_guidance_weight=10.0,
    get_actions_threshold=None,
    plot=False,
    plot_state=False,
    save_plot_path=None,
):
    """
    RTC version of trajectory MSE evaluation.

    Compared with the original chunked evaluation:
    - maintains an action queue of future actions
    - triggers replanning when queue length <= get_actions_threshold
    - passes current leftover actions into policy.get_action(...) as prev_chunk_left_over
    - only consumes one action per environment step
    """

    import numpy as np

    state_joints_across_time = []
    gt_action_across_time = []
    pred_action_across_time = []

    # Simulated future action queue; each element is a concatenated action vector
    action_queue = []
    eval_modality_keys = modality_keys
    relative_transforms = _relative_ee_transforms_from_policy(policy) if relative_eef_flag else []
    relative_key_map = _relative_ee_key_map(relative_transforms) if relative_eef_flag else {}
    if relative_eef_flag and not relative_transforms:
        print("relative_eef_flag=True, but no RelativeEEActionTransform was found in policy transforms.")

    # Default threshold: start replanning when remaining queue cannot safely cover
    # execution_horizon + inference_delay
    if get_actions_threshold is None:
        #get_actions_threshold = max(execution_horizon + inference_delay, 0) 
        get_actions_threshold = action_horizon - execution_horizon  ##bill change

    steps = _clamp_eval_steps(dataset, traj_id, steps)
    for step_count in range(steps):
        data_point = dataset.get_step_data(traj_id, step_count)

        # Optional state logging for plotting
        if plot_state:
            concat_state = np.concatenate(
                [data_point[f"state.{key}"][0] for key in modality_keys], axis=0
            )
            state_joints_across_time.append(concat_state)

        # ------------------------------------------------------------------
        # RTC replanning trigger:
        # if remaining future actions are too few, request a new chunk
        # ------------------------------------------------------------------
        if len(action_queue) <= get_actions_threshold:
            print("RTC inferencing at step:", step_count, "queue size:", len(action_queue))

            # Build prev_chunk_left_over in policy output format:
            # shape (1, L, A_total), where A_total is the concatenated action dim.
            prev_chunk_left_over = None
            if len(action_queue) > 0:
                #prev_chunk_left_over = np.stack(action_queue, axis=0)[None, ...]  # (1, L, A_total) ，29个自由度需要填充到32  old
                prev_chunk_left_over = action_queue_pre_normalized[:,execution_horizon:]  ###correct

            if prev_chunk_left_over is None:
                action_chunk, action_queue_pre_normalized = policy.get_action(data_point, rtc_return = True)
            else:
                action_chunk, action_queue_pre_normalized = policy.get_action_rtc(
                    data_point,
                    prev_chunk_left_over=prev_chunk_left_over,
                    rtc_type = rtc_type,
                    inference_delay=inference_delay,
                    execution_horizon=execution_horizon,
                    prefix_attention_schedule=prefix_attention_schedule,
                    max_guidance_weight=max_guidance_weight,
                    rtc_return = True
                )
            if relative_eef_flag:
                gt_data_point = _convert_absolute_ee_data_point_to_relative(
                    data_point, relative_transforms
                )
                eval_modality_keys = _relative_ee_modality_keys(
                    modality_keys, action_chunk, gt_data_point, relative_key_map
                )
            else:
                gt_data_point = data_point
                eval_modality_keys = modality_keys

            # Rebuild queue from the newly predicted chunk
            new_queue = []
            for j in range(action_horizon):
                concat_pred_action = np.concatenate(
                    [np.atleast_1d(action_chunk[f"action.{key}"][j]) for key in eval_modality_keys],
                    axis=0,
                )
                new_queue.append(concat_pred_action)
                #new_queue2.append(concat_pred_action)
            
            # IMPORTANT:
            # RTC semantics = keep continuity with old leftover, but the returned
            # chunk is the new plan we will execute from now on.
            # So we replace the queue with the new predicted chunk.
            action_queue = new_queue
            #action_queue_pre_normalized = normalized_action_chunk[:,get_actions_threshold:,:]

        # ------------------------------------------------------------------
        # Consume one action from queue as the action executed at this step
        # ------------------------------------------------------------------
        if len(action_queue) == 0:
            raise RuntimeError(
                f"RTC action queue is empty at step {step_count}. "
                f"Try increasing execution_horizon / threshold or check policy output."
            )
        #import pdb; pdb.set_trace()
        current_pred_action = action_queue.pop(0)
        
        pred_action_across_time.append(current_pred_action)

        # GT current-step action only
        if relative_eef_flag:
            gt_data_point = _convert_absolute_ee_data_point_to_relative(
                data_point, relative_transforms
            )
        else:
            gt_data_point = data_point
        concat_gt_action = np.concatenate(
            [gt_data_point[f"action.{key}"][0] for key in eval_modality_keys],
            axis=0,
        )
        gt_action_across_time.append(concat_gt_action)

    # ----------------------------------------------------------------------
    # Convert to arrays and compute MSE
    # ----------------------------------------------------------------------
    state_joints_across_time = np.array(state_joints_across_time)[:steps]
    gt_action_across_time = np.array(gt_action_across_time)[:steps]
    pred_action_across_time = np.array(pred_action_across_time)[:steps]

    assert gt_action_across_time.shape == pred_action_across_time.shape

    (
        gt_action_across_time,
        pred_action_across_time,
        state_joints_across_time,
        eval_valid_index,
    ) = _filter_eval_dimensions(
        gt_action_across_time,
        pred_action_across_time,
        state_joints_across_time,
        eval_valid_index,
    )


    mse = np.mean((gt_action_across_time - pred_action_across_time) ** 2)
    print("RTC Unnormalized Action MSE across single traj:", mse)

    print("state_joints vs time", state_joints_across_time.shape)
    print("gt_action_joints vs time", gt_action_across_time.shape)
    print("pred_action_joints vs time", pred_action_across_time.shape)

    if np.isnan(pred_action_across_time).any():
        raise ValueError("Pred action has NaN")

    action_dim = gt_action_across_time.shape[1]

    if plot or save_plot_path is not None:
        info = {
            "state_joints_across_time": state_joints_across_time,
            "gt_action_across_time": gt_action_across_time,
            "pred_action_across_time": pred_action_across_time,
            "modality_keys": eval_modality_keys,
            "traj_id": traj_id,
            "mse": mse,
            "action_dim": action_dim,
            "action_horizon": action_horizon,
            "steps": steps,
            "action_dim_labels": eval_valid_index,
        }
        plot_trajectory(info, save_plot_path)

    return mse

def plot_trajectory(
    info,
    save_plot_path=None,
):
    """Simple plot of the trajectory with state, gt action, and pred action."""

    # Use non interactive backend for matplotlib if headless
    if save_plot_path is not None:
        matplotlib.use("Agg")

    action_dim = info["action_dim"]
    state_joints_across_time = info["state_joints_across_time"]
    gt_action_across_time = info["gt_action_across_time"]
    pred_action_across_time = info["pred_action_across_time"]
    modality_keys = info["modality_keys"]
    traj_id = info["traj_id"]
    mse = info["mse"]
    action_horizon = info["action_horizon"]
    steps = info["steps"]
    action_dim_labels = info.get("action_dim_labels") or list(range(action_dim))

    # Adjust figure size and spacing to accommodate titles
    fig, axes = plt.subplots(nrows=action_dim, ncols=1, figsize=(10, 4 * action_dim + 2))

    # Leave plenty of space at the top for titles
    plt.subplots_adjust(top=0.92, left=0.1, right=0.96, hspace=0.4)

    print("Creating visualization...")

    # Combine all modality keys into a single string
    # add new line if total length is more than 60 chars
    modality_string = ""
    for key in modality_keys:
        modality_string += key + "\n " if len(modality_string) > 40 else key + ", "
    title_text = f"Trajectory Analysis - ID: {traj_id}\nModalities: {modality_string[:-2]}\nUnnormalized MSE: {mse:.6f}"

    fig.suptitle(title_text, fontsize=14, fontweight="bold", color="#2E86AB", y=0.95)

    # Loop through each action dim
    for i, ax in enumerate(axes):
        # The dimensions of state_joints and action are the same only when the robot uses actions directly as joint commands.
        # Therefore, do not plot them if this is not the case.
        if state_joints_across_time.shape == gt_action_across_time.shape:
            ax.plot(state_joints_across_time[:, i], label="state joints", alpha=0.7)
        ax.plot(gt_action_across_time[:, i], label="gt action", linewidth=2)
        ax.plot(pred_action_across_time[:, i], label="pred action", linewidth=2)

        # put a dot every ACTION_HORIZON
        for j in range(0, steps, action_horizon):
            if j == 0:
                ax.plot(j, gt_action_across_time[j, i], "ro", label="inference point", markersize=6)
            else:
                ax.plot(j, gt_action_across_time[j, i], "ro", markersize=4)

        ax.set_title(f"Action Dimension {action_dim_labels[i]}", fontsize=12, fontweight="bold", pad=10)
        ax.legend(loc="upper right", framealpha=0.9)
        ax.grid(True, alpha=0.3)

        # Set better axis labels
        ax.set_xlabel("Time Step", fontsize=10)
        ax.set_ylabel("Value", fontsize=10)

    if save_plot_path:
        print("saving plot to", save_plot_path)
        plt.savefig(save_plot_path, dpi=300, bbox_inches="tight")
    else:
        plt.show()
