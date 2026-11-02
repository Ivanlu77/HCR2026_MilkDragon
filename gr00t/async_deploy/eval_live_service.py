#!/usr/bin/env python3
"""Open-loop action evaluation using live Eagle features over ZeroMQ.

At each operating tick, the action head consumes the feature returned by the
previous Eagle refresh. The current tick's images and instruction are then
sent to Eagle; that response is held until the following operating tick.
No Eagle features or masks are written to dataset/labels.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers.feature_extraction_utils import BatchFeature

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

from gr00t.data.dataset import LeRobotSingleDataset
from gr00t.data.embodiment_tags import EMBODIMENT_TAG_MAPPING
from gr00t.data.schema import DatasetMetadata
from gr00t.data.transform.base import ComposedModalityTransform
from gr00t.experiment.data_config import build_data_config, _resolve_valid_index
from gr00t.utils.eval import plot_trajectory

from eval_policy_cached_latents import _load_action_head
from process_dataset import EagleClient, LeRobotVideoReader


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _latency_summary(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {"mean_ms": float(arr.mean()), "median_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95))}


def _predict_action(head, state_transform, action_transform, valid_index,
                    full_action_dim, embodiment_id, device, observation,
                    features: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
    feature = torch.as_tensor(features, dtype=torch.bfloat16, device=device).unsqueeze(0)
    attention_mask = torch.as_tensor(mask, dtype=torch.long, device=device).unsqueeze(0)
    state_keys = state_transform.transforms[0].apply_to
    state_data = {key: np.asarray(observation[key]) for key in state_keys}
    normalized_state = state_transform(state_data)["state"]
    if valid_index is not None:
        normalized_state = normalized_state[..., valid_index]
    head_dtype = next(head.parameters()).dtype
    head_input = BatchFeature(data={
        "state": normalized_state.unsqueeze(0).to(device=device, dtype=head_dtype),
        "embodiment_id": torch.tensor([embodiment_id], dtype=torch.long, device=device),
    })
    with torch.inference_mode():
        pred = head.get_action(
            BatchFeature(data={"backbone_features": feature,
                               "backbone_attention_mask": attention_mask}),
            dino_feature=None, action_input=head_input,
        )["action_pred"].float().cpu()
    if valid_index is not None:
        expanded = pred.new_zeros((*pred.shape[:-1], full_action_dim))
        expanded[..., valid_index] = pred
        pred = expanded
    unnormalized = action_transform.unapply({"action": pred})
    return {key: value.squeeze(0).numpy() if isinstance(value, torch.Tensor)
            else np.asarray(value).squeeze(0)
            for key, value in unnormalized.items() if key.startswith("action.")}


def _collect_action(observation: dict, keys: list[str], index: int) -> np.ndarray:
    return np.concatenate([np.atleast_1d(np.asarray(observation[f"action.{key}"])[index])
                           for key in keys], axis=0)


def _collect_state(observation: dict, keys: list[str]) -> np.ndarray:
    return np.concatenate([np.atleast_1d(np.asarray(observation[f"state.{key}"])[0])
                           for key in keys], axis=0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", default="/workspace/checkpoint/ckpt_1029")
    p.add_argument("--dataset-path", default="/workspace/datasets/Lerobot_1028_12_dim")
    p.add_argument("--data-config-yaml", default="data_config.yaml")
    p.add_argument("--endpoint", default="tcp://127.0.0.1:5560")
    p.add_argument("--timeout-ms", type=int, default=120000)
    p.add_argument("--api-token", default=None)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--trajs", type=int, default=1)
    p.add_argument("--start-traj", type=int, default=10)
    p.add_argument("--operating-frequency-hz", type=float, default=5.0)
    p.add_argument("--action-horizon", type=int, default=None)
    p.add_argument("--video-delta-indices", default="0")
    p.add_argument("--image-height", type=int, default=224)
    p.add_argument("--image-width", type=int, default=224)
    p.add_argument("--modality-keys", default="joints")
    p.add_argument("--eval-valid-names", default="arm")
    p.add_argument("--embodiment-tag", default="new_embodiment")
    p.add_argument("--denoising-steps", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--plot", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--save-plot-path", default="async_deploy/live_action_eval.png")
    p.add_argument("--results-path", default="async_deploy/live_action_eval.json")
    args = p.parse_args()

    _seed_everything(args.seed)
    dataset_path = Path(args.dataset_path).expanduser().resolve()
    checkpoint = Path(args.model_path).expanduser().resolve()
    config_path = Path(args.data_config_yaml).expanduser().resolve()
    if args.operating_frequency_hz <= 0:
        raise ValueError("--operating-frequency-hz must be positive")
    offsets = [int(x.strip()) for x in args.video_delta_indices.split(",") if x.strip()]
    if not offsets or any(b <= a for a, b in zip(offsets, offsets[1:])) or offsets[-1] != 0:
        raise ValueError("Video offsets must increase strictly and end in 0 (e.g. -2,-1,0)")

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data_cfg = copy.deepcopy(cfg["data"])
    valid_names = [x.strip() for x in args.eval_valid_names.split(",") if x.strip()]
    valid_index = _resolve_valid_index(valid_names, data_cfg["robot_body_type"]) if valid_names else None
    video_keys = list(data_cfg["video_keys"])
    state_keys = [key.removeprefix("state.") for key in data_cfg["state_keys"]]
    action_keys = [key.removeprefix("action.") for key in data_cfg["action_keys"]]
    requested_keys = [key.strip().removeprefix("action.").removeprefix("state.")
                      for key in args.modality_keys.split(",") if key.strip()]
    state_keys = [key for key in state_keys if key in requested_keys]
    action_keys = [key for key in action_keys if key in requested_keys]
    if not state_keys or not action_keys:
        raise ValueError(f"Requested modality keys {requested_keys} do not match data config")
    language_keys = list(data_cfg["language_keys"])
    if len(language_keys) != 1:
        raise ValueError(f"Expected one language key in data config, found {language_keys}")
    data_cfg["transform"] = [
        item for item in data_cfg["transform"]
        if not item["name"].startswith("Video") and item["name"] != "GR00TTransform"
    ]
    data_config = build_data_config("unified_data_config", cfg=data_cfg)
    modality_configs = data_config.modality_config()

    full_transform = data_config.transform()
    full_transform.eval()
    metadata_path = checkpoint / "experiment_cfg" / "metadata.json"
    all_metadata = json.loads(metadata_path.read_text())
    metadata_dict = all_metadata.get(args.embodiment_tag)
    if metadata_dict is None:
        raise ValueError(f"No {args.embodiment_tag!r} metadata in {metadata_path}")
    full_transform.set_metadata(DatasetMetadata.model_validate(metadata_dict))
    transforms = full_transform.transforms
    state_transform = ComposedModalityTransform(
        transforms=[t for t in transforms if "state." in " ".join(getattr(t, "apply_to", []))]
        + [next(t for t in transforms if t.__class__.__name__ == "ConcatTransform")])
    action_transform = ComposedModalityTransform(
        transforms=[t for t in transforms if "action." in " ".join(getattr(t, "apply_to", []))]
        + [next(t for t in transforms if t.__class__.__name__ == "ConcatTransform")])
    state_transform.eval()
    action_transform.eval()
    concat = next(t for t in transforms if t.__class__.__name__ == "ConcatTransform")
    full_action_dim = sum(concat.action_dims[k] for k in concat.action_concat_order)
    expected_dim = len(valid_index) if valid_index is not None else full_action_dim
    state_dim = len(valid_index) if valid_index is not None else sum(
        concat.state_dims[k] for k in concat.state_concat_order)
    action_horizon = args.action_horizon or len(data_config.action_indices)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    head = _load_action_head(checkpoint, device, action_horizon, expected_dim, state_dim,
                             args.denoising_steps)

    state_action_config = {k: v for k, v in modality_configs.items() if k in ("state", "action")}
    dataset = LeRobotSingleDataset(
        dataset_path=dataset_path, modality_configs=state_action_config,
        video_backend="torchvision_av", transforms=None,
        embodiment_tag=args.embodiment_tag, randomize_async_frames=False)
    video_reader = LeRobotVideoReader(dataset_path, video_keys, language_keys[0])
    if not np.isclose(video_reader.fps, float(video_reader.info["fps"])):
        raise ValueError("Invalid dataset FPS metadata")
    interval_frames = int(round(video_reader.fps / args.operating_frequency_hz))
    if interval_frames < 1 or interval_frames > action_horizon:
        raise ValueError(f"Operating interval ({interval_frames} frames) must be within action horizon "
                         f"({action_horizon})")
    delta_indices = offsets
    image_size = [args.image_height, args.image_width]

    client = EagleClient(args.endpoint, args.timeout_ms, args.api_token)
    client.ping()
    print(f"Connected to Eagle service at {args.endpoint}; Eagle responses are consumed at the next "
          f"{interval_frames}-frame action tick.", flush=True)
    mse_values = []
    results = []
    try:
        for episode_id in range(args.start_traj, args.start_traj + args.trajs):
            trajectory_index = dataset.get_trajectory_index(episode_id)
            length = int(dataset.trajectory_lengths[trajectory_index])
            steps = min(args.steps, length)
            if steps <= 0:
                raise ValueError("--steps must be positive")
            duration = (length - 1) / video_reader.fps if length > 1 else 0.0
            operating_times = np.arange(0.0, duration + 1e-9, interval_frames / video_reader.fps)
            operating_rows = np.unique(np.clip(np.rint(operating_times * video_reader.fps).astype(np.int64),
                                               0, length - 1))
            operating_rows = operating_rows[operating_rows < steps]
            instructions = [video_reader.get_language(episode_id, i) for i in range(length)]
            change_rows = [i for i in range(1, length) if instructions[i] != instructions[i - 1]]
            refresh_rows = np.unique(np.concatenate([operating_rows, np.asarray(change_rows, dtype=np.int64)]))
            refresh_rows = refresh_rows[refresh_rows < steps]

            previous_features = previous_mask = None
            predictions, ground_truth, states, scored_rows = [], [], [], []
            service_times, action_times = [], []
            refresh_set = set(map(int, refresh_rows))
            operating_set = set(map(int, operating_rows))
            for row in sorted(refresh_set | operating_set):
                if row in operating_set and previous_features is not None:
                    observation = dataset.get_step_data(episode_id, row)
                    action_start = time.perf_counter()
                    predicted = _predict_action(
                        head, state_transform, action_transform, valid_index, full_action_dim,
                        EMBODIMENT_TAG_MAPPING[args.embodiment_tag], device, observation,
                        previous_features, previous_mask)
                    action_ms = (time.perf_counter() - action_start) * 1000.0
                    action_times.append(action_ms)
                    next_rows = operating_rows[operating_rows > row]
                    stop_row = int(next_rows[0]) if len(next_rows) else steps
                    count = min(stop_row - row, action_horizon,
                                len(np.asarray(observation[f"action.{action_keys[0]}"])))
                    if count <= 0:
                        continue
                    for offset in range(count):
                        pred_action = np.concatenate([
                            np.atleast_1d(predicted[f"action.{key}"][offset]) for key in action_keys], axis=0)
                        gt_action = _collect_action(observation, action_keys, offset)
                        state = _collect_state(observation, state_keys)
                        if valid_index is not None:
                            pred_action = pred_action[valid_index]
                            gt_action = gt_action[valid_index]
                            if len(state) == full_action_dim:
                                state = state[valid_index]
                        predictions.append(pred_action)
                        ground_truth.append(gt_action)
                        states.append(state)
                        scored_rows.append(row + offset)
                    print(f"episode {episode_id}: action tick frame={row}, scored={count} frames, "
                          f"action_head={action_ms:.2f} ms", flush=True)

                if row in refresh_set:
                    frames_by_view = [video_reader.get_video(episode_id, key, row, delta_indices)
                                      for key in video_keys]
                    request_id = f"{episode_id}:{row}"
                    previous_features, previous_mask, timing = client.encode(
                        request_id, frames_by_view, instructions[row], image_size)
                    service_times.append(float(timing["round_trip_ms"]))
                    print(f"episode {episode_id}: Eagle refresh frame={row} -> next action tick; "
                          f"service={timing['input_pipeline_and_backbone_ms']:.2f} ms, "
                          f"round_trip={timing['round_trip_ms']:.2f} ms, "
                          f"zmq_payload={timing['request_bytes'] / 1024:.1f} KiB sent, "
                          f"{timing['response_bytes'] / 1024:.1f} KiB received", flush=True)

            if not predictions:
                raise RuntimeError(f"Episode {episode_id} produced no action predictions; increase --steps")
            gt_array = np.asarray(ground_truth)
            pred_array = np.asarray(predictions)
            state_array = np.asarray(states)
            mse = float(np.mean((gt_array - pred_array) ** 2))
            print(f"Episode {episode_id}: unnormalized action MSE={mse:.8f}; "
                  f"scored {len(pred_array)} frames starting after one feature interval", flush=True)
            plot_path = Path(args.save_plot_path).expanduser()
            if args.trajs > 1:
                plot_path = plot_path.with_name(f"{plot_path.stem}_episode_{episode_id}{plot_path.suffix}")
            if args.plot:
                plot_path.parent.mkdir(parents=True, exist_ok=True)
                plot_trajectory({
                    "state_joints_across_time": state_array,
                    "gt_action_across_time": gt_array,
                    "pred_action_across_time": pred_array,
                    "modality_keys": action_keys, "traj_id": episode_id, "mse": mse,
                    "action_dim": gt_array.shape[1], "action_horizon": interval_frames,
                    "steps": len(gt_array),
                    "action_dim_labels": valid_index,
                }, str(plot_path))
            mse_values.append(mse)
            results.append({"episode_id": episode_id, "mse": mse,
                            "scored_frames": len(pred_array), "first_scored_frame": int(scored_rows[0]),
                            "last_scored_frame": int(scored_rows[-1]),
                            "operating_interval_frames": interval_frames,
                            "eagle_refreshes": len(refresh_rows),
                            "mean_service_round_trip_ms": float(np.mean(service_times)) if service_times else None,
                            "mean_action_head_ms": float(np.mean(action_times)) if action_times else None,
                            "plot": str(plot_path) if args.plot else None})
    finally:
        client.close()

    summary = {"endpoint": args.endpoint, "operating_frequency_hz": args.operating_frequency_hz,
               "operating_interval_frames": interval_frames, "episodes": results,
               "average_mse": float(np.mean(mse_values))}
    results_path = Path(args.results_path).expanduser()
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Average MSE across evaluated episodes: {summary['average_mse']:.8f}", flush=True)
    print(f"Evaluation summary saved to {results_path}", flush=True)


if __name__ == "__main__":
    main()
