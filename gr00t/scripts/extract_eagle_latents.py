#!/usr/bin/env python3
"""Extract GR00T Eagle backbone features from LeRobot videos asynchronously.

The output stores the exact ``backbone_features`` and
``backbone_attention_mask`` consumed by FlowmatchingActionHead. State/action
modalities are not read. Task text is read from the dataset annotation metadata.
Edit ``VIDEO_FREQUENCY_HZ`` and ``OPERATING_FREQUENCY_HZ`` below to set the
simulated Eagle refresh and faster action-head tick rates. Video temporal indices
are offsets in source dataset frames and must match checkpoint training.

Example:
  PYTHONPATH=. python scripts/extract_eagle_latents.py \
    --checkpoint ../GR00T-N1.5-3B --dataset /path/to/lerobot_dataset \
    --video-delta-indices -2,-1,0 \
    --device cuda

For each data parquet file, this writes:
  <dataset>/labels/<chunk>/episode_xxxxxx/{backbone_features.npy,
      backbone_attention_mask.npy,metadata.json}

Features contain only scheduled VLM refreshes. Metadata maps each operating tick
to the latest available feature row.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from transformers.feature_extraction_utils import BatchFeature

from gr00t.data.dataset import LeRobotSingleDataset, ModalityConfig
from gr00t.model.backbone.eagle_backbone import EagleBackbone
from gr00t.model.transforms import build_eagle_processor

# Asynchronous simulation macros. VIDEO_FREQUENCY_HZ is the source dataset
# frame rate. Eagle runs at OPERATING_FREQUENCY_HZ and its output is held across
# source frames until the next Eagle refresh.
VIDEO_FREQUENCY_HZ = 30.0
OPERATING_FREQUENCY_HZ = 5.0


def _load_backbone(checkpoint: Path, device: torch.device, dtype: torch.dtype):
    """Instantiate Eagle and load only ``backbone.*`` tensors from the checkpoint."""
    config_path = checkpoint / "config.json"
    index_path = checkpoint / "model.safetensors.index.json"
    if not config_path.is_file() or not index_path.is_file():
        raise FileNotFoundError(
            f"Expected a GR00T checkpoint with {config_path.name} and "
            f"{index_path.name}: {checkpoint}"
        )
    config = json.loads(config_path.read_text())
    backbone_cfg = config.get("backbone_cfg")
    if not isinstance(backbone_cfg, dict):
        raise ValueError(f"No backbone_cfg found in {config_path}")

    # EagleBackbone constructs the architecture only; checkpoint weights below
    # are filtered to its namespace, so action-head tensors are never loaded.
    backbone = EagleBackbone(**backbone_cfg)
    weight_map = json.loads(index_path.read_text())["weight_map"]
    shard_names = sorted({
        shard for name, shard in weight_map.items() if name.startswith("backbone.")
    })
    if not shard_names:
        raise ValueError(f"No backbone.* weights listed in {index_path}")

    state: dict[str, torch.Tensor] = {}
    for shard_name in shard_names:
        shard_path = checkpoint / shard_name
        if not shard_path.is_file():
            raise FileNotFoundError(shard_path)
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                if key.startswith("backbone."):
                    state[key.removeprefix("backbone.")] = f.get_tensor(key)
    incompatible = backbone.load_state_dict(state, strict=False)
    bad_missing = [k for k in incompatible.missing_keys if not k.endswith("num_batches_tracked")]
    if bad_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            "Checkpoint/backbone architecture mismatch. "
            f"Missing={bad_missing[:12]}, unexpected={incompatible.unexpected_keys[:12]}"
        )
    backbone.eval().to(device=device, dtype=dtype)
    return backbone


def _encode_one(
    backbone: EagleBackbone,
    processor: Any,
    frames_by_view: list[np.ndarray],
    instruction: str,
    device: torch.device,
    image_size: tuple[int, int] | None = None,
    measure_timing: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, float] | None]:
    """Encode [view, temporal frame, H, W, C] data using GR00T's Eagle prompt."""
    pipeline_start = time.perf_counter() if measure_timing else None
    content = []
    # Match GR00TTransform: after [T,V,H,W,C] -> [V,T,C,H,W], it
    # flattens as (T,V), so temporal index is the outer ordering here.
    for time_index in range(len(frames_by_view[0])):
        for view_frames in frames_by_view:
            frame = view_frames[time_index]
            image = np.asarray(frame)
            if image.dtype != np.uint8:
                image = np.clip(image, 0, 255).astype(np.uint8)
            pil_image = Image.fromarray(image)
            if image_size is not None:
                width, height = image_size
                pil_image = pil_image.resize((width, height), Image.Resampling.BILINEAR)
            content.append({"type": "image", "image": pil_image})
    content.append({"type": "text", "text": instruction})
    conversation = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(
        conversation, tokenize=False, add_generation_prompt=True
    )
    image_inputs, _ = processor.process_vision_info(conversation)
    inputs = processor(
        text=[text], images=image_inputs, return_tensors="pt", padding=True
    )
    eagle_inputs = BatchFeature(data={f"eagle_{key}": value for key, value in inputs.items()})
    eagle_inputs = BatchFeature(data={
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in eagle_inputs.items()
    })
    if measure_timing and device.type == "cuda":
        torch.cuda.synchronize(device)
    backbone_start = time.perf_counter() if measure_timing else None
    with torch.inference_mode():
        result = backbone(eagle_inputs)
    if measure_timing and device.type == "cuda":
        torch.cuda.synchronize(device)
    timing = None
    if measure_timing:
        backbone_ms = (time.perf_counter() - backbone_start) * 1000.0
        pipeline_ms = (time.perf_counter() - pipeline_start) * 1000.0
        timing = {
            "backbone_ms": backbone_ms,
            "input_pipeline_and_backbone_ms": pipeline_ms,
        }
    features = result["backbone_features"][0].to(dtype=torch.float16, device="cpu").numpy()
    mask = result["backbone_attention_mask"][0].to(dtype=torch.int64, device="cpu").numpy()
    return features, mask, timing


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True, help="Complete GR00T checkpoint directory")
    p.add_argument("--dataset", type=Path, required=True, help="LeRobot v2.1 dataset root")
    p.add_argument(
        "--video-delta-indices", default="0",
        help="Comma-separated temporal offsets per view, e.g. -2,-1,0; must match training",
    )
    p.add_argument("--video-keys", default=None, help="Comma-separated video modality keys, e.g. oak_front; default is all dataset video keys")
    p.add_argument("--image-height", type=int, default=None, help="Resize input frames to this height before Eagle preprocessing")
    p.add_argument("--image-width", type=int, default=None, help="Resize input frames to this width before Eagle preprocessing")
    p.add_argument("--task-key", default=None, help="Annotation key from modality.json; auto-detected when there is one")
    p.add_argument("--video-frequency-hz", type=float, default=VIDEO_FREQUENCY_HZ, help="Source video frame rate macro override; should match dataset metadata")
    p.add_argument("--operating-frequency-hz", type=float, default=OPERATING_FREQUENCY_HZ, help="Eagle refresh and operating tick rate macro override")
    p.add_argument("--benchmark", action="store_true", help="Measure Eagle inference latency during extraction")
    p.add_argument("--benchmark-warmup", type=int, default=3, help="Initial measured-mode forwards to exclude")
    p.add_argument("--benchmark-iterations", type=int, default=20, help="Number of Eagle forwards to include in benchmark summary")
    p.add_argument("--embodiment-tag", default="new_embodiment")
    p.add_argument("--video-backend", choices=("decord", "torchvision_av", "torchcodec"), default="decord")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="bfloat16")
    p.add_argument("--overwrite", action="store_true", help="Replace existing latent directories")
    return p.parse_args()


def _latency_summary(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    mean_ms = float(array.mean())
    return {
        "mean_ms": mean_ms,
        "median_ms": float(np.percentile(array, 50)),
        "p95_ms": float(np.percentile(array, 95)),
        "throughput_hz_from_mean": 1000.0 / mean_ms,
    }


def main() -> None:
    args = _parse_args()
    checkpoint = args.checkpoint.expanduser().resolve()
    dataset_path = args.dataset.expanduser().resolve()
    device = torch.device(args.device)
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    delta_indices = [int(x.strip()) for x in args.video_delta_indices.split(",") if x.strip()]
    if not delta_indices:
        raise ValueError("--video-delta-indices must contain at least one integer")
    if any(b <= a for a, b in zip(delta_indices, delta_indices[1:])) or delta_indices[-1] != 0:
        raise ValueError("Video offsets must be strictly increasing and end in 0 (e.g. -2,-1,0)")

    modality = json.loads((dataset_path / "meta" / "modality.json").read_text())
    available_video_keys = [f"video.{key}" for key in modality.get("video", {})]
    if args.video_keys:
        selected_keys = [key.strip() for key in args.video_keys.split(",") if key.strip()]
        video_keys = [key if key.startswith("video.") else f"video.{key}" for key in selected_keys]
        missing_keys = [key for key in video_keys if key not in available_video_keys]
        if missing_keys:
            raise ValueError(f"Unknown video keys {missing_keys}; available keys: {available_video_keys}")
    else:
        video_keys = available_video_keys
    if not video_keys:
        raise ValueError(f"No video keys found in {dataset_path / 'meta' / 'modality.json'}")
    if (args.image_height is None) != (args.image_width is None):
        raise ValueError("Set both --image-height and --image-width, or neither")
    image_size = (args.image_width, args.image_height) if args.image_height is not None else None
    if image_size is not None and min(image_size) <= 0:
        raise ValueError("Image resize dimensions must be positive")
    annotation_keys = [f"annotation.{key}" for key in modality.get("annotation", {})]
    if args.task_key:
        task_key = args.task_key if args.task_key.startswith("annotation.") else f"annotation.{args.task_key}"
        if task_key not in annotation_keys:
            raise ValueError(f"Task key {task_key!r} not found; available annotation keys: {annotation_keys}")
    elif len(annotation_keys) == 1:
        task_key = annotation_keys[0]
    elif not annotation_keys:
        raise ValueError("Dataset modality.json has no annotation keys; task text cannot be read")
    else:
        raise ValueError(f"Dataset has multiple annotation keys {annotation_keys}; select one with --task-key")
    if args.video_frequency_hz <= 0 or args.operating_frequency_hz <= 0:
        raise ValueError("Video and operating frequencies must be positive")
    if args.benchmark_warmup < 0 or args.benchmark_iterations < 1:
        raise ValueError("Benchmark warmup must be >= 0 and iterations must be >= 1")
    video_config = ModalityConfig(delta_indices=delta_indices, modality_keys=video_keys)
    task_config = ModalityConfig(delta_indices=[0], modality_keys=[task_key])
    dataset = LeRobotSingleDataset(
        dataset_path=dataset_path,
        modality_configs={"video": video_config, "annotation": task_config},
        embodiment_tag=args.embodiment_tag,
        video_backend=args.video_backend,
        transforms=None,
        randomize_async_frames=False,
    )

    backbone = _load_backbone(checkpoint, device, dtype)
    processor = build_eagle_processor(str(Path(__file__).resolve().parents[1] / "gr00t/model/backbone/eagle2_hg_model"))
    dataset_fps = float(dataset.lerobot_info_meta["fps"])
    if not np.isclose(args.video_frequency_hz, dataset_fps, rtol=0.01, atol=0.01):
        raise ValueError(
            f"Configured video rate ({args.video_frequency_hz} Hz) must match "
            f"dataset metadata rate ({dataset_fps} Hz)"
        )
    print(
        f"Loaded Eagle only; views={video_keys}, offsets={delta_indices}, "
        f"source video={dataset_fps:g} Hz, Eagle inference/operating="
        f"{args.operating_frequency_hz:g} Hz, device={device}, dtype={dtype}"
    )

    benchmark_backbone_ms: list[float] = []
    benchmark_pipeline_ms: list[float] = []
    for trajectory_id, trajectory_length in zip(dataset.trajectory_ids, dataset.trajectory_lengths):
        episode_id = int(trajectory_id)
        trajectory_length = int(trajectory_length)
        parquet_rel = Path(dataset.data_path_pattern.format(
            episode_chunk=dataset.get_episode_chunk(episode_id), episode_index=episode_id
        ))
        out_dir = dataset_path / "labels" / parquet_rel.parent.name / parquet_rel.stem
        if out_dir.exists():
            if args.overwrite:
                import shutil
                shutil.rmtree(out_dir)
            elif not any(out_dir.iterdir()):
                # A previous run may have created the directory and then failed
                # before writing any output (for example, while reading tasks).
                out_dir.rmdir()
            else:
                raise FileExistsError(f"{out_dir} exists; pass --overwrite to replace it")
        out_dir.mkdir(parents=True)

        # Read per-row task prompts through the dataset's task_index ->
        # meta/tasks.jsonl mapping. Task boundaries trigger an immediate refresh.
        task_instructions = []
        # get_trajectory_data returns the frame but does not populate the
        # ``curr_traj_data`` cache that get_language() reads from.
        dataset.curr_traj_data = dataset.get_trajectory_data(episode_id)
        dataset.curr_traj_id = episode_id
        for frame_index in range(trajectory_length):
            task_instructions.append(dataset.get_language(episode_id, task_key, frame_index)[0])

        duration = (trajectory_length - 1) / dataset_fps if trajectory_length > 1 else 0.0
        # Eagle runs at the operating rate; source video rows are at dataset_fps.
        inference_times = np.arange(0.0, duration + 1e-9, 1.0 / args.operating_frequency_hz)
        operating_times = np.arange(0.0, duration + 1e-9, 1.0 / args.operating_frequency_hz)
        video_rows = np.unique(np.clip(np.rint(inference_times * dataset_fps).astype(np.int64), 0, trajectory_length - 1))
        # Keep duplicates: faster-than-recorded operating ticks reuse source rows.
        operating_rows = np.clip(
            np.rint(operating_times * dataset_fps).astype(np.int64), 0, trajectory_length - 1
        )
        task_change_rows = [i for i in range(1, trajectory_length) if task_instructions[i] != task_instructions[i - 1]]
        video_rows = np.unique(np.concatenate([video_rows, np.asarray(task_change_rows, dtype=np.int64)]))
        actual_inference_frequency_hz = (
            len(video_rows) / duration if duration > 0 else float(len(video_rows))
        )
        latent_index_for_operating_tick = np.searchsorted(video_rows, operating_rows, side="right") - 1
        latent_index_for_operating_tick = np.maximum(latent_index_for_operating_tick, 0)
        frame_to_latent_index = np.searchsorted(
            video_rows, np.arange(trajectory_length, dtype=np.int64), side="right"
        ) - 1
        frame_to_latent_index = np.maximum(frame_to_latent_index, 0)
        sample_interval = dataset_fps / args.operating_frequency_hz

        latent_map = mask_map = None
        video_instructions = []
        episode_benchmark_calls = 0
        episode_backbone_ms: list[float] = []
        episode_pipeline_ms: list[float] = []
        for latent_index, frame_index in enumerate(video_rows):
            frame_index = int(frame_index)
            # This GR00T snapshot's get_step_data() dispatches annotations to
            # get_data_by_modality(), which does not implement "annotation".
            # Read only video here; get_language() above handles task metadata.
            frames_by_view = [
                np.asarray(dataset.get_data_by_modality(
                    episode_id, "video", key, frame_index
                ))
                for key in video_keys
            ]
            if any(frames.ndim != 4 or frames.shape[0] != len(delta_indices) for frames in frames_by_view):
                shapes = {key: frames.shape for key, frames in zip(video_keys, frames_by_view)}
                raise ValueError(f"Unexpected video shape at episode {episode_id}, frame {frame_index}: {shapes}")
            # Dataset returns [time,H,W,C] for each camera; encoder takes [view,time,H,W,C].
            instruction = task_instructions[frame_index]
            video_instructions.append(instruction)
            should_measure = args.benchmark and episode_benchmark_calls < (
                args.benchmark_warmup + args.benchmark_iterations
            )
            latent, mask, timing = _encode_one(
                backbone, processor, frames_by_view, instruction, device,
                image_size=image_size,
                measure_timing=should_measure,
            )
            if should_measure:
                if episode_benchmark_calls >= args.benchmark_warmup:
                    episode_backbone_ms.append(timing["backbone_ms"])
                    episode_pipeline_ms.append(timing["input_pipeline_and_backbone_ms"])
                    benchmark_backbone_ms.append(timing["backbone_ms"])
                    benchmark_pipeline_ms.append(timing["input_pipeline_and_backbone_ms"])
                episode_benchmark_calls += 1
            if latent_map is None:
                latent_map = np.lib.format.open_memmap(
                    out_dir / "backbone_features.npy", mode="w+", dtype=np.float16,
                    shape=(len(video_rows), *latent.shape),
                )
                mask_map = np.lib.format.open_memmap(
                    out_dir / "backbone_attention_mask.npy", mode="w+", dtype=np.int64,
                    shape=(len(video_rows), *mask.shape),
                )
            elif latent.shape != latent_map.shape[1:] or mask.shape != mask_map.shape[1:]:
                raise ValueError("Eagle token shape changed within an episode; cannot align latent rows")
            latent_map[latent_index] = latent
            mask_map[latent_index] = mask
            if (latent_index + 1) % 50 == 0 or latent_index + 1 == len(video_rows):
                print(f"episode {episode_id}: VLM refresh {latent_index + 1}/{len(video_rows)}", flush=True)
        if latent_map is not None:
            latent_map.flush()
            mask_map.flush()
        episode_benchmark = None
        if args.benchmark and episode_backbone_ms:
            episode_benchmark = {
                "measured_forwards": len(episode_backbone_ms),
                "backbone_forward": _latency_summary(episode_backbone_ms),
                "input_pipeline_plus_backbone": _latency_summary(episode_pipeline_ms),
            }
        metadata = {
            "format": "gr00t_eagle_backbone_features_v1",
            "checkpoint": str(checkpoint),
            "dataset_episode": episode_id,
            "source_data_file": parquet_rel.as_posix(),
            "task_key": task_key,
            "video_frequency_hz": dataset_fps,
            "configured_eagle_inference_frequency_hz": args.operating_frequency_hz,
            "actual_eagle_inference_count": int(len(video_rows)),
            "scheduled_eagle_inference_frequency_hz": actual_inference_frequency_hz,
            "operating_frequency_hz": args.operating_frequency_hz,
            "dataset_video_frequency_hz": dataset_fps,
            "sample_interval_frames": sample_interval,
            "frame_to_latent_indices": frame_to_latent_index.tolist(),
            "frame_to_latent_rule": (
                "For source/action frame k, use backbone_features[frame_to_latent_indices[k]]. "
                "With integer interval S, frames S*i through S*(i+1)-1 reuse VLM output i; "
                "a task boundary can trigger an earlier refresh, represented in the index map."
            ),
            "latent_source_frame_indices": video_rows.tolist(),
            "latent_instructions": video_instructions,
            "operating_source_frame_indices": operating_rows.tolist(),
            "operating_to_latent_indices": latent_index_for_operating_tick.tolist(),
            "operating_instructions": [task_instructions[i] for i in operating_rows],
            "video_keys": video_keys,
            "image_size": list(image_size[::-1]) if image_size is not None else None,
            "video_delta_indices": delta_indices,
            "features_file": "backbone_features.npy",
            "attention_mask_file": "backbone_attention_mask.npy",
            "features_layout": "[VLM refresh, token, embedding_dim]",
            "features_dtype": "float16",
            "attention_mask_dtype": "int64",
            "embedding_dim": int(latent_map.shape[-1]) if latent_map is not None else None,
            "token_count": int(latent_map.shape[-2]) if latent_map is not None else None,
            "benchmark": episode_benchmark,
        }
        (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(
            f"episode {episode_id}: Eagle forward calls={len(video_rows)} "
            f"scheduled over {duration:.2f}s ({actual_inference_frequency_hz:.2f} Hz; "
            f"nominal {args.operating_frequency_hz:g} Hz, "
            f"sample interval {sample_interval:g} video frames)",
            flush=True,
        )
        if args.benchmark:
            if episode_benchmark is None:
                print(
                    f"episode {episode_id} benchmark skipped: no measured forwards after warmup",
                    flush=True,
                )
            else:
                print(
                    f"episode {episode_id} inference speed: "
                    f"backbone mean={episode_benchmark['backbone_forward']['mean_ms']:.2f} ms "
                    f"({episode_benchmark['backbone_forward']['throughput_hz_from_mean']:.2f} Hz), "
                    f"p95={episode_benchmark['backbone_forward']['p95_ms']:.2f} ms; "
                    f"input+backbone mean="
                    f"{episode_benchmark['input_pipeline_plus_backbone']['mean_ms']:.2f} ms "
                    f"({episode_benchmark['input_pipeline_plus_backbone']['throughput_hz_from_mean']:.2f} Hz)",
                    flush=True,
                )
    if args.benchmark:
        if not benchmark_backbone_ms:
            print("Benchmark skipped: dataset had no refreshes after warmup")
        else:
            benchmark_result = {
                "device": str(device),
                "dtype": args.dtype,
                "warmup_forwards_excluded": args.benchmark_warmup,
                "measured_forwards": len(benchmark_backbone_ms),
                "video_keys": video_keys,
                "video_delta_indices": delta_indices,
                "backbone_forward": _latency_summary(benchmark_backbone_ms),
                "input_pipeline_plus_backbone": _latency_summary(benchmark_pipeline_ms),
                "source_video_frequency_hz": dataset_fps,
                "configured_eagle_inference_frequency_hz": args.operating_frequency_hz,
                "configured_operating_frequency_hz": args.operating_frequency_hz,
            }
            benchmark_path = dataset_path / "labels" / "benchmark.json"
            benchmark_path.parent.mkdir(parents=True, exist_ok=True)
            benchmark_path.write_text(json.dumps(benchmark_result, indent=2) + "\n")
            print(json.dumps(benchmark_result, indent=2))
            print(f"Benchmark saved to {benchmark_path}")
    print(f"Saved per-episode latents under {dataset_path / 'labels'}")


if __name__ == "__main__":
    main()
