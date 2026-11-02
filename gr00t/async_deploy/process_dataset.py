#!/usr/bin/env python3
"""Stream LeRobot frames to the resident Eagle service and write latent labels."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import msgpack
import numpy as np
import pandas as pd
import zmq
import torchvision

# Avoid Albumentations' optional startup network version check in offline runs.
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")



class LeRobotVideoReader:
    """Small standalone reader for the LeRobot v2.1 fields used by this job."""

    def __init__(self, dataset_path: Path, video_keys: list[str], task_key: str):
        self.dataset_path = dataset_path
        self.info = json.loads((dataset_path / "meta" / "info.json").read_text())
        self.modality = json.loads((dataset_path / "meta" / "modality.json").read_text())
        self.data_path_pattern = self.info["data_path"]
        self.video_path_pattern = self.info["video_path"]
        self.chunk_size = int(self.info["chunks_size"])
        self.fps = float(self.info["fps"])
        self.video_keys = video_keys
        self.task_key = task_key.removeprefix("annotation.")
        self.video_original_keys = {
            key.removeprefix("video."): self.modality["video"][key.removeprefix("video.")].get("original_key")
            or key.removeprefix("video.") for key in video_keys
        }
        self.task_original_key = (self.modality["annotation"][self.task_key].get("original_key")
                                  or self.task_key)
        self.tasks = {int(row["task_index"]): str(row["task"])
                      for row in map(json.loads, (dataset_path / "meta" / "tasks.jsonl").read_text().splitlines())}
        episodes = [json.loads(line) for line in
                    (dataset_path / "meta" / "episodes.jsonl").read_text().splitlines() if line.strip()]
        self.trajectory_ids = np.asarray([int(e["episode_index"]) for e in episodes], dtype=np.int64)
        self.trajectory_lengths = np.asarray([int(e["length"]) for e in episodes], dtype=np.int64)
        self._episode_cache: dict[int, pd.DataFrame] = {}

    def get_episode_chunk(self, episode_id: int) -> int:
        return episode_id // self.chunk_size

    def get_trajectory_data(self, episode_id: int) -> pd.DataFrame:
        if episode_id not in self._episode_cache:
            path = self.dataset_path / self.data_path_pattern.format(
                episode_chunk=self.get_episode_chunk(episode_id), episode_index=episode_id)
            self._episode_cache = {episode_id: pd.read_parquet(path)}
        return self._episode_cache[episode_id]

    def get_language(self, episode_id: int, frame_index: int) -> str:
        value = self.get_trajectory_data(episode_id)[self.task_original_key].iloc[frame_index]
        task_index = int(np.asarray(value).reshape(-1)[0])
        try:
            return self.tasks[task_index]
        except KeyError as exc:
            raise ValueError(f"Task index {task_index} is missing from meta/tasks.jsonl") from exc

    def get_video(self, episode_id: int, key: str, frame_index: int,
                  delta_indices: list[int]) -> np.ndarray:
        table = self.get_trajectory_data(episode_id)
        source_indices = np.clip(np.asarray(delta_indices, dtype=np.int64) + frame_index,
                                 0, len(table) - 1)
        timestamps = table["timestamp"].to_numpy(dtype=np.float64)[source_indices]
        original_key = self.video_original_keys[key.removeprefix("video.")]
        video_path = self.dataset_path / self.video_path_pattern.format(
            episode_chunk=self.get_episode_chunk(episode_id), episode_index=episode_id,
            video_key=original_key)
        # Match the project's torchvision_av reader: seek before the first
        # requested timestamp and choose the closest decoded frame at or before
        # each target timestamp. Returned frames remain original RGB uint8.
        torchvision.set_video_backend("pyav")
        reader = torchvision.io.VideoReader(str(video_path), "video")
        reader.seek(float(timestamps[0]), keyframes_only=True)
        decoded_frames, decoded_times = [], []
        try:
            for packet in reader:
                decoded_times.append(float(packet["pts"]))
                decoded_frames.append(packet["data"].permute(1, 2, 0).contiguous().numpy())
                if decoded_times[-1] >= float(timestamps[-1]):
                    break
        finally:
            reader.container.close()
        if not decoded_frames:
            raise ValueError(f"No frames decoded from {video_path} at {timestamps.tolist()}")
        decoded_times = np.asarray(decoded_times)
        selected = []
        for timestamp in timestamps:
            eligible = np.flatnonzero(decoded_times <= timestamp)
            index = int(eligible[-1]) if len(eligible) else 0
            selected.append(decoded_frames[index])
        return np.stack(selected)


class EagleClient:
    """Synchronous ZeroMQ client. One outstanding request preserves row ordering."""

    def __init__(self, endpoint: str, timeout_ms: int, api_token: str | None):
        self.context = zmq.Context()
        self.endpoint = endpoint
        self.timeout_ms = timeout_ms
        self.api_token = api_token
        self.service_info = None
        self._open()

    def _open(self):
        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        self.socket.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
        self.socket.connect(self.endpoint)

    def close(self):
        self.socket.close(0)
        self.context.term()

    def ping(self):
        self.socket.send_multipart([msgpack.packb({"endpoint": "ping"})])
        if not self.socket.poll(self.timeout_ms, zmq.POLLIN):
            raise TimeoutError(f"Eagle service did not answer ping at {self.endpoint}")
        response = msgpack.unpackb(self.socket.recv_multipart()[0], raw=False)
        if not response.get("ok"):
            raise RuntimeError(f"Eagle service ping failed: {response}")
        self.service_info = response
        return response

    def encode(self, request_id: str, frames_by_view: list[list[np.ndarray]],
               instruction: str, image_size: list[int] | None):
        shapes, dtypes, arrays = [], [], []
        for view in frames_by_view:
            for frame in view:
                frame = np.ascontiguousarray(frame)
                shapes.append(frame.shape)
                dtypes.append(frame.dtype.str)
                arrays.append(frame.tobytes())
        payload = msgpack.packb({"shapes": shapes, "dtypes": dtypes, "arrays": arrays}, use_bin_type=True)
        header = {"endpoint": "encode", "request_id": request_id,
                  "view_frame_counts": [len(v) for v in frames_by_view],
                  "instruction": instruction, "image_size": image_size}
        if self.api_token:
            header["api_token"] = self.api_token
        header_bytes = msgpack.packb(header, use_bin_type=True)
        started = time.perf_counter()
        try:
            self.socket.send_multipart([header_bytes, payload])
            if not self.socket.poll(self.timeout_ms, zmq.POLLIN):
                raise TimeoutError(f"Timed out waiting for request {request_id}; outcome may be unknown")
            parts = self.socket.recv_multipart()
        except (zmq.Again, TimeoutError):
            # REQ sockets require strict send/receive alternation; recreate before next call.
            self.socket.close(0)
            self._open()
            raise
        meta = msgpack.unpackb(parts[0], raw=False)
        if not meta.get("ok"):
            raise RuntimeError(f"Eagle request {request_id} failed: {meta.get('error')}")
        if meta.get("request_id") != request_id or len(parts) != 3:
            raise RuntimeError(f"Mismatched or malformed Eagle reply for {request_id}: {meta}")
        features = np.frombuffer(parts[1], dtype=np.dtype(meta["features_dtype"])).reshape(meta["features_shape"]).copy()
        mask = np.frombuffer(parts[2], dtype=np.dtype(meta["mask_dtype"])).reshape(meta["mask_shape"]).copy()
        meta["round_trip_ms"] = (time.perf_counter() - started) * 1000.0
        meta["request_bytes"] = len(header_bytes) + len(payload)
        meta["response_bytes"] = sum(map(len, parts))
        return features, mask, meta


def _latency_summary(values):
    a = np.asarray(values, dtype=np.float64)
    return {"mean_ms": float(a.mean()), "median_ms": float(np.percentile(a, 50)),
            "p95_ms": float(np.percentile(a, 95)), "throughput_hz_from_mean": float(1000 / a.mean())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--endpoint", default="tcp://127.0.0.1:5560")
    p.add_argument("--timeout-ms", type=int, default=120000)
    p.add_argument("--api-token", default=None)
    p.add_argument("--video-delta-indices", default="0")
    p.add_argument("--video-keys", default=None)
    p.add_argument("--image-height", type=int, default=None)
    p.add_argument("--image-width", type=int, default=None)
    p.add_argument("--task-key", default=None)
    p.add_argument("--video-frequency-hz", type=float, default=30.0)
    p.add_argument("--operating-frequency-hz", type=float, default=5.0)
    p.add_argument("--embodiment-tag", default="new_embodiment", help=argparse.SUPPRESS)
    p.add_argument("--video-backend", choices=("decord", "torchvision_av", "torchcodec"), default="torchvision_av")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--benchmark", action="store_true", help="Record service inference and network round-trip timings")
    p.add_argument("--benchmark-warmup", type=int, default=3)
    p.add_argument("--benchmark-iterations", type=int, default=20)
    args = p.parse_args()
    dataset_path = args.dataset.expanduser().resolve()
    offsets = [int(x.strip()) for x in args.video_delta_indices.split(",") if x.strip()]
    if not offsets or any(b <= a for a, b in zip(offsets, offsets[1:])) or offsets[-1] != 0:
        raise ValueError("Offsets must be strictly increasing and end in 0 (e.g. -2,-1,0)")
    if (args.image_height is None) != (args.image_width is None):
        raise ValueError("Set both image dimensions or neither")
    image_size = [args.image_height, args.image_width] if args.image_height is not None else None
    if image_size and min(image_size) <= 0:
        raise ValueError("Image dimensions must be positive")
    if args.video_frequency_hz <= 0 or args.operating_frequency_hz <= 0:
        raise ValueError("Frequencies must be positive")

    modality = json.loads((dataset_path / "meta" / "modality.json").read_text())
    available = [f"video.{k}" for k in modality.get("video", {})]
    if args.video_keys:
        chosen = [x.strip() for x in args.video_keys.split(",") if x.strip()]
        video_keys = [x if x.startswith("video.") else f"video.{x}" for x in chosen]
        missing = [k for k in video_keys if k not in available]
        if missing:
            raise ValueError(f"Unknown video keys {missing}; available: {available}")
    else:
        video_keys = available
    annotation_keys = [f"annotation.{k}" for k in modality.get("annotation", {})]
    task_key = args.task_key
    if task_key:
        task_key = task_key if task_key.startswith("annotation.") else f"annotation.{task_key}"
        if task_key not in annotation_keys:
            raise ValueError(f"Unknown task key {task_key}; available: {annotation_keys}")
    elif len(annotation_keys) == 1:
        task_key = annotation_keys[0]
    elif not annotation_keys:
        raise ValueError("Dataset has no annotation keys")
    else:
        raise ValueError(f"Multiple annotation keys {annotation_keys}; choose --task-key")
    if not video_keys:
        raise ValueError("Dataset has no video modalities")

    if args.video_backend != "torchvision_av":
        raise ValueError("Standalone reader currently supports --video-backend torchvision_av")
    dataset = LeRobotVideoReader(dataset_path, video_keys, task_key)
    fps = dataset.fps
    if not np.isclose(args.video_frequency_hz, fps, rtol=0.01, atol=0.01):
        raise ValueError(f"Configured video rate {args.video_frequency_hz} does not match dataset fps {fps}")

    client = EagleClient(args.endpoint, args.timeout_ms, args.api_token)
    client.ping()
    print(f"Connected to Eagle service at {args.endpoint}; video keys={video_keys}, task={task_key}", flush=True)
    benchmark = []
    call_count = 0
    try:
        for trajectory_id, length in zip(dataset.trajectory_ids, dataset.trajectory_lengths):
            episode_id, length = int(trajectory_id), int(length)
            # Preserve task_index -> tasks.jsonl lookup without importing GR00T.
            parquet_rel = Path(dataset.data_path_pattern.format(
                episode_chunk=dataset.get_episode_chunk(episode_id), episode_index=episode_id))
            out_dir = dataset_path / "labels" / parquet_rel.parent.name / parquet_rel.stem
            if out_dir.exists():
                if args.overwrite:
                    import shutil
                    shutil.rmtree(out_dir)
                elif not any(out_dir.iterdir()):
                    out_dir.rmdir()
                else:
                    raise FileExistsError(f"{out_dir} exists; pass --overwrite to replace it")
            out_dir.mkdir(parents=True)
            episode_data = dataset.get_trajectory_data(episode_id)
            if len(episode_data) != length:
                raise ValueError(f"Episode {episode_id} metadata says {length} rows, parquet has {len(episode_data)}")
            task_instructions = [dataset.get_language(episode_id, i) for i in range(length)]
            duration = (length - 1) / fps if length > 1 else 0.0
            inference_times = np.arange(0.0, duration + 1e-9, 1.0 / args.operating_frequency_hz)
            operating_times = np.arange(0.0, duration + 1e-9, 1.0 / args.operating_frequency_hz)
            video_rows = np.unique(np.clip(np.rint(inference_times * fps).astype(np.int64), 0, length - 1))
            operating_rows = np.clip(np.rint(operating_times * fps).astype(np.int64), 0, length - 1)
            task_change_rows = [i for i in range(1, length) if task_instructions[i] != task_instructions[i - 1]]
            video_rows = np.unique(np.concatenate([video_rows, np.asarray(task_change_rows, dtype=np.int64)]))
            actual_hz = len(video_rows) / duration if duration > 0 else float(len(video_rows))
            op_to_latent = np.maximum(np.searchsorted(video_rows, operating_rows, side="right") - 1, 0)
            frame_to_latent = np.maximum(np.searchsorted(video_rows, np.arange(length), side="right") - 1, 0)
            sample_interval = fps / args.operating_frequency_hz

            feature_map = mask_map = None
            video_instructions, service_ms, pipeline_ms, round_trip_ms = [], [], [], []
            for latent_index, row in enumerate(video_rows):
                row = int(row)
                # The wrapper only decodes original source frames for transport;
                # resizing, RGB validation/conversion, prompt processing, and
                # tokenization all stay in the model service.
                frames_by_view = [dataset.get_video(episode_id, key, row, offsets)
                                  for key in video_keys]
                if any(x.ndim != 4 or x.shape[0] != len(offsets) for x in frames_by_view):
                    raise ValueError(f"Unexpected video shape at episode {episode_id}, frame {row}: "
                                     f"{[x.shape for x in frames_by_view]}")
                instruction = task_instructions[row]
                video_instructions.append(instruction)
                request_id = f"{episode_id}:{latent_index}:{row}"
                features, mask, timing = client.encode(request_id, frames_by_view, instruction, image_size)
                service_ms.append(float(timing["backbone_ms"]))
                pipeline_ms.append(float(timing["input_pipeline_and_backbone_ms"]))
                round_trip_ms.append(float(timing["round_trip_ms"]))
                if feature_map is None:
                    feature_map = np.lib.format.open_memmap(
                        out_dir / "backbone_features.npy", mode="w+", dtype=np.float16,
                        shape=(len(video_rows), *features.shape))
                    mask_map = np.lib.format.open_memmap(
                        out_dir / "backbone_attention_mask.npy", mode="w+", dtype=np.int64,
                        shape=(len(video_rows), *mask.shape))
                elif features.shape != feature_map.shape[1:] or mask.shape != mask_map.shape[1:]:
                    raise ValueError("Eagle token shape changed within an episode")
                feature_map[latent_index] = features
                mask_map[latent_index] = mask
                call_count += 1
                print(
                    f"episode {episode_id}: forward {latent_index + 1}/{len(video_rows)} "
                    f"frame={row} backbone={timing['backbone_ms']:.2f} ms "
                    f"preprocess+backbone={timing['input_pipeline_and_backbone_ms']:.2f} ms "
                    f"request/response={timing['round_trip_ms']:.2f} ms "
                    f"zmq_payload={timing['request_bytes'] / 1024:.1f} KiB sent, "
                    f"{timing['response_bytes'] / 1024:.1f} KiB received",
                    flush=True,
                )
                # if (latent_index + 1) % 50 == 0 or latent_index + 1 == len(video_rows):
                    # print(f"episode {episode_id}: VLM refresh {latent_index + 1}/{len(video_rows)}", flush=True)
            if feature_map is not None:
                feature_map.flush()
                mask_map.flush()
            episode_benchmark = None
            if args.benchmark and service_ms:
                start = min(args.benchmark_warmup, max(0, len(service_ms) - args.benchmark_iterations))
                stop = min(len(service_ms), start + args.benchmark_iterations)
                episode_benchmark = {"measured_forwards": stop - start,
                                     "service_forward": _latency_summary(service_ms[start:stop]),
                                     "service_preprocess_plus_forward": _latency_summary(pipeline_ms[start:stop]),
                                     "client_round_trip": _latency_summary(round_trip_ms[start:stop])}
                benchmark.extend(zip(service_ms[start:stop], pipeline_ms[start:stop], round_trip_ms[start:stop]))
            metadata = {
                "format": "gr00t_eagle_backbone_features_v1",
                "checkpoint": client.service_info.get("checkpoint") if client.service_info else None,
                "dataset_episode": episode_id, "source_data_file": parquet_rel.as_posix(),
                "task_key": task_key, "video_frequency_hz": fps,
                "configured_eagle_inference_frequency_hz": args.operating_frequency_hz,
                "actual_eagle_inference_count": int(len(video_rows)),
                "scheduled_eagle_inference_frequency_hz": actual_hz,
                "operating_frequency_hz": args.operating_frequency_hz,
                "dataset_video_frequency_hz": fps, "sample_interval_frames": sample_interval,
                "frame_to_latent_indices": frame_to_latent.tolist(),
                "frame_to_latent_rule": (
                    "For source/action frame k, use backbone_features[frame_to_latent_indices[k]]. "
                    "With integer interval S, frames S*i through S*(i+1)-1 reuse VLM output i; "
                    "a task boundary can trigger an earlier refresh, represented in the index map."),
                "latent_source_frame_indices": video_rows.tolist(), "latent_instructions": video_instructions,
                "operating_source_frame_indices": operating_rows.tolist(),
                "operating_to_latent_indices": op_to_latent.tolist(),
                "operating_instructions": [task_instructions[i] for i in operating_rows],
                "video_keys": video_keys, "image_size": image_size, "video_delta_indices": offsets,
                "features_file": "backbone_features.npy", "attention_mask_file": "backbone_attention_mask.npy",
                "features_layout": "[VLM refresh, token, embedding_dim]", "features_dtype": "float16",
                "attention_mask_dtype": "int64",
                "embedding_dim": int(feature_map.shape[-1]) if feature_map is not None else None,
                "token_count": int(feature_map.shape[-2]) if feature_map is not None else None,
                "benchmark": episode_benchmark,
            }
            (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
            print(f"episode {episode_id}: sample interval={sample_interval:g} video frames", flush=True)
        if args.benchmark and benchmark:
            summary = {"service_forward": _latency_summary([x[0] for x in benchmark]),
                       "service_preprocess_plus_forward": _latency_summary([x[1] for x in benchmark]),
                       "client_round_trip": _latency_summary([x[2] for x in benchmark]),
                       "measured_forwards": len(benchmark), "video_keys": video_keys,
                       "video_delta_indices": offsets, "source_video_frequency_hz": fps,
                       "configured_operating_frequency_hz": args.operating_frequency_hz}
            (dataset_path / "labels" / "benchmark.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(json.dumps(summary, indent=2))
    finally:
        client.close()
    print(f"Saved per-episode latents under {dataset_path / 'labels'}; total requests={call_count}")


if __name__ == "__main__":
    main()
