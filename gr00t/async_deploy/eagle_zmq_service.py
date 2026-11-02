#!/usr/bin/env python3
"""Resident Eagle VLM service: ZeroMQ request/reply with image preprocessing."""

from __future__ import annotations

import argparse
import json
import os
import signal
import time
from pathlib import Path
from typing import Any

# Albumentations' startup version check attempts network access, which is often
# unavailable in the deployment container and is not needed for inference.
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import msgpack
import numpy as np
import torch
import zmq
from PIL import Image
from safetensors import safe_open
from transformers.feature_extraction_utils import BatchFeature

from gr00t.model.backbone.eagle_backbone import EagleBackbone
from gr00t.model.transforms import build_eagle_processor


def _load_backbone(checkpoint: Path, device: torch.device, dtype: torch.dtype):
    config_path = checkpoint / "config.json"
    index_path = checkpoint / "model.safetensors.index.json"
    if not config_path.is_file() or not index_path.is_file():
        raise FileNotFoundError(f"Expected GR00T checkpoint config and index under {checkpoint}")
    backbone_cfg = json.loads(config_path.read_text()).get("backbone_cfg")
    if not isinstance(backbone_cfg, dict):
        raise ValueError(f"No backbone_cfg found in {config_path}")
    backbone = EagleBackbone(**backbone_cfg)
    weight_map = json.loads(index_path.read_text())["weight_map"]
    shards = sorted({s for k, s in weight_map.items() if k.startswith("backbone.")})
    if not shards:
        raise ValueError(f"No backbone.* tensors listed in {index_path}")
    state: dict[str, torch.Tensor] = {}
    for shard in shards:
        with safe_open(checkpoint / shard, framework="pt", device="cpu") as f:
            for key in f.keys():
                if key.startswith("backbone."):
                    state[key.removeprefix("backbone.")] = f.get_tensor(key)
    incompatible = backbone.load_state_dict(state, strict=False)
    missing = [k for k in incompatible.missing_keys if not k.endswith("num_batches_tracked")]
    if missing or incompatible.unexpected_keys:
        raise RuntimeError(f"Backbone checkpoint mismatch: missing={missing[:12]}, "
                           f"unexpected={incompatible.unexpected_keys[:12]}")
    return backbone.eval().to(device=device, dtype=dtype)


def _array_frame(array: np.ndarray) -> bytes:
    return np.ascontiguousarray(array).tobytes()


def _encode_request(backbone, processor, request: dict[str, Any], device: torch.device):
    """Resize, prompt, tokenize, and forward one request; inputs are original RGB arrays."""
    pipeline_start = time.perf_counter()
    views = request["frames_by_view"]
    instruction = request["instruction"]
    image_size = request.get("image_size")  # [height, width], same as extractor metadata
    if not views or any(len(v) != len(views[0]) for v in views):
        raise ValueError("frames_by_view must contain equally sized temporal sequences")
    content = []
    # Match extract_eagle_latents.py: temporal index is outer, then camera/view.
    for ti in range(len(views[0])):
        for view in views:
            frame = np.asarray(view[ti])
            if frame.ndim != 3 or frame.shape[-1] != 3:
                raise ValueError(f"Expected RGB HWC frame, got shape {frame.shape}")
            if frame.dtype != np.uint8:
                frame = np.clip(frame, 0, 255).astype(np.uint8)
            image = Image.fromarray(frame)
            if image_size is not None:
                height, width = map(int, image_size)
                image = image.resize((width, height), Image.Resampling.BILINEAR)
            content.append({"type": "image", "image": image})
    content.append({"type": "text", "text": instruction})
    conversation = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
    image_inputs, _ = processor.process_vision_info(conversation)
    inputs = processor(text=[text], images=image_inputs, return_tensors="pt", padding=True)
    eagle_inputs = BatchFeature(data={f"eagle_{k}": v for k, v in inputs.items()})
    eagle_inputs = BatchFeature(data={k: v.to(device) if isinstance(v, torch.Tensor) else v
                                     for k, v in eagle_inputs.items()})
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    backbone_start = time.perf_counter()
    with torch.inference_mode():
        result = backbone(eagle_inputs)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    backbone_ms = (time.perf_counter() - backbone_start) * 1000.0
    pipeline_ms = (time.perf_counter() - pipeline_start) * 1000.0
    features = result["backbone_features"][0].to(dtype=torch.float16, device="cpu").numpy()
    mask = result["backbone_attention_mask"][0].to(dtype=torch.int64, device="cpu").numpy()
    return features, mask, {"backbone_ms": backbone_ms, "input_pipeline_and_backbone_ms": pipeline_ms}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--host", default="*")
    p.add_argument("--port", type=int, default=5560)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="bfloat16")
    p.add_argument("--max-message-bytes", type=int, default=256 * 1024 * 1024)
    p.add_argument("--api-token", default=None, help="Optional shared token (protect network exposure)")
    args = p.parse_args()
    checkpoint = args.checkpoint.expanduser().resolve()
    device = torch.device(args.device)
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    backbone = _load_backbone(checkpoint, device, dtype)
    processor = build_eagle_processor(str(Path(__file__).resolve().parents[1] /
                                           "gr00t/model/backbone/eagle2_hg_model"))

    context = zmq.Context()
    socket = context.socket(zmq.REP)
    socket.setsockopt(zmq.MAXMSGSIZE, args.max_message_bytes)
    socket.setsockopt(zmq.LINGER, 0)
    socket.bind(f"tcp://{args.host}:{args.port}")
    poller = zmq.Poller()
    poller.register(socket, zmq.POLLIN)
    running = True

    def stop(*_):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    print(f"Eagle loaded on {device} ({dtype}); listening on tcp://{args.host}:{args.port}", flush=True)
    try:
        while running:
            # A bounded poll lets SIGTERM/SIGINT end the loop even while idle.
            # A blocking recv_multipart() can resume after a handled SIGTERM.
            if socket not in dict(poller.poll(timeout=500)):
                continue
            parts = socket.recv_multipart()
            try:
                header = msgpack.unpackb(parts[0], raw=False)
                if header.get("endpoint") == "ping":
                    socket.send_multipart([msgpack.packb({"ok": True, "status": "ready",
                                                         "checkpoint": str(checkpoint),
                                                         "device": str(device), "dtype": args.dtype})])
                    continue
                if header.get("endpoint") != "encode" or len(parts) != 2:
                    raise ValueError("Expected encode request with header and packed input arrays")
                if args.api_token and header.get("api_token") != args.api_token:
                    raise PermissionError("Invalid API token")
                payload = msgpack.unpackb(parts[1], raw=False)
                shapes, dtypes, blobs = payload["shapes"], payload["dtypes"], payload["arrays"]
                views = []
                pos = 0
                for nframes in header["view_frame_counts"]:
                    frames = []
                    for _ in range(nframes):
                        shape, dtype_name, blob = shapes[pos], dtypes[pos], blobs[pos]
                        frames.append(np.frombuffer(blob, dtype=np.dtype(dtype_name)).reshape(shape).copy())
                        pos += 1
                    views.append(frames)
                request = {"frames_by_view": views, "instruction": header["instruction"],
                           "image_size": header.get("image_size")}
                features, mask, timings = _encode_request(backbone, processor, request, device)
                reply_header = {"ok": True, "request_id": header.get("request_id"),
                                "features_shape": features.shape, "features_dtype": features.dtype.str,
                                "mask_shape": mask.shape, "mask_dtype": mask.dtype.str,
                                "backbone_ms": timings["backbone_ms"],
                                "input_pipeline_and_backbone_ms": timings["input_pipeline_and_backbone_ms"]}
                socket.send_multipart([msgpack.packb(reply_header), features.tobytes(), mask.tobytes()])
            except Exception as exc:
                socket.send_multipart([msgpack.packb({"ok": False, "error": str(exc)})])
                print(f"Request failed: {exc}", flush=True)
    finally:
        poller.unregister(socket)
        socket.close(0)
        context.term()
        print("Eagle service stopped", flush=True)


if __name__ == "__main__":
    main()
