import io
import statistics
import time
from contextlib import redirect_stdout
from pathlib import Path

import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05 import PI05Policy

model_dir = Path("trained_models/pi05_base").resolve()
assert (model_dir / "model.safetensors").is_file(), "模型权重未下载完整"
assert torch.cuda.is_available(), "PyTorch 未检测到 CUDA"

config = PreTrainedConfig.from_pretrained(model_dir)
config.device = "cuda"
config.dtype = torch.bfloat16

# 此版本的加载器可能在权重加载失败后返回随机初始化模型，
# 因此必须检查成功标记。
print("Loading model once...", flush=True)
load_log = io.StringIO()
with redirect_stdout(load_log):
    policy = PI05Policy.from_pretrained(model_dir, config=config).eval()
print(load_log.getvalue().encode("ascii", "backslashreplace").decode("ascii"))
if "All keys loaded successfully!" not in load_log.getvalue():
    raise RuntimeError("没有确认权重成功加载；上面的日志需要检查")

print("Loading tokenizer and processors once...", flush=True)
preprocess, postprocess = make_pre_post_processors(
    policy.config,
    model_dir,
    preprocessor_overrides={"device_processor": {"device": "cuda"}},
)

frame = {
    "observation.images.base_0_rgb": torch.zeros(3, 224, 224),
    "observation.images.left_wrist_0_rgb": torch.zeros(3, 224, 224),
    "observation.images.right_wrist_0_rgb": torch.zeros(3, 224, 224),
    "observation.state": torch.zeros(32),
    "task": "pick up the object",
}

batch = preprocess(frame)
print("Starting repeated inference (3 warmups, 10 measurements)...", flush=True)


def timed_inference():
    # select_action caches up to 50 actions. Reset so every sample runs the model.
    policy.reset()
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        action = postprocess(policy.select_action(batch))
    torch.cuda.synchronize()
    if not bool(torch.isfinite(action).all()):
        raise RuntimeError("模型输出包含 NaN 或 Inf")
    return time.perf_counter() - start, action


torch.cuda.reset_peak_memory_stats()
first_time, action = timed_inference()
print("action shape:", tuple(action.shape))
print("first inference:", round(first_time, 3), "s")

for i in range(3):
    elapsed, _ = timed_inference()
    print(f"warmup {i + 1}/3: {elapsed:.3f} s", flush=True)

times = []
for i in range(10):
    elapsed, _ = timed_inference()
    times.append(elapsed)
    print(f"run {i + 1}/10: {elapsed:.3f} s", flush=True)
sorted_times = sorted(times)
print("measured times (s):", [round(t, 3) for t in times])
print("mean:", round(statistics.mean(times), 3), "s")
print("median:", round(statistics.median(times), 3), "s")
print("min/max:", round(sorted_times[0], 3), "/", round(sorted_times[-1], 3), "s")
print("p90:", round(sorted_times[8], 3), "s")
print("peak VRAM:", round(torch.cuda.max_memory_allocated() / 1024**3, 2), "GiB")
