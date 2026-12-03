"""LeRobot SmolVLA policy backed by the exported shared TensorRT engines.

Processors stay on CPU; the model runs on CUDA through TensorRT. One owner
serializes all policy contexts so task-specific KV and engine buffers cannot
be overwritten by another inference thread.
"""
from pathlib import Path
import json
import threading

import numpy as np
import torch

from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS


class SharedSmolVLA:
    def __init__(self, root, runtime_factory=None):
        self.root = Path(root).expanduser().resolve()
        self.manifest = json.loads((self.root/'onnx/manifest.json').read_text())
        if runtime_factory is None:
            from commands.smolvla_trt_runtime import SmolVLARuntime
            runtime_factory = SmolVLARuntime
        self._factory = runtime_factory
        self._runtime = None
        self._lock = threading.RLock()

    def task_for(self, path):
        path = Path(path).expanduser().resolve()
        # sanitized_policy_path links the processors into a temporary folder.
        original = (path/'policy_postprocessor.json').resolve().parent
        for task in self.manifest['tasks']:
            assets = (self.root/'onnx'/task/'assets').resolve()
            if assets in (path, original):
                return task
        raise ValueError('TensorRT policies must use this export\'s '
                         f'onnx/<task>/assets directory: {path}')

    def _get_runtime(self):
        if self._runtime is None:
            self._runtime = self._factory(self.root, 'fp32')
        return self._runtime

    def activate(self, task):
        with self._lock:
            self._get_runtime().select_task(task)

    def predict(self, task, **inputs):
        with self._lock:
            return self._get_runtime().predict(task, **inputs)

    def memory_stats(self):
        from commands.smolvla_trt_runtime import check, cuda
        with self._lock:
            free, total = check(cuda.cudaMemGetInfo())
            return {'gpu_device_used_mb': (total-free)/2**20,
                    'gpu_device_free_mb': free/2**20,
                    'trt_resident_experts': list(self._runtime.experts) if self._runtime else [],
                    'trt_active_expert': self._runtime.task if self._runtime else None}

    def close(self):
        with self._lock:
            if self._runtime is not None:
                self._runtime.close()
                self._runtime = None


class TensorRTSmolVLAPolicy(SmolVLAPolicy):
    backend = 'tensorrt'

    def __init__(self, config, owner):
        # Bypass SmolVLAPolicy.__init__: never construct or load a PyTorch VLM.
        PreTrainedPolicy.__init__(self, config)
        config.validate_features()
        self.owner = owner
        self.trt_task = owner.task_for(config.pretrained_path)
        saved = json.loads((owner.root/'onnx'/self.trt_task/'assets/config.json').read_text())
        for key in ('chunk_size', 'num_steps', 'max_state_dim', 'max_action_dim',
                    'tokenizer_max_length', 'num_vlm_layers', 'attention_mode',
                    'num_expert_layers', 'self_attn_every_n_layers',
                    'expert_width_multiplier', 'prefix_length', 'empty_cameras'):
            if getattr(config, key) != saved[key]:
                raise ValueError(f'TensorRT export/config mismatch: {key}')
        if list(config.resize_imgs_with_padding) != saved['resize_imgs_with_padding']:
            raise ValueError('TensorRT export/config image size mismatch')
        if list(config.image_features) != owner.manifest['image_order']:
            raise ValueError('TensorRT export/config camera order mismatch')
        if (config.adapt_to_pi_aloha or config.use_delta_joint_actions_aloha
                or config.add_image_special_tokens or config.use_peft
                or not config.use_cache or config.n_obs_steps != 1):
            raise ValueError('Unsupported TensorRT SmolVLA configuration')
        if config.rtc_config is not None and config.rtc_config.enabled:
            raise ValueError('TensorRT SmolVLA supports plain chunks, not RTC guidance')
        config.device = 'cpu'
        config.compile_model = False
        self.rtc_processor = None
        self.reset()

    def supports_rtc(self):
        return False

    def activate(self):
        self.owner.activate(self.trt_task)

    def _get_action_chunk(self, batch, *, noise=None, **kwargs):
        if kwargs.get('inference_delay', 0) or kwargs.get('prev_chunk_left_over') is not None:
            raise ValueError('TensorRT SmolVLA cannot apply RTC guidance')
        batch = {key: value.detach().cpu() if isinstance(value, torch.Tensor) else value
                 for key, value in batch.items()}
        missing = set(self.config.image_features)-batch.keys()
        if missing:
            raise ValueError(f'TensorRT requires all exported camera slots: {sorted(missing)}')
        images, masks = self.prepare_images(batch)
        state = self.prepare_state(batch).float()
        tokens = batch[OBS_LANGUAGE_TOKENS].long()
        language_mask = batch[OBS_LANGUAGE_ATTENTION_MASK].bool()
        if tuple(state.shape) != (1, self.config.max_state_dim):
            raise ValueError('TensorRT requires a single normalized state observation')
        if tuple(tokens.shape) != (1, self.config.tokenizer_max_length):
            raise ValueError('TensorRT requires language padded to the exported token length')
        if noise is None:
            noise = torch.randn(1, self.config.chunk_size, self.config.max_action_dim)
        if isinstance(noise, torch.Tensor):
            noise = noise.detach().cpu().float().numpy()
        result = self.owner.predict(
            self.trt_task, images=torch.cat(images, dim=0).float().numpy(),
            image_masks=torch.stack(masks, dim=1).bool().numpy(),
            tokens=tokens.numpy(), language_mask=language_mask.numpy(),
            state=state.numpy(), noise=np.asarray(noise, dtype=np.float32))
        if not np.isfinite(result).all():
            raise ValueError('TensorRT returned non-finite actions')
        # Same slicing as the original SmolVLA policy; the saved postprocessor
        # then converts these normalized values to the robot's joint units.
        return torch.from_numpy(result[:, :, :self.config.action_feature.shape[0]].copy())


def saved_camera_map(config):
    """Keep the checkpoint's head/wrist-to-camera1/2/3 mapping."""
    path = Path(config.pretrained_path)/'policy_preprocessor.json'
    steps = json.loads(path.read_text())['steps']
    return next((step['config']['rename_map'] for step in steps
                 if step.get('registry_name') == 'rename_observations_processor'), {})


def install_loader(rollout_context, root):
    """Install before build_rollout_context, so no duplicate VLM is loaded."""
    owner = SharedSmolVLA(root)
    original = rollout_context._load_pretrained_policy

    def load(config):
        if config.type == 'smolvla':
            policy = TensorRTSmolVLAPolicy(config, owner)
            policy.activate()  # Fail before hardware connection if an engine is unusable.
            return policy
        return original(config)

    rollout_context._load_pretrained_policy = load
    return owner, original
