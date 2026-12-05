"""CPU contract checks for the TensorRT policy adapter (no CUDA or hardware)."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('lerobot')
import torch
from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

from commands.smolvla_trt import SharedSmolVLA, TensorRTSmolVLAPolicy


class FakeRuntime:
    created = 0

    def __init__(self, root, precision):
        type(self).created += 1
        assert precision == 'fp32'
        self.task = None
        self.calls = []
        self.closed = False

    def select_task(self, task):
        self.task = task

    def predict(self, task, **inputs):
        self.select_task(task)
        time.sleep(0.005)
        assert self.task == task, 'Another task overwrote this task\'s KV'
        self.calls.append((task, inputs))
        return inputs['noise']+inputs['state'].mean()

    def close(self):
        self.closed = True


@pytest.fixture
def policies(tmp_path):
    order = [f'observation.images.camera{i}' for i in range(1, 4)]
    (tmp_path/'onnx').mkdir()
    (tmp_path/'onnx/manifest.json').write_text(json.dumps({'tasks': ['bin', 'table'], 'image_order': order}))
    owner = SharedSmolVLA(tmp_path, runtime_factory=FakeRuntime)
    result = []
    for task in ('bin', 'table'):
        assets = tmp_path/'onnx'/task/'assets'
        assets.mkdir(parents=True)
        config = SmolVLAConfig(
            device='cpu', chunk_size=40, n_action_steps=10, prefix_length=0,
            resize_imgs_with_padding=(256, 256), pad_language_to='max_length',
            input_features={
                'observation.state': PolicyFeature(type=FeatureType.STATE, shape=(12,)),
                **{key: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 480, 640)) for key in order}},
            output_features={'action': PolicyFeature(type=FeatureType.ACTION, shape=(12,))})
        config.save_pretrained(assets)
        config.pretrained_path = assets
        (assets/'policy_postprocessor.json').write_text('{}')
        (assets/'policy_preprocessor.json').write_text(json.dumps({'steps': [{
            'registry_name': 'rename_observations_processor', 'config': {'rename_map': {
                'observation.images.head': 'observation.images.camera1'}}}]}))
        result.append(TensorRTSmolVLAPolicy(config, owner))
    yield owner, result
    owner.close()


def batch():
    return {'observation.state': torch.ones(1, 12),
            **{f'observation.images.camera{i}': torch.full((1, 3, 480, 640), v, dtype=torch.uint8)
               for i, v in enumerate((255, 0, 128), 1)},
            OBS_LANGUAGE_TOKENS: torch.ones(1, 48, dtype=torch.int64),
            OBS_LANGUAGE_ATTENTION_MASK: torch.ones(1, 48, dtype=torch.bool)}


def test_adapter_keeps_preprocessing_order_padding_and_action_slice(policies):
    owner, (policy, _) = policies
    assert not hasattr(policy, 'model')
    assert list(policy.parameters()) == []
    assert not policy.supports_rtc()
    assert policy.chunk_inference_spec().execution_steps == 10
    noise = torch.arange(1280, dtype=torch.float32).reshape(1, 40, 32)
    result = policy.predict_action_chunk(batch(), noise=noise)
    inputs = owner._runtime.calls[-1][1]
    assert result.shape == (1, 40, 12)
    np.testing.assert_array_equal(inputs['state'][0, :12], 1)
    np.testing.assert_array_equal(inputs['state'][0, 12:], 0)
    assert inputs['images'].shape == (3, 3, 256, 256)
    # The checkpoint pads at the top, not in the center.
    np.testing.assert_array_equal(inputs['images'][0, :, :64], -1)
    np.testing.assert_array_equal(inputs['images'][0, :, 64:], 1)
    np.testing.assert_array_equal(inputs['images'][1], -1)
    np.testing.assert_allclose(inputs['images'][2, :, 64:], 128/255*2-1, atol=1e-7)
    np.testing.assert_array_equal(result.numpy(), (noise.numpy()+12/32)[:, :, :12])


def test_shared_owner_serializes_concurrent_policy_calls(policies):
    owner, models = policies
    before = FakeRuntime.created
    with ThreadPoolExecutor(max_workers=2) as pool:
        outputs = list(pool.map(lambda p: p.predict_action_chunk(batch()), models))
    assert all(output.shape == (1, 40, 12) for output in outputs)
    assert FakeRuntime.created == before+1
    assert {task for task, _ in owner._runtime.calls} == {'bin', 'table'}
    runtime = owner._runtime
    owner.close()
    owner.close()
    assert runtime.closed


def test_adapter_rejects_unsupported_guidance_missing_camera_and_wrong_checkpoint(policies, tmp_path):
    owner, (policy, _) = policies
    with pytest.raises(ValueError, match='RTC guidance'):
        policy.predict_action_chunk(batch(), inference_delay=1)
    missing = batch()
    del missing['observation.images.camera2']
    with pytest.raises(ValueError, match='camera slots'):
        policy.predict_action_chunk(missing)
    with pytest.raises(ValueError, match='assets directory'):
        owner.task_for(tmp_path/'another_checkpoint')
    policy.config.chunk_size = 50
    with pytest.raises(ValueError, match='chunk_size'):
        TensorRTSmolVLAPolicy(policy.config, owner)


def test_policy_action_queue_resets_between_runs(policies):
    owner, (policy, _) = policies
    policy.select_action(batch())
    assert policy.count_queued_actions() == 9
    policy.reset()
    assert policy.count_queued_actions() == 0
    assert len(owner._runtime.calls) == 1


def test_rtc_continuation_is_padded_and_weighted_in_model_coordinates(policies):
    from lerobot.policies.rtc.configuration_rtc import RTCConfig
    owner, (policy, _) = policies
    owner.manifest['rtc_guidance'] = {'kind': 'exact_vjp'}
    policy.config.rtc_config = RTCConfig(enabled=True, execution_horizon=20)
    policy.init_rtc_processor()
    assert policy.supports_rtc()
    policy.predict_action_chunk(batch(), noise=torch.zeros(1, 40, 32),
                                inference_delay=8, prev_chunk_left_over=torch.ones(20, 12))
    inputs = owner._runtime.calls[-1][1]
    assert inputs['previous_actions'].shape == (1, 40, 32)
    np.testing.assert_array_equal(inputs['previous_actions'][:, :20, :12], 1)
    np.testing.assert_array_equal(inputs['previous_actions'][:, :, 12:], 0)
    np.testing.assert_array_equal(inputs['prefix_weights'][:, :8], 1)
    np.testing.assert_array_equal(inputs['prefix_weights'][:, 20:], 0)
    assert policy.last_rtc['guided'] and policy.last_rtc['kind'] == 'exact_vjp'


def test_worker_installs_trt_before_loading_and_restores_hooks_on_failure(policies, monkeypatch):
    from commands import policy_worker, smolvla_trt
    import lerobot.rollout.context as context
    from lerobot.inference.factory import RTCInferenceConfig
    owner, (policy, _) = policies
    original_loader = context._load_pretrained_policy
    original_factory = context.create_inference_engine
    monkeypatch.setenv('ARM_STATION_SMOLVLA_BACKEND', 'tensorrt')
    chosen = []
    monkeypatch.setenv('ARM_STATION_SMOLVLA_TRT_PRECISION', 'mixed')
    monkeypatch.setattr(smolvla_trt, 'SharedSmolVLA',
                        lambda root, precision='fp32': chosen.append(precision) or owner)
    cfg = SimpleNamespace(policy=policy.config, device='cuda', use_torch_compile=True,
                          inference=RTCInferenceConfig(), rename_map={})

    def fake_run(cfg, shared):
        assert shared is owner
        assert cfg.device == 'cpu' and not cfg.use_torch_compile
        assert cfg.policy.n_action_steps == cfg.policy.chunk_size
        assert cfg.inference.rtc.enabled
        assert cfg.inference.rtc.mode == 'guided'
        assert cfg.inference.rtc.execution_horizon == cfg.inference.queue_threshold == 20
        assert cfg.rename_map['observation.images.head'] == 'observation.images.camera1'
        loaded = context._load_pretrained_policy(cfg.policy)
        assert isinstance(loaded, TensorRTSmolVLAPolicy)
        assert loaded.owner is owner and not hasattr(loaded, 'model')
        raise RuntimeError('Synthetic failure before hardware connection')

    monkeypatch.setattr(policy_worker, '_run', fake_run)
    with pytest.raises(RuntimeError, match='Synthetic failure'):
        policy_worker.run(cfg)
    assert chosen == ['mixed']
    assert owner._runtime is None
    assert context._load_pretrained_policy is original_loader
    assert context.create_inference_engine is original_factory


def test_act_worker_keeps_its_existing_loader_with_trt_enabled(monkeypatch):
    from commands import policy_worker
    import lerobot.rollout.context as context
    monkeypatch.setenv('ARM_STATION_SMOLVLA_BACKEND', 'tensorrt')
    original_loader = context._load_pretrained_policy
    cfg = SimpleNamespace(policy=SimpleNamespace(type='act'), device='cuda')

    def fake_run(cfg, owner):
        assert owner is None and cfg.device == 'cuda'
        assert context._load_pretrained_policy is original_loader
        return 0

    monkeypatch.setattr(policy_worker, '_run', fake_run)
    assert policy_worker.run(cfg) == 0
