"""Offline arm_station pipeline verification; never connects robot hardware.

Generate independent ONNX Runtime references on the laptop, then check the
same RGB/state/task fixtures through the TensorRT adapter on the Jetson.
"""
import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from commands.mixed_rollout import _enable_normalized_state_clamp
from commands.smolvla_trt import SharedSmolVLA, TensorRTSmolVLAPolicy, saved_camera_map
from lerobot.policies import make_pre_post_processors
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.utils import prepare_observation_for_inference


INSTRUCTIONS = {
    'table': 'Pick and place the vial from the table to the platform.',
    'light': 'Press the light switch.',
    'bin': 'Pick up the rubbish from the platform and drop it in the bin.',
    'box': 'box',
}


class ONNXReference:
    def __init__(self, root, precision):
        import onnxruntime as ort
        self.root = Path(root)
        self.options = ort.SessionOptions()
        self.options.intra_op_num_threads = 4
        self.options.inter_op_num_threads = 1
        self.ort = ort
        self.vision = self.session('shared/vision.onnx')
        self.prefill = self.session('shared/prefill.onnx')
        self.task = None

    def session(self, relative):
        return self.ort.InferenceSession(str(self.root/'onnx'/relative),
                                        sess_options=self.options, providers=['CPUExecutionProvider'])

    def select_task(self, task):
        if task != self.task:
            self.state = self.session(task+'/state_proj.onnx')
            self.expert = self.session(task+'/expert_step.onnx')
            self.task = task

    def predict(self, task, images, image_masks, tokens, language_mask, state, noise):
        self.select_task(task)
        visual = self.vision.run(None, {'images': images})[0]
        projected = self.state.run(None, {'state': state})[0]
        values = self.prefill.run(None, {'image_features': visual, 'image_masks': image_masks,
            'tokens': tokens, 'language_mask': language_mask, 'state_embedding': projected})
        cache = dict(zip((v.name for v in self.prefill.get_outputs()), values))
        actions = noise.copy()
        for step in range(10):
            velocity = self.expert.run(None, {**cache, 'noisy_actions': actions,
                'timestep': np.array([1-step/10], dtype=np.float32)})[0]
            actions -= velocity/10
        return actions

    def close(self):
        self.vision = self.prefill = self.state = self.expert = None


def load_policy(owner, task):
    assets = owner.root/'onnx'/task/'assets'
    config = SmolVLAConfig.from_pretrained(assets)
    config.pretrained_path = assets
    config.device = 'cpu'
    config.n_action_steps = config.chunk_size
    if owner.manifest.get('rtc_guidance', {}).get('kind') == 'exact_vjp':
        from lerobot.policies.rtc.configuration_rtc import RTCConfig
        config.rtc_config = RTCConfig(enabled=True, execution_horizon=20)
    policy = TensorRTSmolVLAPolicy(config, owner)
    pre, post = make_pre_post_processors(
        policy_cfg=config, pretrained_path=assets,
        preprocessor_overrides={'device_processor': {'device': 'cpu'},
                               'rename_observations_processor': {'rename_map': saved_camera_map(config)}})
    _enable_normalized_state_clamp(pre, model_path=str(assets), limit=3.0)
    return policy, pre, post


def prepare(preprocessor, fixture):
    raw = {'observation.state': fixture['state'].copy(),
           **{'observation.images.'+key: fixture[key].copy()
              for key in ('head', 'left_wrist', 'right_wrist')}}
    batch = prepare_observation_for_inference(raw, torch.device('cpu'),
                                             str(fixture['task']), 'mixed_so_follower')
    batch['task'] = [str(fixture['task'])]
    return preprocessor(batch)


def fixture(preprocessor, task, chunk_size, action_dim):
    normalizer = next(step for step in preprocessor.steps if type(step).__name__ == 'NormalizerProcessorStep')
    stats = normalizer._tensor_stats['observation.state']
    mean, std = stats['mean'].cpu().numpy(), stats['std'].cpu().numpy()
    state = (mean+(std+normalizer.eps)*np.linspace(-4, 4, 12, dtype=np.float32)).astype(np.float32)
    y, x = np.indices((480, 640))
    image = np.stack((x % 256, y % 256, (x+y) % 256), axis=-1).astype(np.uint8)
    return {'head': image, 'left_wrist': np.roll(image, 100, axis=1).copy(),
            'right_wrist': image[:, ::-1].copy(), 'state': state,
            'task': np.array(INSTRUCTIONS[task]),
            'noise': np.random.default_rng(20261202).standard_normal((1, chunk_size, action_dim)).astype(np.float32)}


def check_async(policy, pre, post, data):
    from commands.act_async import configure_chunk_blending
    from lerobot.inference.rtc import RTCInferenceEngine
    from lerobot.policies.rtc.configuration_rtc import RTCConfig
    keys = [f'{side}_{joint}.pos' for side in ('left', 'right') for joint in (
        'shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper')]
    robot = SimpleNamespace(action_features=dict.fromkeys(keys, float),
                            robot_type='mixed_so_follower', supports_hold=False)
    features = {'observation.state': {'dtype': 'float32', 'shape': (12,), 'names': keys}}
    features.update({'observation.images.'+key: {'dtype': 'image', 'shape': (480, 640, 3),
                                               'names': ['height', 'width', 'channels']}
                     for key in ('head', 'left_wrist', 'right_wrist')})
    obs = dict(zip(keys, data['state']))
    obs.update({key: data[key] for key in ('head', 'left_wrist', 'right_wrist')})
    original = policy.predict_action_chunk
    guided_calls = []
    def predict(batch, **kwargs):
        if kwargs.get('prev_chunk_left_over') is not None:
            guided_calls.append(kwargs['inference_delay'])
        return original(batch, noise=torch.from_numpy(data['noise']), **kwargs)
    policy.predict_action_chunk = predict
    rtc = policy.config.rtc_config or RTCConfig(enabled=False)
    engine = RTCInferenceEngine(policy, pre, post, robot, rtc, features,
                                str(data['task']), 30, 'cpu', rtc_queue_threshold=20 if rtc.enabled else 10)
    if not rtc.enabled:
        configure_chunk_blending(engine, robot, chunk_steps=policy.config.chunk_size)
    try:
        engine.start()
        for _ in range(2):
            engine.resume()
            engine.notify_observation(obs)
            deadline = time.monotonic()+20
            while engine.action_queue.qsize() == 0 and not engine.failed and time.monotonic() < deadline:
                time.sleep(0.01)
            if engine.failed:
                raise RuntimeError(engine.failure_traceback or engine._runtime.failure)
            assert engine.action_queue.qsize() > 0, 'Async inference timed out'
            assert engine.dispatch_allowed()
            action = engine.get_action(None)
            np.testing.assert_allclose(action.numpy(), data['expected_canonical'][0, 0], atol=0.002, rtol=0.0002)
            engine.pause()
            engine.reset()
            assert engine.action_queue.qsize() == 0
            assert not engine.dispatch_allowed()
        # Drive the actual queue at 30 Hz across a refill, on static simulated
        # observations. No robot is instantiated and no action is dispatched.
        engine.resume()
        engine.notify_observation(obs)
        deadline = time.monotonic()+20
        while engine.action_queue.qsize() == 0 and not engine.failed and time.monotonic() < deadline:
            engine.notify_observation(obs)
            time.sleep(0.01)
        assert not engine.failed and engine.action_queue.qsize() > 0
        missing = 0
        for _ in range(60):
            started = time.monotonic()
            engine.notify_observation(obs)
            if engine.get_action(None) is None:
                missing += 1
            assert not engine.failed, engine.failure_traceback or engine._runtime.failure
            time.sleep(max(0, 1/30-(time.monotonic()-started)))
        assert missing == 0, f'Async queue missed {missing} control ticks'
        engine.pause()
        engine.reset()
        if rtc.enabled:
            assert guided_calls and max(guided_calls) > 0, 'RTC continuation was never used'
        return {'resume_reset_cycles': 2, 'guidance_enabled': rtc.enabled, 'actuator_commands': 0,
                'guided_calls': len(guided_calls), 'max_delay': max(guided_calls, default=0),
                'control_ticks': 60, 'missing_ticks': missing, 'chunk_merge': engine._runtime.chunk_merge}
    finally:
        engine.stop()
        policy.predict_action_chunk = original


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--fixtures', type=Path, required=True)
    parser.add_argument('--generate', action='store_true')
    parser.add_argument('--async-check', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.fixtures.mkdir(parents=True, exist_ok=True)
    owner = SharedSmolVLA(args.root, ONNXReference if args.generate else None)
    report = {}
    resident_ids = None
    try:
        for task in owner.manifest['tasks']:
            policy, pre, post = load_policy(owner, task)
            activation_start = time.perf_counter()
            policy.activate()
            activation_ms = (time.perf_counter()-activation_start)*1000
            if not args.generate:
                runtime = owner._runtime
                current_ids = {name: (id(runtime.states[name]), id(runtime.experts[name]))
                               for name in runtime.manifest['tasks']}
                if resident_ids is None:
                    resident_ids = current_ids
                assert current_ids == resident_ids, 'Task switching replaced resident engines'
            path = args.fixtures/(task+'.npz')
            data = fixture(pre, task, policy.config.chunk_size, policy.config.max_action_dim) if args.generate else dict(np.load(path))
            prepared = prepare(pre, data)
            assert prepared['observation.state'].device.type == 'cpu'
            # The existing clamp round-trips through float32 raw joint units;
            # normalization can differ from the exact bound by a few ULPs.
            assert float(prepared['observation.state'].abs().max()) <= 3.0001
            start = time.perf_counter()
            normalized = policy.predict_action_chunk(prepared, noise=torch.from_numpy(data['noise']))
            canonical = post(normalized.clone())
            elapsed = (time.perf_counter()-start)*1000
            if args.generate:
                np.savez_compressed(path, **data, expected_normalized=normalized.numpy(),
                                    expected_canonical=canonical.numpy(),
                                    expected_state=prepared['observation.state'].numpy(),
                                    expected_tokens=prepared['observation.language.tokens'].numpy())
                print('Reference saved', task, flush=True)
            else:
                np.testing.assert_allclose(prepared['observation.state'].numpy(), data['expected_state'], atol=1e-6)
                np.testing.assert_array_equal(prepared['observation.language.tokens'].numpy(), data['expected_tokens'])
                np.testing.assert_allclose(normalized.numpy(), data['expected_normalized'], atol=0.002, rtol=0.002)
                np.testing.assert_allclose(canonical.numpy(), data['expected_canonical'], atol=0.002, rtol=0.0002)
                report[task] = {'normalized_max_abs': float(np.max(np.abs(normalized.numpy()-data['expected_normalized']))),
                                'canonical_max_abs': float(np.max(np.abs(canonical.numpy()-data['expected_canonical']))),
                                'inference_ms': elapsed, 'cpu_processors': True,
                                'activation_ms': activation_ms,
                                **owner.memory_stats()}
                if args.async_check:
                    report[task]['async'] = check_async(policy, pre, post, data)
                print(task, report[task], flush=True)
    finally:
        owner.close()
    if not args.generate:
        (args.fixtures/'integration_results.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
