"""Export the team's SmolVLA checkpoints with one shared frozen VLM.

Run from the tested LeRobot export environment; see the adjacent README.
All ONNX interfaces are static, batch=1; images are normalized 256x256 RGB.
"""
import argparse
import gc
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn
from transformers import DynamicCache

from lerobot.policies.common.vla_utils import make_att_2d_masks
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import VLAFlowMatching


HERE = Path(__file__).resolve().parents[5]/"deployment/smolvla"


class StaticVisionEmbeddings(nn.Module):
    """Constant position IDs for the exported fixed-size, unmasked patch grid."""
    def __init__(self, original, height, width):
        super().__init__()
        self.patch_embedding = original.patch_embedding
        self.position_embedding = original.position_embedding
        ph, pw = height//original.patch_size, width//original.patch_size
        side = original.num_patches_per_side
        boundaries = torch.arange(1/side, 1.0, 1/side)
        rows = torch.bucketize(torch.arange(ph).float()/ph, boundaries, right=True)
        cols = torch.bucketize(torch.arange(pw).float()/pw, boundaries, right=True)
        positions = (rows[:, None]*side+cols[None, :]).reshape(1, -1)
        self.register_buffer('position_ids', positions, persistent=False)

    def forward(self, pixel_values, patch_attention_mask):
        return (self.patch_embedding(pixel_values).flatten(2).transpose(1, 2)
                + self.position_embedding(self.position_ids))


class Vision(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.backbone = model.vlm_with_expert

    def forward(self, images):
        # Camera count is a batch dimension here; policy batch remains 1.
        return self.backbone.embed_image(images)


class Prefill(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.backbone = model.vlm_with_expert

    def forward(self, image_features, image_masks, tokens, language_mask, state_embedding):
        hidden_size = image_features.shape[-1]
        visual = image_features.reshape(1, -1, hidden_size) * hidden_size**0.5
        language = self.backbone.embed_language_tokens(tokens) * hidden_size**0.5
        embeddings = torch.cat((visual, language, state_embedding[:, None, :]), dim=1)
        visual_mask = image_masks[:, :, None].expand(1, image_features.shape[0], image_features.shape[1])
        pad_mask = torch.cat((visual_mask.reshape(1, -1), language_mask,
                              torch.ones_like(language_mask[:, :1])), dim=1)
        att_mask = torch.cat((torch.zeros_like(pad_mask[:, :-1]),
                              torch.ones_like(pad_mask[:, -1:])), dim=1)
        _, cache = self.backbone.forward(
            attention_mask=make_att_2d_masks(pad_mask, att_mask.long()),
            position_ids=torch.cumsum(pad_mask.long(), dim=1)-1,
            inputs_embeds=[embeddings, None], use_cache=True,
        )
        return (pad_mask, *(tensor for layer in cache.layers for tensor in (layer.keys, layer.values)))


class ExpertStep(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, noisy_actions, timestep, prefix_mask, *kv):
        cache = DynamicCache()
        for i in range(len(kv)//2):
            cache.update(kv[2*i], kv[2*i+1], i)
        embeddings, suffix_mask, suffix_attention = self.model.embed_suffix(noisy_actions, timestep)
        prefix_attention = prefix_mask[:, None, :].expand(1, suffix_mask.shape[1], prefix_mask.shape[1])
        attention = torch.cat((prefix_attention,
                               make_att_2d_masks(suffix_mask, suffix_attention.long())), dim=2)
        positions = torch.sum(prefix_mask.long(), dim=-1)[:, None] + torch.cumsum(suffix_mask.long(), dim=1)-1
        outputs, _ = self.model.vlm_with_expert.forward(
            attention_mask=attention, position_ids=positions, past_key_values=cache,
            inputs_embeds=[None, embeddings], use_cache=True)
        return self.model.action_out_proj(outputs[1][:, -self.model.config.chunk_size:].float())


def numpy(tensor):
    return tensor.detach().cpu().numpy()


def flatten(value):
    return list(value) if isinstance(value, (tuple, list)) else [value]


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])


def compare(reference, actual, label, atol=3e-4, rtol=3e-4):
    if reference.dtype == np.bool_:
        np.testing.assert_array_equal(actual, reference, err_msg=label)
        return {'max_abs': 0.0, 'rmse': 0.0}
    diff = actual.astype(np.float64)-reference.astype(np.float64)
    stats = {'max_abs': float(np.max(np.abs(diff))), 'rmse': float(np.sqrt(np.mean(diff**2)))}
    np.testing.assert_allclose(actual, reference, atol=atol, rtol=rtol, err_msg=label)
    return stats


def export(module, args, path, inputs, outputs, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    module.eval()
    print('Exporting', path, flush=True)
    with torch.no_grad():
        expected = flatten(module(*args))
        torch.onnx.export(module, args, str(path), input_names=inputs, output_names=outputs,
                          opset_version=17, dynamo=False, do_constant_folding=True)
    onnx.checker.check_model(str(path))
    runtime = session(path)
    feed = {name: numpy(value) for name, value in zip(inputs, args)}
    actual = runtime.run(None, feed)
    stats = {name: compare(numpy(ref), got, f'{path}:{name}')
             for name, ref, got in zip(outputs, expected, actual)}
    report[str(path)] = stats
    np.savez(path.with_suffix('.sample.npz'), **{'input__'+k: v for k, v in feed.items()},
             **{'output__'+k: numpy(v) for k, v in zip(outputs, expected)})
    print('Validated', path.name, 'max_abs', max(s['max_abs'] for s in stats.values()), flush=True)
    del runtime
    gc.collect()
    return tuple(expected)


def audit(root, tasks):
    report = {}
    config_keys = ['vlm_model_name', 'num_vlm_layers', 'attention_mode', 'num_expert_layers',
                   'self_attn_every_n_layers', 'expert_width_multiplier', 'add_image_special_tokens',
                   'prefix_length', 'resize_imgs_with_padding', 'tokenizer_max_length',
                   'chunk_size', 'max_state_dim', 'max_action_dim', 'input_features']
    for task in tasks:
        folder = root/task/'pretrained_model'
        config = json.loads((folder/'config.json').read_text())
        groups = {}
        with safe_open(folder/'model.safetensors', framework='pt') as tensors:
            for name in tensors.keys():
                group = 'vlm' if '.vlm.' in name else 'expert' if '.lm_expert.' in name else 'projections'
                value = tensors.get_tensor(name)
                entry = groups.setdefault(group, {'hasher': hashlib.sha256(), 'bytes': 0})
                entry['hasher'].update(name.encode())
                entry['hasher'].update(str((value.dtype, tuple(value.shape))).encode())
                entry['hasher'].update(value.contiguous().view(torch.uint8).numpy().tobytes())
                entry['bytes'] += value.numel()*value.element_size()
        report[task] = {'groups': {k: {'sha256': v['hasher'].hexdigest(), 'bytes': v['bytes']}
                                   for k, v in groups.items()},
                        'shared_interface': {k: config[k] for k in config_keys}}
        assert config['train_expert_only'] and config['use_cache']
        assert not config['add_image_special_tokens'] and config['prefix_length'] == 0
        assert not config['rtc_config'], 'RTC requires a separate gradient-capable implementation'
        print('Audited', task, report[task]['groups']['vlm'], flush=True)
    first = report[tasks[0]]
    for entry in report.values():
        assert entry['groups']['vlm'] == first['groups']['vlm'], 'VLM weights differ'
        assert entry['shared_interface'] == first['shared_interface'], 'Model interfaces differ'
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', type=Path, default=HERE.parent.parent/'models/eight_models_pretrained/smolvla')
    parser.add_argument('--output', type=Path, default=HERE/'onnx')
    parser.add_argument('--tasks', nargs='+', default=['bin', 'box', 'light', 'table'])
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(20261202)
    args.output.mkdir(parents=True, exist_ok=True)
    weight_audit = audit(args.models, args.tasks)
    (args.output/'weight_audit.json').write_text(json.dumps(weight_audit, indent=2))
    config = SmolVLAConfig.from_pretrained(args.models/args.tasks[0]/'pretrained_model')
    config.device = 'cpu'
    config.vlm_model_name = (HERE/'base_config_path.txt').read_text().strip()
    model = VLAFlowMatching(config).eval().float()
    model.vlm_with_expert.vlm.set_attn_implementation('eager')
    layers = model.vlm_with_expert.num_vlm_layers
    cache_names = [f'{kind}_{i}' for i in range(layers) for kind in ['key', 'value']]
    report = {}
    count = len(config.image_features)
    width, height = config.resize_imgs_with_padding
    images = torch.rand(count, 3, height, width)*2-1
    image_masks = torch.ones(1, count, dtype=torch.bool)
    tokens = torch.randint(0, 1000, (1, config.tokenizer_max_length))
    language_mask = torch.arange(config.tokenizer_max_length)[None, :] < 23
    state = torch.randn(1, config.max_state_dim)
    noise = torch.randn(1, config.chunk_size, config.max_action_dim)
    timestep = torch.ones(1)
    manifest = {'opset': 17, 'precision': 'float32', 'batch': 1, 'num_cameras': count,
                'cache_names': cache_names, 'tasks': args.tasks, 'num_steps': config.num_steps,
                'inputs_are_preprocessed': True, 'rtc_supported': False,
                'image_order': list(config.image_features),
                'base_config_revision': Path(config.vlm_model_name).name}
    with torch.no_grad():
        for task_index, task in enumerate(args.tasks):
            checkpoint = args.models/task/'pretrained_model'
            weights = {k.removeprefix('model.'): v for k, v in load_file(checkpoint/'model.safetensors').items()}
            model.load_state_dict(weights, strict=True)
            del weights
            gc.collect()
            if task_index == 0:
                vision_model = model.vlm_with_expert.get_vlm_model().vision_model
                original_embeddings = vision_model.embeddings
                static_embeddings = StaticVisionEmbeddings(original_embeddings, height, width)
                patch_mask = torch.ones(count, height//16, width//16, dtype=torch.bool)
                torch.testing.assert_close(static_embeddings(images, patch_mask),
                                           original_embeddings(images, patch_mask), rtol=0, atol=0)
                vision_model.embeddings = static_embeddings
                (features,) = export(Vision(model), (images,), args.output/'shared/vision.onnx',
                                     ['images'], ['image_features'], report)
            (state_embedding,) = export(model.state_proj, (state,), args.output/task/'state_proj.onnx',
                                        ['state'], ['state_embedding'], report)
            prefix_args = (features, image_masks, tokens, language_mask, state_embedding)
            if task_index == 0:
                export(Prefill(model), prefix_args, args.output/'shared/prefill.onnx',
                       ['image_features', 'image_masks', 'tokens', 'language_mask', 'state_embedding'],
                       ['prefix_mask', *cache_names], report)
            prefix = Prefill(model)(*prefix_args)
            expert = ExpertStep(model)
            export(expert, (noise, timestep, *prefix), args.output/task/'expert_step.onnx',
                   ['noisy_actions', 'timestep', 'prefix_mask', *cache_names], ['velocity'], report)
            # Compare the split PyTorch path to the original sampler, then the complete ONNX chain.
            original = model.sample_actions(list(images[:, None].unbind(0)),
                       list(image_masks.unbind(1)), tokens, language_mask, state, noise=noise)
            vision_rt = session(args.output/'shared/vision.onnx')
            ort_features = vision_rt.run(None, {'images': numpy(images)})[0]
            del vision_rt
            state_rt = session(args.output/task/'state_proj.onnx')
            ort_state = state_rt.run(None, {'state': numpy(state)})[0]
            del state_rt
            prefix_rt = session(args.output/'shared/prefill.onnx')
            ort_prefix = prefix_rt.run(None, {'image_features': ort_features, 'image_masks': numpy(image_masks),
                    'tokens': numpy(tokens), 'language_mask': numpy(language_mask), 'state_embedding': ort_state})
            del prefix_rt
            expert_rt = session(args.output/task/'expert_step.onnx')
            actions = numpy(noise).copy()
            kv_feed = dict(zip(['prefix_mask', *cache_names], ort_prefix))
            for step in range(config.num_steps):
                feed = {**kv_feed, 'noisy_actions': actions,
                        'timestep': np.array([1-step/config.num_steps], dtype=np.float32)}
                velocity = expert_rt.run(None, feed)[0]
                actions = actions-velocity/config.num_steps
            del expert_rt
            report[task+'/full_chunk'] = compare(numpy(original), actions, task+' full action chunk',
                                                 atol=2e-3, rtol=2e-3)
            print('Full chunk validated', task, report[task+'/full_chunk'], flush=True)
            np.savez(args.output/task/'full_chunk.sample.npz', images=numpy(images), image_masks=numpy(image_masks),
                     tokens=numpy(tokens), language_mask=numpy(language_mask), state=numpy(state),
                     noise=numpy(noise), expected_actions=numpy(original))
            for path in checkpoint.iterdir():
                if path.name == 'model.safetensors':
                    continue
                destination = args.output/task/'assets'/path.name
                if path.is_dir():
                    shutil.copytree(path, destination, dirs_exist_ok=True)
                else:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, destination)
            (args.output/'validation.json').write_text(json.dumps(report, indent=2))
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2))
    checksums = {}
    for path in sorted(args.output.rglob('*')):
        if path.is_file():
            with path.open('rb') as stream:
                checksums[str(path.relative_to(args.output))] = hashlib.file_digest(stream, 'sha256').hexdigest()
    (args.output.parent/'checksums.json').write_text(json.dumps(checksums, indent=2))
    print('Export and validation complete:', args.output, flush=True)


if __name__ == '__main__':
    main()
