"""Export exact RTC velocity/VJP graphs; no PyTorch autograd is needed on Jetson.

For clean(x)=x-t*v(x), correction=J_clean(x)^T ((prefix-clean(x))*weights).
This differentiates through the denoiser, not a detached velocity. See
https://www.pi.website/download/real_time_chunking.pdf, guided inference.
"""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from safetensors.torch import load_file
from torch._decomp import core_aten_decompositions
from torch.fx.experimental.proxy_tensor import make_fx

from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import VLAFlowMatching
from lerobot.policies.smolvla import smolvlm_with_expert as backbone

from export_onnx import ExpertStep


ROOT = Path(__file__).resolve().parents[4]/'deployment/smolvla'


def finalize_model(path):
    """TensorRT has no FP64 math; inline weights to avoid external FP64 parsing."""
    model = onnx.load(path)
    for tensor in model.graph.initializer:
        if tensor.data_type == onnx.TensorProto.DOUBLE:
            tensor.CopyFrom(onnx.numpy_helper.from_array(
                onnx.numpy_helper.to_array(tensor).astype(np.float32), tensor.name))
    for value in (*model.graph.input, *model.graph.output, *model.graph.value_info):
        if value.type.tensor_type.elem_type == onnx.TensorProto.DOUBLE:
            value.type.tensor_type.elem_type = onnx.TensorProto.FLOAT
    for node in model.graph.node:
        for attribute in node.attribute:
            if node.op_type == 'Cast' and attribute.name == 'to' and attribute.i == onnx.TensorProto.DOUBLE:
                attribute.i = onnx.TensorProto.FLOAT
            if attribute.type == onnx.AttributeProto.TENSOR and attribute.t.data_type == onnx.TensorProto.DOUBLE:
                attribute.t.CopyFrom(onnx.numpy_helper.from_array(
                    onnx.numpy_helper.to_array(attribute.t).astype(np.float32)))
    onnx.save_model(model, path, save_as_external_data=False)
    path.with_name(path.name+'.data').unlink(missing_ok=True)


def functional_rope(x, positions, max_wavelength=10000):
    """Equivalent to LeRobot's RoPE, using concatenation instead of slice writes."""
    dtype = x.dtype
    x = x.float()
    half = x.shape[-1]//2
    freq = (2.0/x.shape[-1])*torch.arange(half, dtype=torch.float32, device=x.device)
    radians = positions[..., None].float()/(max_wavelength**freq)[None, None, :]
    radians = radians[..., None, :]
    sine, cosine = torch.sin(radians), torch.cos(radians)
    a, b = x.split(half, dim=-1)
    return torch.cat((a*cosine-b*sine, b*cosine+a*sine), dim=-1).to(dtype)


def guided_velocity(expert, x, t, mask, previous, weights, gain, *kv):
    velocity, pullback = torch.func.vjp(lambda value: expert(value, t, mask, *kv), x)
    tau = t.reshape(1, 1, 1)
    error = (previous-(x-tau*velocity))*weights
    correction = error-tau*pullback(error.detach())[0]
    return velocity-gain.reshape(1, 1, 1)*correction


def autograd_reference(expert, x, t, mask, previous, weights, gain, *kv):
    with torch.enable_grad():
        value = x.detach().clone().requires_grad_(True)
        velocity = expert(value, t, mask, *kv)
        clean = value-t.reshape(1, 1, 1)*velocity
        error = ((previous-clean)*weights).detach()
        correction = torch.autograd.grad(clean, value, grad_outputs=error)[0]
    return (velocity-gain.reshape(1, 1, 1)*correction).detach()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--models', type=Path, default=ROOT.parent.parent/'models/eight_models_pretrained/smolvla')
    parser.add_argument('--tasks', nargs='+', default=['bin', 'box', 'light', 'table'])
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(20261202)
    config = SmolVLAConfig.from_pretrained(args.root/'onnx'/args.tasks[0]/'assets')
    config.device = 'cpu'
    config.vlm_model_name = (args.root/'base_config_path.txt').read_text().strip()
    model = VLAFlowMatching(config).eval().float().requires_grad_(False)
    # Forward and derivative of the functional version are checked against
    # the original module before it is used to capture the export graph.
    original_rope = backbone.apply_rope
    report = {}
    try:
        for task in args.tasks:
            weights = {key.removeprefix('model.'): value for key, value in load_file(
                args.models/task/'pretrained_model/model.safetensors').items()}
            model.load_state_dict(weights, strict=True)
            del weights
            expert = ExpertStep(model)
            sample = dict(np.load(args.root/'onnx'/task/'expert_step.sample.npz'))
            names = ['noisy_actions', 'timestep', 'prefix_mask']
            names += [f'{kind}_{i}' for i in range(config.num_vlm_layers) for kind in ['key', 'value']]
            values = [torch.from_numpy(sample['input__'+name]) for name in names]
            values[1] = torch.tensor([0.5])
            previous = values[0]*0.3
            prefix_weights = torch.zeros(1, config.chunk_size, 1)
            prefix_weights[:, :12] = 1
            prefix_weights[:, 12:30, 0] = torch.linspace(1, 0, 18)
            gain = torch.tensor([2.0])
            inputs = (*values[:3], previous, prefix_weights, gain, *values[3:])
            input_names = names[:3]+['previous_actions', 'prefix_weights', 'guidance_gain']+names[3:]
            backbone.apply_rope = original_rope
            expected = autograd_reference(expert, *inputs)
            backbone.apply_rope = functional_rope
            torch.testing.assert_close(autograd_reference(expert, *inputs), expected, atol=1e-6, rtol=1e-6)

            def function(*inputs):
                return guided_velocity(expert, *inputs)

            torch.testing.assert_close(function(*inputs), expected, atol=2e-6, rtol=2e-6)
            graph = make_fx(function, decomposition_table=core_aten_decompositions())(*inputs)
            for index, node in enumerate(list(graph.graph.nodes)):
                if node.op == 'call_function' and node.target == torch.ops.aten.full.default and isinstance(node.args[1], bool):
                    name = 'static_bool_'+str(index)
                    graph.register_buffer(name, node.target(*node.args, **node.kwargs))
                    with graph.graph.inserting_before(node):
                        replacement = graph.graph.get_attr(name)
                    node.replace_all_uses_with(replacement)
                    graph.graph.erase_node(node)
                elif node.op == 'call_function' and node.target == torch.ops.aten.empty_permuted.default:
                    node.target = torch.ops.aten.zeros.default
                    node.args = (node.args[0],)
            graph.recompile()
            graph.eval()
            torch.testing.assert_close(graph(*inputs), expected, atol=2e-6, rtol=2e-6)
            path = args.root/'onnx'/task/'expert_rtc_step.onnx'
            print('Exporting exact RTC VJP:', task, flush=True)
            torch.onnx.export(graph, inputs, path, dynamo=True, opset_version=18,
                              input_names=input_names, output_names=['velocity'])
            finalize_model(path)
            onnx.checker.check_model(str(path))
            options = ort.SessionOptions()
            options.intra_op_num_threads = 4
            runtime = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
            feed = dict(zip(input_names, (value.detach().numpy() for value in inputs)))
            actual = runtime.run(None, feed)[0]
            np.testing.assert_allclose(actual, expected.numpy(), atol=3e-4, rtol=3e-4)
            report[task] = {'max_abs': float(np.max(np.abs(actual-expected.numpy()))),
                            'opset': 18, 'nodes': len(list(graph.graph.nodes))}
            # Different time/gain and zero guidance exercise runtime inputs;
            # their values must not have been baked into the graph.
            for time_value, gain_value in [(0.1, 4.0), (1.0, 0.0)]:
                feed['timestep'] = np.array([time_value], dtype=np.float32)
                feed['guidance_gain'] = np.array([gain_value], dtype=np.float32)
                reference = autograd_reference(expert, *(torch.from_numpy(feed[name]) for name in input_names))
                np.testing.assert_allclose(runtime.run(None, feed)[0], reference.numpy(), atol=3e-4, rtol=3e-4)
            # Save the original nonzero-guidance case for target validation.
            feed['timestep'] = np.array([0.5], dtype=np.float32)
            feed['guidance_gain'] = np.array([2.0], dtype=np.float32)
            np.savez(path.with_suffix('.sample.npz'), **{'input__'+k: v for k, v in feed.items()},
                     output__velocity=expected.numpy())
            (args.root/'rtc_export_validation.json').write_text(json.dumps(report, indent=2))
            print('RTC validated:', task, report[task], flush=True)
            del graph, runtime
            gc.collect()
    finally:
        backbone.apply_rope = original_rope
    manifest_path = args.root/'onnx/manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['rtc_guidance'] = {'kind': 'exact_vjp', 'engine': 'expert_rtc_step', 'opset': 18}
    manifest_path.write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
