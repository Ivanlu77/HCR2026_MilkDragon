"""Shared TensorRT runtime on preprocessed tensors for arm_station SmolVLA.

The frozen vision and prefill engines are shared. Every task's projection
and expert are loaded at startup and stay resident. KV buffers stay on GPU.
One precision profile is resident at a time; another needs a new runtime.
"""
import json
from pathlib import Path

import numpy as np
import tensorrt as trt
from cuda.bindings import runtime as cuda


# Each part's engine folder under engines/. Keep equal to
# arm_station.config.TRT_PROFILES (a test checks). 'mixed' keeps prefill in
# FP32: its K/V cache is wrong in FP16; engine I/O stays FP32 in both.
PROFILES = {
    'fp32': {'vision': 'fp32', 'prefill': 'fp32', 'state': 'fp32', 'expert': 'fp32'},
    'mixed': {'vision': 'fp16', 'prefill': 'fp32', 'state': 'fp32', 'expert': 'fp16'},
}


def check(result):
    if int(result[0]) != 0:
        raise RuntimeError(f'CUDA error: {result[0]}')
    return result[1] if len(result) == 2 else result[1:]


def rtc_gain(time, maximum):
    """Guidance schedule in the policy's noise-at-one time convention."""
    denominator = time*(1-time)
    return maximum if denominator <= 0 else min((time*time+(1-time)**2)/denominator, maximum)


class Buffer:
    def __init__(self, shape, dtype):
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)
        self.nbytes = int(np.prod(shape))*self.dtype.itemsize
        self.pointer = check(cuda.cudaMalloc(self.nbytes))

    def upload(self, array):
        array = np.ascontiguousarray(array)
        if array.shape != self.shape or array.dtype != self.dtype:
            raise ValueError(f'Expected {self.shape}/{self.dtype}, got {array.shape}/{array.dtype}')
        check(cuda.cudaMemcpy(self.pointer, array.ctypes.data, self.nbytes,
                              cuda.cudaMemcpyKind.cudaMemcpyHostToDevice))

    def numpy(self, stream):
        check(cuda.cudaStreamSynchronize(stream))
        array = np.empty(self.shape, dtype=self.dtype)
        check(cuda.cudaMemcpy(array.ctypes.data, self.pointer, self.nbytes,
                              cuda.cudaMemcpyKind.cudaMemcpyDeviceToHost))
        return array

    def close(self):
        if self.pointer is not None:
            check(cuda.cudaFree(self.pointer))
            self.pointer = None


class Engine:
    def __init__(self, path, runtime, stream):
        self.stream = stream
        self.engine = self.context = None
        self.buffers = {}
        self.inputs = []
        self.outputs = []
        try:
            self.engine = runtime.deserialize_cuda_engine(Path(path).read_bytes())
            if self.engine is None:
                raise RuntimeError(f'Failed to deserialize {path}')
            self.context = self.engine.create_execution_context()
            if self.context is None:
                raise RuntimeError(f'Failed to allocate execution context for {path}')
            for i in range(self.engine.num_io_tensors):
                name = self.engine.get_tensor_name(i)
                shape = tuple(self.engine.get_tensor_shape(name))
                if any(d < 0 for d in shape):
                    raise ValueError('This runtime requires static ONNX shapes')
                self.buffers[name] = Buffer(shape, trt.nptype(self.engine.get_tensor_dtype(name)))
                (self.inputs if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
                 else self.outputs).append(name)
        except BaseException:
            self.close()
            raise

    def run(self, feed):
        if set(feed) != set(self.inputs):
            raise ValueError(f'Input mismatch: expected {self.inputs}, got {list(feed)}')
        # Synchronize before recycling buffers from a previous invocation.
        check(cuda.cudaStreamSynchronize(self.stream))
        for name in self.inputs:
            value = feed[name]
            own = self.buffers[name]
            if isinstance(value, Buffer):
                if own.shape != value.shape or own.dtype != value.dtype:
                    raise ValueError(f'Incompatible GPU buffer for {name}')
                pointer = value.pointer
            else:
                own.upload(value)
                pointer = own.pointer
            if not self.context.set_tensor_address(name, pointer):
                raise RuntimeError(f'Cannot bind input {name}')
        for name in self.outputs:
            self.context.set_tensor_address(name, self.buffers[name].pointer)
        if not self.context.execute_async_v3(self.stream):
            raise RuntimeError('TensorRT execution failed')
        return {name: self.buffers[name] for name in self.outputs}

    def close(self):
        check(cuda.cudaStreamSynchronize(self.stream))
        self.context = None
        for buffer in self.buffers.values():
            buffer.close()
        self.buffers.clear()
        self.engine = None


class SmolVLARuntime:
    def __init__(self, root, precision='fp32'):
        check(cuda.cudaSetDevice(0))
        self.root = Path(root)
        if precision not in PROFILES:
            raise ValueError(f'Unknown TensorRT precision: {precision}')
        self.precision = precision
        folder = {part: self.root/'engines'/name for part, name in PROFILES[precision].items()}
        self.manifest = json.loads((self.root/'onnx/manifest.json').read_text())
        self.rtc_enabled = self.manifest.get('rtc_guidance', {}).get('kind') == 'exact_vjp'
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.stream = check(cuda.cudaStreamCreate())
        self.vision = self.prefill = None
        self.states = {}
        self.experts = {}
        self.task = None
        self.state = self.expert = None
        try:
            self.vision = Engine(folder['vision']/'shared/vision.engine', self.runtime, self.stream)
            self.prefill = Engine(folder['prefill']/'shared/prefill.engine', self.runtime, self.stream)
            for task in self.manifest['tasks']:
                self.states[task] = Engine(folder['state']/task/'state_proj.engine', self.runtime, self.stream)
                name = 'expert_rtc_step.engine' if self.rtc_enabled else 'expert_step.engine'
                self.experts[task] = Engine(folder['expert']/task/name, self.runtime, self.stream)
        except BaseException:
            self.close()
            raise

    def select_task(self, task):
        check(cuda.cudaSetDevice(0))
        if task not in self.manifest['tasks']:
            raise ValueError(f'Unknown task: {task}')
        if task == self.task:
            return
        self.state = self.states[task]
        self.expert = self.experts[task]
        self.task = task

    def predict(self, task, images, image_masks, tokens, language_mask, state, noise,
                previous_actions=None, prefix_weights=None, max_guidance_weight=10.0):
        self.select_task(task)
        visual = self.vision.run({'images': images})['image_features']
        projected = self.state.run({'state': state})['state_embedding']
        prefix = self.prefill.run({'image_features': visual, 'image_masks': image_masks,
                                  'tokens': tokens, 'language_mask': language_mask,
                                  'state_embedding': projected})
        actions = np.asarray(noise, dtype=np.float32).copy()
        steps = self.manifest['num_steps']
        guided = previous_actions is not None
        if guided and not self.rtc_enabled:
            raise ValueError('This deployment has no exact-VJP RTC engines')
        if self.rtc_enabled:
            previous_actions = (np.zeros_like(actions) if previous_actions is None else
                                np.asarray(previous_actions, dtype=np.float32))
            prefix_weights = (np.zeros((1, actions.shape[1], 1), dtype=np.float32) if prefix_weights is None else
                              np.asarray(prefix_weights, dtype=np.float32))
        for step in range(steps):
            time = 1-step/steps
            feed = {**prefix, 'noisy_actions': actions,
                    'timestep': np.array([time], dtype=np.float32)}
            if self.rtc_enabled:
                feed.update(previous_actions=previous_actions, prefix_weights=prefix_weights,
                            guidance_gain=np.array([rtc_gain(time, max_guidance_weight) if guided else 0], dtype=np.float32))
            result = self.expert.run(feed)
            actions -= result['velocity'].numpy(self.stream)/steps
        return actions

    def close(self):
        if self.stream is None:
            return
        for engine in (*self.experts.values(), *self.states.values(), self.prefill, self.vision):
            if engine is not None:
                engine.close()
        check(cuda.cudaStreamDestroy(self.stream))
        self.stream = None
        self.states.clear()
        self.experts.clear()
        self.task = None
        self.expert = self.state = self.prefill = self.vision = None
