"""Runtime ownership checks with fake CUDA/TensorRT; no GPU required."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def runtime_module(tmp_path, monkeypatch):
    destroyed = []
    cuda = SimpleNamespace(cudaSetDevice=lambda device: (0,),
                           cudaStreamCreate=lambda: (0, 42),
                           cudaStreamDestroy=lambda stream: (destroyed.append(stream) or 0,))

    class Logger:
        WARNING = 1

        def __init__(self, level):
            pass

    monkeypatch.setitem(sys.modules, 'tensorrt', SimpleNamespace(Logger=Logger, Runtime=lambda logger: object()))
    monkeypatch.setitem(sys.modules, 'cuda', SimpleNamespace())
    monkeypatch.setitem(sys.modules, 'cuda.bindings', SimpleNamespace(runtime=cuda))
    path = Path(__file__).parents[1]/'commands/smolvla_trt_runtime.py'
    spec = importlib.util.spec_from_file_location('resident_runtime_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path/'onnx').mkdir()
    (tmp_path/'onnx/manifest.json').write_text(json.dumps({'tasks': ['bin', 'box', 'light', 'table']}))
    created = []

    class Engine:
        fail_at = None

        def __init__(self, path, runtime, stream):
            if str(path).endswith(self.fail_at or 'no_failure'):
                raise RuntimeError('Synthetic engine load failure')
            self.path = path
            self.closed = 0
            created.append(self)

        def close(self):
            self.closed += 1
            assert self.closed == 1, 'Engine was freed twice'

    monkeypatch.setattr(module, 'Engine', Engine)
    return module, created, destroyed


def test_all_experts_load_once_and_switch_without_loading_or_freeing(runtime_module, tmp_path):
    module, created, destroyed = runtime_module
    runtime = module.SmolVLARuntime(tmp_path)
    assert len(created) == 10
    assert set(runtime.states) == set(runtime.experts) == {'bin', 'box', 'light', 'table'}
    identities = {task: (id(runtime.states[task]), id(runtime.experts[task])) for task in runtime.experts}
    for task in ['table', 'bin', 'light', 'box', 'table', 'box']:
        runtime.select_task(task)
        assert (id(runtime.state), id(runtime.expert)) == identities[task]
    assert len(created) == 10
    assert all(engine.closed == 0 for engine in created)
    with pytest.raises(ValueError, match='Unknown task'):
        runtime.select_task('unknown')
    assert runtime.task == 'box'
    runtime.close()
    runtime.close()
    assert all(engine.closed == 1 for engine in created)
    assert destroyed == [42]


def test_partial_preload_failure_releases_every_successful_engine(runtime_module, tmp_path):
    module, created, destroyed = runtime_module
    module.Engine.fail_at = 'light/expert_step.engine'
    with pytest.raises(RuntimeError, match='Synthetic engine load failure'):
        module.SmolVLARuntime(tmp_path)
    assert len(created) == 7
    assert all(engine.closed == 1 for engine in created)
    assert destroyed == [42]


def test_rtc_guidance_schedule_is_finite_at_noise_endpoint(runtime_module):
    module, _, _ = runtime_module
    assert module.rtc_gain(1.0, 10) == 10
    assert module.rtc_gain(0.5, 10) == 2
    assert module.rtc_gain(0.1, 10) == pytest.approx(9.111111111)
