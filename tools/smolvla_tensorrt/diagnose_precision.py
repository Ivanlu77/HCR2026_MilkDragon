"""Isolate each FP16 module's effect against the FP32 bin baseline."""
import json
from pathlib import Path

import numpy as np

from trt_infer import Engine, SmolVLARuntime


root = Path(__file__).resolve().parents[4]/"deployment/smolvla"
runtime = SmolVLARuntime(root, 'fp32')
runtime.select_task('bin')
sample = dict(np.load(root/'onnx/bin/full_chunk.sample.npz'))
expected = sample.pop('expected_actions')
report = {}
try:
    for attribute, relative in [('vision', 'shared/vision.engine'),
                                ('prefill', 'shared/prefill.engine'),
                                ('expert', 'bin/expert_step.engine')]:
        baseline = getattr(runtime, attribute)
        candidate = Engine(root/'engines/fp16'/relative, runtime.runtime, runtime.stream)
        setattr(runtime, attribute, candidate)
        result = runtime.predict('bin', **sample)
        error = result.astype(np.float64)-expected
        report[attribute] = {'max_abs': float(np.max(np.abs(error))),
                             'rmse': float(np.sqrt(np.mean(error**2))),
                             'actual_12d_max_abs': float(np.max(np.abs(error[:, :, :12])))}
        print(attribute, report[attribute], flush=True)
        candidate.close()
        setattr(runtime, attribute, baseline)
finally:
    runtime.close()
    (root/'precision_diagnosis.json').write_text(json.dumps(report, indent=2))
