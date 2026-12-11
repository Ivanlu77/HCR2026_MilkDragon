"""Validate one RTC engine before replacing its old expert and staging files."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--task', required=True)
    parser.add_argument('--replace', action='store_true')
    args = parser.parse_args()
    sys.path.insert(0, str(args.root.parents[1]/'src/HCR2026_MilkDragon/code/arm_station'))
    import tensorrt as trt
    from commands.smolvla_trt_runtime import Engine, check, cuda
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    stream = check(cuda.cudaStreamCreate())
    engine = Engine(args.root/'engines/fp32'/args.task/'expert_rtc_step.engine', runtime, stream)
    sample = dict(np.load(args.root/'onnx'/args.task/'expert_rtc_step.sample.npz'))
    feed = {key.removeprefix('input__'): value for key, value in sample.items() if key.startswith('input__')}
    try:
        start = time.perf_counter()
        actual = engine.run(feed)['velocity'].numpy(stream)
        elapsed = (time.perf_counter()-start)*1000
        expected = sample['output__velocity']
        np.testing.assert_allclose(actual, expected, atol=3e-4, rtol=3e-4)
        error = float(np.max(np.abs(actual-expected)))
        feed['guidance_gain'] = np.zeros(1, dtype=np.float32)
        feed['timestep'] = np.ones(1, dtype=np.float32)
        baseline = np.load(args.root/'onnx'/args.task/'expert_step.sample.npz')['output__velocity']
        np.testing.assert_allclose(engine.run(feed)['velocity'].numpy(stream), baseline, atol=3e-4, rtol=3e-4)
    finally:
        engine.close()
        check(cuda.cudaStreamDestroy(stream))
    path = args.root/'rtc_engine_validation.json'
    report = json.loads(path.read_text()) if path.exists() else {}
    report[args.task] = {'max_abs': error, 'single_step_cold_ms': elapsed, 'zero_guidance_passed': True}
    path.write_text(json.dumps(report, indent=2))
    print('Validated RTC engine:', args.task, report[args.task], flush=True)
    if args.replace:
        # Only the corresponding expert is replaced, after both comparisons pass.
        (args.root/'engines/fp32'/args.task/'expert_step.engine').unlink(missing_ok=True)
        graph = args.root/'onnx'/args.task/'expert_rtc_step.onnx'
        graph.unlink(missing_ok=True)  # Complete ONNX originals remain on the laptop.
        graph.with_name(graph.name+'.data').unlink(missing_ok=True)
        print('Replaced old expert; removed validated staging ONNX:', args.task, flush=True)


if __name__ == '__main__':
    main()
