"""TensorRT offline CLI using arm_station's shared resident runtime."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

# The deployment folder and repository live in the same HCR workspace.
source = Path(__file__).resolve().parents[2]/'arm_station'
if source.is_dir():
    sys.path.insert(0, str(source))
from commands.smolvla_trt_runtime import Buffer, Engine, SmolVLARuntime, check, cuda


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[4]/"deployment/smolvla")
    parser.add_argument('--precision', choices=['fp32', 'fp16'], default='fp32')
    parser.add_argument('--tasks', nargs='+', default=['bin', 'box', 'light', 'table'])
    parser.add_argument('--repeat', type=int, default=3)
    parser.add_argument('--atol', type=float, default=0.002)
    parser.add_argument('--rtol', type=float, default=0.002)
    args = parser.parse_args()
    runtime = SmolVLARuntime(args.root, args.precision)
    report = {}
    try:
        for task in args.tasks:
            runtime.select_task(task)
            sample = dict(np.load(args.root/'onnx'/task/'full_chunk.sample.npz'))
            expected = sample.pop('expected_actions')
            times = []
            for i in range(args.repeat+1):
                start = time.perf_counter()
                result = runtime.predict(task, **sample)
                if i:
                    times.append((time.perf_counter()-start)*1000)
                np.testing.assert_allclose(result, expected, atol=args.atol, rtol=args.rtol,
                                           err_msg=task+' full action chunk')
            error = result.astype(np.float64)-expected
            free_bytes, total_bytes = check(cuda.cudaMemGetInfo())
            report[task] = {'max_abs': float(np.max(np.abs(error))),
                            'rmse': float(np.sqrt(np.mean(error**2))),
                            'latency_ms': times, 'p50_ms': float(np.median(times)),
                            'p95_ms': float(np.percentile(times, 95)),
                            'device_free_bytes': free_bytes, 'device_total_bytes': total_bytes}
            print(task, report[task], flush=True)
    finally:
        runtime.close()
        destination = args.root/f'trt_validation_{args.precision}.json'
        destination.write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
