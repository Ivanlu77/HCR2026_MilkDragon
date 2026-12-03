"""Run on the target Jetson; build each engine in a separate process."""
import argparse
import json
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[4]/"deployment/smolvla")
    parser.add_argument('--precision', choices=['fp32', 'fp16'], default='fp32')
    parser.add_argument('--workspace-mib', type=int, default=512)
    parser.add_argument('--rtc', action='store_true', help='Build exact-VJP RTC expert engines')
    parser.add_argument('--only', nargs='*', help='Relative ONNX paths, e.g. bin/state_proj.onnx')
    args = parser.parse_args()
    if args.rtc and args.precision != 'fp32':
        parser.error('RTC engines are validated only in FP32')
    manifest = json.loads((args.root/'onnx/manifest.json').read_text())
    paths = ['shared/vision.onnx', 'shared/prefill.onnx']
    expert_name = 'expert_rtc_step' if args.rtc else 'expert_step'
    paths += [f'{task}/{part}.onnx' for task in manifest['tasks'] for part in ['state_proj', expert_name]]
    if args.only:
        assert set(args.only) <= set(paths)
        paths = args.only
    for relative in paths:
        source = args.root/'onnx'/relative
        output = (args.root/'engines'/args.precision/relative).with_suffix('.engine')
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists() and output.stat().st_mtime >= source.stat().st_mtime:
            print('Already built:', output, flush=True)
            continue
        temporary = output.with_suffix('.engine.pending')
        command = ['trtexec', f'--onnx={source}', f'--saveEngine={temporary}', '--skipInference',
                   '--noTF32', f'--memPoolSize=workspace:{args.workspace_mib}',
                   '--builderOptimizationLevel=1',
                   f'--timingCacheFile={args.root / "engines" / (args.precision+".timing.cache")}']
        if args.precision == 'fp16':
            command += ['--fp16']
        log = output.with_suffix('.build.log')
        print('Building:', relative, args.precision, 'log:', log, flush=True)
        with log.open('w') as stream:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            print(log.read_text()[-12000:], flush=True)
            raise SystemExit(result.returncode)
        temporary.replace(output)
        print('Built:', output, output.stat().st_size, 'bytes', flush=True)


if __name__ == '__main__':
    main()
