"""Verify the deployment's ONNX, asset, and sample files against laptop hashes."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[5]/"deployment/smolvla")
    args = parser.parse_args()
    checksums = json.loads((args.root/'checksums.json').read_text())
    for name, expected in checksums.items():
        with (args.root/'onnx'/name).open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual != expected:
            raise RuntimeError(f'SHA256 mismatch: {name}')
    print(f'SHA256 verified: all {len(checksums)} files', flush=True)


if __name__ == '__main__':
    main()
