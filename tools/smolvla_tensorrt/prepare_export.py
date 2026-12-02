"""Download the pinned backbone configuration/processor, without model weights."""
import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path,
                        default=Path(__file__).resolve().parents[4]/'deployment/smolvla')
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    snapshot = snapshot_download(
        'HuggingFaceTB/SmolVLM2-500M-Video-Instruct',
        revision='4cde9d208e19519c36917aa170fffc7e381aa0ad',
        cache_dir=args.root/'hf_cache/hub',
        allow_patterns=['*.json', '*.jinja', '*.model', '*.txt'])
    (args.root/'base_config_path.txt').write_text(str(Path(snapshot).resolve())+'\n')
    print('Backbone configuration:', snapshot)


if __name__ == '__main__':
    main()
