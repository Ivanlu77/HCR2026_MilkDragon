"""Load reviewed YOLO detection data without regenerating its annotations."""

import hashlib
import math
from pathlib import Path

import yaml

from preview_labels import EXTENSIONS


def image_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_labeled(config_path):
    """Return class names, boxes, original splits and class descriptions.

    Supports the images/train, images/val layout produced by this project.
    Missing label files are errors; empty files are reviewed background images.
    Exact duplicates retain the validation copy. Conflicting labels are errors.
    """
    config_path = Path(config_path).expanduser().resolve()
    config = yaml.safe_load(config_path.read_text())
    names = config['names']
    if isinstance(names, dict):
        indexed = {int(k): v for k, v in names.items()}
        if sorted(indexed) != list(range(len(indexed))):
            raise ValueError('Class IDs must start at 0 and be contiguous')
        names = [indexed[k] for k in range(len(indexed))]
    if not isinstance(names, list) or not names or len(set(names)) != len(names):
        raise ValueError('names must contain unique class names')
    root = Path(config.get('path', '.')).expanduser()
    if not root.is_absolute():
        root = config_path.parent / root
    labels, splits, hashes = {}, {}, {}
    for split in ('val', 'train'):
        relative = config[split]
        if not isinstance(relative, str):
            raise ValueError('Dataset split must be an image directory')
        folder = root / relative
        if not folder.is_dir() or folder.parent.name != 'images':
            raise ValueError(f'Expected an images/<split> directory: {folder}')
        label_dir = folder.parent.parent / 'labels' / folder.name
        for image in sorted(folder.rglob('*')):
            if image.suffix.lower() not in EXTENSIONS or not image.is_file():
                continue
            label = label_dir / image.relative_to(folder).with_suffix('.txt')
            if not label.is_file():
                raise ValueError(f'Missing annotation: {label}')
            boxes = []
            for line in label.read_text().splitlines():
                if not line.strip():
                    continue
                fields = line.split()
                try:
                    cls = int(fields[0])
                    x, y, w, h = map(float, fields[1:])
                    if not (0 <= cls < len(names)
                            and all(math.isfinite(v) and 0 <= v <= 1
                                    for v in (x, y, w, h)) and w > 0 and h > 0):
                        raise ValueError('Invalid class or coordinates')
                except (ValueError, IndexError) as exc:
                    raise ValueError(f'Invalid detection label: {label}: {line}') from exc
                boxes.append((cls, 1.0, x, y, w, h))
            digest = image_hash(image)
            if digest in hashes:
                if sorted(labels[hashes[digest]]) != sorted(boxes):
                    raise ValueError(f'Conflicting labels for identical image: {image}')
                continue
            hashes[digest] = image
            labels[image] = boxes
            splits[image] = split
    if not any(s == 'train' for s in splits.values()):
        raise ValueError('No training images in labeled dataset')
    if not any(s == 'val' for s in splits.values()):
        raise ValueError('No validation images in labeled dataset')
    return names, labels, splits, config.get('class_descriptions', {})
