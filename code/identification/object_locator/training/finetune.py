r"""
Label the robot's training photos and fine-tune the object detector.

The photos come from ``ros2 run mlkdrg_control auto_photo <object>`` (or
the console's photo button): one folder per object under
``~/HCR_ws/photos``. This script, run with the workspace venv::

    ~/HCR_ws/venv/bin/python \\
        ~/HCR_ws/src/HCR2026_MilkDragon/code/identification/object_locator/training/finetune.py

``--labeled-dataset /path/to/data.yaml`` includes reviewed YOLO annotations
without relabelling them and preserves their validation split. Identical raw
photos are skipped. Dataset class_descriptions override the text prompts and
prevent the old model from auto-labelling those classes on new photos.

1. **labels** every photo. The current model (``config/align_slots.yaml``)
   boxes the objects it already knows; YOLO-World, from a description of
   how the object looks, boxes the ones it does not know (and those the
   current model misses). A photo is kept only if its own object (its
   folder) is found in it.
2. writes **preview sheets** of the boxes to ``<work>/label_preview/``:
   look at them, and move photos with wrong boxes out of the photo
   folders (e.g. to ``~/HCR_ws/photos_discarded/``), then run it again.
3. **trains** YOLOv8n from the current model's weights on all objects
   (``--label-only`` stops before this), and saves
   ``<names>_best.pt`` to ``~/HCR_ws/models/``. ``--install`` also names
   it in ``config/align_slots.yaml`` so ``object_depth`` uses it at the
   next start.

Without an NVIDIA GPU, training runs on the CPU: about a minute per epoch
for a few hundred photos. ``--device 0`` uses the GPU (e.g. on the arm
Jetson, with its venv).
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preview_labels import choose_boxes, draw, find_photos, save_sheets  # noqa: E402,I100
from labeled_data import image_hash, load_labeled  # noqa: E402,I100

REPO = Path(__file__).resolve().parents[3]
SLOTS = REPO / 'config' / 'align_slots.yaml'
MODEL_DIRS = [Path('~/HCR_ws/models').expanduser(), REPO / 'identification' / 'models']

# What each object looks like, for YOLO-World. Say colour and material.
DESCRIPTIONS = {
    'pill_bottle': 'white plastic bottle with orange label',
    'cardboard_box': 'cardboard box',
    'dragon_drawing': 'yellow cartoon dragon picture',
    'trash_bin': 'rubbish bin',
}


def current_model():
    """Return the path of the model align_slots.yaml names, or None."""
    match = re.search(r'^model:\s*(\S+)', SLOTS.read_text(), re.M)
    if not match:
        return None
    for folder in MODEL_DIRS:
        if (folder / match.group(1)).is_file():
            return folder / match.group(1)
    return None


def install(model_path):
    """Name a model in align_slots.yaml (the top-level ``model:`` line)."""
    text = SLOTS.read_text()
    new = re.sub(r'^model:\s*\S+', f'model: {model_path.name}', text,
                 count=1, flags=re.M)
    SLOTS.write_text(new)


def parse_objects(items, folders):
    objects = {}
    for item in items:
        name, sep, description = item.partition('=')
        if not sep or not re.fullmatch(r'[a-z0-9_]+', name.strip()):
            raise ValueError(f'--object {item!r}: use name="description"')
        objects[name.strip()] = description.strip()
    for name in folders:
        if name not in objects:
            if name not in DESCRIPTIONS:
                raise ValueError(f'folder {name!r}: say what it looks like '
                                 f'with --object {name}="..."')
            objects[name] = DESCRIPTIONS[name]
    return objects


def label_photos(photos, names, base, known, load_world, args):
    """Return ``{path: [(cls, conf, x, y, w, h)]}`` and the skipped paths."""
    labels, skipped = {}, []
    world, world_names = None, []
    for index, (path, own) in enumerate(photos, 1):
        detections = []
        if known:
            result = base.predict(str(path), conf=args.known_conf,
                                  verbose=False)[0]
            for cls, conf, xywh in zip(result.boxes.cls.tolist(),
                                       result.boxes.conf.tolist(),
                                       result.boxes.xywhn.tolist()):
                name = known.get(int(cls))
                if name in names:
                    detections.append((names.index(name), conf, *xywh))
        found = {d[0] for d in detections}
        if (any(n not in known.values() for n in names)
                or (own is not None and names.index(own) not in found)):
            # Label new/changed classes in every image, including backgrounds
            # of another object's capture session.
            if world is None:
                world, world_names = load_world()
            result = world.predict(str(path), conf=args.confidence,
                                   verbose=False)[0]
            for cls, conf, xywh in zip(result.boxes.cls.tolist(),
                                       result.boxes.conf.tolist(),
                                       result.boxes.xywhn.tolist()):
                name = world_names[int(cls)]
                if name in names:
                    detections.append((names.index(name), conf, *xywh))
        boxes = choose_boxes(detections, 1)
        ok = bool(boxes) and (own is None
                              or names.index(own) in {b[0] for b in boxes})
        if ok:
            labels[path] = boxes
        else:
            skipped.append(path)
        summary = ', '.join(f'{names[b[0]]} {b[1]:.2f}' for b in boxes)
        print(f'[{index}/{len(photos)}] {path.parent.name}/{path.name}: '
              f'{summary or "none"}{"" if ok else "  (skipped)"}', flush=True)
    return labels, skipped


def write_dataset(labels, names, folder, preserved_splits=None, descriptions=None):
    preserved_splits = preserved_splits or {}
    items = sorted(p for p in labels if p not in preserved_splits)
    random.Random(42).shuffle(items)
    n_val = max(1, round(len(items) * 0.15)) if len(items) > 1 else 0
    groups = {'val': items[:n_val], 'train': items[n_val:]}
    for path, split in preserved_splits.items():
        groups[split].append(path)
    if not groups['train'] or not groups['val']:
        raise ValueError('Need both training and validation images')
    for split, paths in groups.items():
        (folder / 'images' / split).mkdir(parents=True)
        (folder / 'labels' / split).mkdir(parents=True)
        for i, path in enumerate(paths):
            stem = f'image_{i:05d}'
            shutil.copy(path, folder / 'images' / split / f'{stem}{path.suffix.lower()}')
            (folder / 'labels' / split / f'{stem}.txt').write_text(''.join(
                f'{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n'
                for cls, _, x, y, w, h in labels[path]))
    data = folder / 'data.yaml'
    config = {'path': str(folder), 'train': 'images/train',
              'val': 'images/val', 'names': names}
    if descriptions:
        config['class_descriptions'] = descriptions
    data.write_text(json.dumps(config, indent=2))
    return data, len(groups['train']), len(groups['val'])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    parser.add_argument('photos', nargs='?', default='~/HCR_ws/photos',
                        help='one folder per object (default: %(default)s)')
    parser.add_argument('--object', action='append', default=[],
                        metavar='name="description"',
                        help='how an object looks, for objects not in the '
                        f'built-in list ({", ".join(DESCRIPTIONS)})')
    parser.add_argument('--only', nargs='+', metavar='NAME',
                        help='use only these object folders')
    parser.add_argument('--base', default='', help='weights to start from '
                        '(default: the model in align_slots.yaml)')
    parser.add_argument('--confidence', type=float, default=0.15,
                        help='YOLO-World label confidence')
    parser.add_argument('--known-conf', type=float, default=0.4,
                        help='label confidence of the current model')
    parser.add_argument('--world', default='yolov8x-worldv2.pt')
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--imgsz', type=int, default=416,
                        help='416 suits the OAK-D')
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--device', default='', help='cpu, 0, ... '
                        '(default: the GPU if there is one)')
    parser.add_argument('--work', default='~/HCR_ws/finetune',
                        help='labels, previews and runs go here')
    parser.add_argument('--label-only', action='store_true',
                        help='prepare dataset and previews, do not train')
    parser.add_argument('--labeled-dataset', metavar='DATA_YAML',
                        help='merge reviewed YOLO data, preserving its labels '
                        'and train/val split; identical raw photos are skipped')
    parser.add_argument('--install', action='store_true',
                        help='name the new model in config/align_slots.yaml')
    args = parser.parse_args()

    old_names, reviewed, preserved_splits, descriptions = [], {}, {}, {}
    if args.labeled_dataset:
        try:
            old_names, reviewed, preserved_splits, descriptions = load_labeled(
                args.labeled_dataset)
        except (ValueError, OSError, KeyError) as exc:
            parser.error(str(exc))

    root = Path(args.photos).expanduser()
    folders = sorted(p.name for p in root.iterdir() if p.is_dir()
                     and re.fullmatch(r'[a-z0-9_]+', p.name)) if root.is_dir() else []
    if args.only:
        folders = [f for f in folders if f in args.only]
    if not folders and not reviewed:
        parser.error(f'no object folders in {root}: take photos with '
                     '"ros2 run mlkdrg_control auto_photo <object>" first')
    try:
        specs = [f'{name}={text}' for name, text in descriptions.items()]
        objects = parse_objects(specs + args.object, sorted(set(folders + old_names)))
    except ValueError as exc:
        parser.error(str(exc))
    names = old_names + [n for n in DESCRIPTIONS if n in objects and n not in old_names]
    names += sorted(n for n in objects if n not in names)
    photos = [(p, own) for p, own in find_photos(root, folders) if own]
    # Reviewed annotations take precedence over auto-labels of the same pixels.
    hashes = {image_hash(p) for p in reviewed}
    unique = []
    for path, own in photos:
        digest = image_hash(path)
        if digest not in hashes:
            unique.append((path, own))
            hashes.add(digest)
    photos = unique
    print(f'Reviewed images: {len(reviewed)}; new unique photos: {len(photos)}')
    print('Objects:', ', '.join(
        f'{n} ({sum(1 for _, o in photos if o == n)} new photos, "{objects[n]}")'
        for n in names))

    base_path = Path(args.base).expanduser() if args.base else current_model()
    base, known = None, {}
    if photos and base_path and base_path.is_file():
        from ultralytics import YOLO
        base = YOLO(str(base_path))
        known = {int(k): v for k, v in base.names.items()}
        # Described classes may have changed meaning (e.g. yellow -> purple).
        # Never transfer old predictions for them to new captures.
        overridden = set(descriptions) | {item.partition('=')[0].strip()
                                        for item in args.object}
        known = {k: v for k, v in known.items() if v not in overridden}
        print(f'Current model {base_path.name} knows: {", ".join(known.values())}')
    elif photos:
        print('No current model: YOLO-World labels everything')
    else:
        print('No new photos to label; retaining reviewed annotations')

    def load_world():
        from ultralytics import YOLOWorld
        # The objects the current model does not know; all if it knows all.
        world_names = [n for n in names if n not in known.values()] or names
        print(f'Loading YOLO-World ({args.world}) for: {", ".join(world_names)}')
        world = YOLOWorld(args.world)
        world.set_classes([objects[n] for n in world_names])
        return world, world_names

    run_name = f'{time.strftime("%Y%m%d_%H%M%S")}_{time.monotonic_ns()}'
    work = Path(args.work).expanduser() / run_name
    labels, skipped = label_photos(photos, names, base, known, load_world, args)
    labels.update(reviewed)
    counts = Counter(names[b[0]] for boxes in labels.values() for b in boxes)
    print(f'\nTotal labelled/reviewed images: {len(labels)}; '
          f'{len(skipped)} new photos skipped (own object not found)')
    for n in names:
        print(f'  {n}: {counts[n]} boxes')

    preview = work / 'label_preview'
    preview.mkdir(parents=True)
    preview_paths = list(reviewed) + [p for p, _ in photos]
    images = [draw(p, labels.get(p, []), names,
                   '' if p in labels else 'SKIPPED') for p in preview_paths]
    sheets = save_sheets(images, preview)
    (preview / 'photos.txt').write_text(''.join(
        f'{i}\t{p}\t{"skipped" if p not in labels else ""}\n'
        for i, p in enumerate(preview_paths, 1)))
    print(f'Preview: {len(sheets)} sheets in {preview} (numbers: photos.txt)')

    too_few = [n for n in names if counts[n] < 20]
    data, n_train, n_val = write_dataset(
        labels, names, work / 'dataset', preserved_splits, objects)
    print(f'Dataset: {n_train} train, {n_val} val -> {data}')
    if args.label_only:
        return
    if too_few:
        sys.exit(f'Too few labelled photos for {", ".join(too_few)} (< 20): '
                 'take more with auto_photo, or lower --confidence')

    from ultralytics import YOLO
    start = str(base_path) if base_path and base_path.is_file() else 'yolov8n.pt'
    model = YOLO(start)
    model.train(data=str(data), epochs=args.epochs, imgsz=args.imgsz,
                batch=args.batch, patience=20, device=args.device or None,
                project=str(work / 'runs'), name='train', exist_ok=True,
                verbose=False)
    best = work / 'runs' / 'train' / 'weights' / 'best.pt'
    metrics = YOLO(str(best)).val(data=str(data), imgsz=args.imgsz,
                                  verbose=False)
    print(f'\nValidation mAP50 {metrics.box.map50:.2f} (against the auto '
          'labels; above ~0.8 is good)')
    for i, n in enumerate(names):
        if i < len(metrics.box.ap50):
            print(f'  {n}: {metrics.box.ap50[i]:.2f}')

    out = MODEL_DIRS[0] / f'{"-".join(names)}_best.pt'
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.rename(out.with_name(f'{out.stem}.{time.strftime("%Y%m%d_%H%M%S")}.bak.pt'))
    shutil.copy(best, out)
    print(f'Model: {out}')
    if args.install:
        install(out)
        print(f'{SLOTS.name} now names {out.name}: object_depth uses it at the '
              'next start.sh')
    else:
        print(f'To use it: --install, or set "model: {out.name}" in {SLOTS}')


if __name__ == '__main__':
    main()
