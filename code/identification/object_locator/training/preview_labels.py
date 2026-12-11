"""Try the notebook's automatic labelling on this machine, before training.

Runs YOLO-World (same model and rules as train_custom_object.ipynb) on a
folder of photos and saves each photo with its boxes drawn, plus numbered
overview sheets of 20, so you can check the labels first. Needs
ultralytics; run it with ~/HCR_ws/label_venv from that folder (the
YOLO-World weights are cached there):

    cd ~/HCR_ws/label_venv
    # one object: photos in ~/photos/pill_bottle
    ./bin/python ../src/hcr_identification/code/identification/object_locator/training/preview_labels.py \\
        ~/photos --object pill_bottle="white plastic bottle"
    # several objects: one folder per object name under ~/photos
    ./bin/python ../src/hcr_identification/code/identification/object_locator/training/preview_labels.py \\
        ~/photos --object pill_bottle="white plastic bottle" \\
                 --object tv_remote="black tv remote"

Photos inside a folder named after an object are kept only if that object
is found in them; every photo is searched for every object.
"""

import argparse
from collections import Counter
import math
from pathlib import Path
import re

from PIL import Image, ImageDraw, ImageFont

EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
COLOURS = [(0, 255, 0), (255, 160, 0), (0, 200, 255), (255, 0, 255),
           (255, 255, 0), (0, 255, 160)]


def parse_objects(items):
    objects = {}
    for item in items:
        name, sep, description = item.partition('=')
        name, description = name.strip(), description.strip()
        if not sep or not description:
            raise ValueError(f'--object {item!r}: use NAME="description"')
        if not re.fullmatch(r'[A-Za-z0-9_-]+', name):
            raise ValueError(f'{name!r}: one word (letters, digits, _ or -)')
        objects[name] = description
    return objects


def find_photos(root, names):
    """Return [(path, own_object_or_None)] for every usable photo."""
    lower = {n.lower(): n for n in names}
    photos = []
    for path in sorted(root.rglob('*')):
        if (path.suffix.lower() not in EXTENSIONS or '_depth' in path.stem
                or path.name.startswith('.')):
            continue
        folders = path.relative_to(root).parts[:-1]
        if any(f.startswith('label_preview') or f == 'detections'
               for f in folders):
            continue  # previews, and frames saved by object_locator
        own = next((lower[f.lower()] for f in reversed(folders)
                    if f.lower() in lower), None)
        if own is None and root.name.lower() in lower:
            own = lower[root.name.lower()]
        photos.append((path, own))
    return photos


def iou(a, b):
    """Overlap of two (x, y, w, h) normalised boxes, 0 to 1."""
    ax0, ay0, ax1, ay1 = (a[0] - a[2] / 2, a[1] - a[3] / 2,
                          a[0] + a[2] / 2, a[1] + a[3] / 2)
    bx0, by0, bx1, by1 = (b[0] - b[2] / 2, b[1] - b[3] / 2,
                          b[0] + b[2] / 2, b[1] + b[3] / 2)
    inter = (max(0.0, min(ax1, bx1) - max(ax0, bx0))
             * max(0.0, min(ay1, by1) - max(ay0, by0)))
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def choose_boxes(detections, max_per_object):
    """Keep the best boxes per class, dropping cross-class duplicates.

    detections: [(class_id, conf, x, y, w, h)]. Returns the same shape.
    """
    kept = []
    per_class = Counter()
    for det in sorted(detections, key=lambda d: d[1], reverse=True):
        if per_class[det[0]] >= max_per_object:
            continue
        if any(k[0] != det[0] and iou(k[2:], det[2:]) > 0.7 for k in kept):
            continue  # same spot already claimed by a likelier object
        kept.append(det)
        per_class[det[0]] += 1
    return kept


def draw(path, boxes, names, note):
    image = Image.open(path).convert('RGB')
    width, height = image.size
    pen = ImageDraw.Draw(image)
    line = max(3, width // 200)
    font = ImageFont.load_default(size=max(16, width // 40))
    if note:
        pen.rectangle([0, 0, width - 1, height - 1], outline=(255, 0, 0),
                      width=line * 2)
        pen.text((10, 10), note, fill=(255, 0, 0), font=font)
    for cls, conf, x, y, w, h in boxes:
        colour = COLOURS[cls % len(COLOURS)]
        corners = [(x - w / 2) * width, (y - h / 2) * height,
                   (x + w / 2) * width, (y + h / 2) * height]
        pen.rectangle(corners, outline=colour, width=line)
        text = f'{names[cls]} {conf:.2f}' if len(names) > 1 else f'{conf:.2f}'
        pen.text((corners[0] + 4, max(corners[1] - font.size - 6, 2)),
                 text, fill=colour, font=font)
    return image


def save_sheets(images, output, per_sheet=20, columns=4, size=(480, 270)):
    font = ImageFont.load_default(size=40)
    sheets = []
    for start in range(0, len(images), per_sheet):
        chunk = images[start:start + per_sheet]
        rows = math.ceil(len(chunk) / columns)
        sheet = Image.new('RGB', (columns * size[0], rows * size[1]),
                          'white')
        for i, image in enumerate(chunk):
            thumb = image.resize(size)
            ImageDraw.Draw(thumb).text(
                (size[0] - 80, size[1] - 48), str(start + i + 1),
                fill=(255, 255, 0), font=font, stroke_width=3,
                stroke_fill=(0, 0, 0))
            sheet.paste(thumb, ((i % columns) * size[0],
                                (i // columns) * size[1]))
        path = output / f'sheet_{start + 1:03d}-{start + len(chunk):03d}.jpg'
        sheet.save(path, quality=85)
        sheets.append(path)
    return sheets


def main():
    parser = argparse.ArgumentParser(
        description='Preview automatic labels before training.')
    parser.add_argument('folder', help='photos, one sub-folder per object')
    parser.add_argument('--object', action='append', default=[],
                        metavar='NAME="description"',
                        help='object to label; repeat for several')
    parser.add_argument('-c', '--confidence', type=float, default=0.15,
                        help='minimum label confidence (notebook default)')
    parser.add_argument('-m', '--max-boxes', type=int, default=1,
                        help='boxes per object per photo (notebook default)')
    parser.add_argument('-o', '--output', default='',
                        help='default: <folder>/label_preview')
    parser.add_argument('--model', default='yolov8x-worldv2.pt')
    args = parser.parse_args()

    try:
        objects = parse_objects(args.object)
    except ValueError as exc:
        parser.error(str(exc))
    if not objects:
        parser.error('Give at least one --object NAME="description"')
    names = list(objects)
    root = Path(args.folder).expanduser()
    photos = find_photos(root, names)
    if not photos:
        parser.error(f'No photos in {root}')
    output = Path(args.output).expanduser() if args.output else (
        root / 'label_preview')
    output.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLOWorld
    labeller = YOLOWorld(args.model)
    labeller.set_classes([objects[n] for n in names])

    previews, kept, skipped = [], Counter(), []
    boxes_per_class = Counter()
    for index, (path, own) in enumerate(photos, 1):
        result = labeller.predict(str(path), conf=args.confidence,
                                  verbose=False)[0]
        detections = [
            (int(cls), conf, *xywh) for cls, conf, xywh in zip(
                result.boxes.cls.tolist(), result.boxes.conf.tolist(),
                result.boxes.xywhn.tolist())
        ]
        boxes = choose_boxes(detections, args.max_boxes)
        found = {b[0] for b in boxes}
        note = ''
        if own is not None and names.index(own) not in found:
            note = f'NO {own} FOUND - skipped'
        elif not boxes:
            note = 'NOTHING FOUND - skipped'
        if note:
            skipped.append(index)
        else:
            kept[own] += 1
            boxes_per_class.update(names[b[0]] for b in boxes)
        summary = ', '.join(f'{names[b[0]]} {b[1]:.2f}' for b in boxes)
        print(f'[{index}/{len(photos)}] {path.relative_to(root)}: '
              f'{summary or "none"}{"  (skipped)" if note else ""}')
        image = draw(path, boxes, names, note)
        image.save(output / f'{index:03d}_{path.stem}_boxed.jpg', quality=90)
        previews.append(image)

    sheets = save_sheets(previews, output)
    print(f'\nUsable for training: {len(photos) - len(skipped)} of '
          f'{len(photos)} photos')
    for name in names:
        print(f'  {name}: {boxes_per_class[name]} boxes')
    if skipped:
        print('Skipped photo numbers: ' + ', '.join(map(str, skipped)))
    print(f'Previews and sheets: {output}')
    for sheet in sheets:
        print(f'  {sheet.name}')


if __name__ == '__main__':
    main()
