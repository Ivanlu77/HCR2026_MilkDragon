"""Reviewed annotations and held-out images survive combined training."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

TRAINING = Path(__file__).resolve().parents[1] / 'identification/object_locator/training'
SPEC = importlib.util.spec_from_file_location('combined_finetune', TRAINING / 'finetune.py')
finetune = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(finetune)
from labeled_data import load_labeled  # noqa: E402


def make_dataset(root):
    for split, content in [('train', b'train image'), ('val', b'val image')]:
        (root / 'images' / split).mkdir(parents=True)
        (root / 'labels' / split).mkdir(parents=True)
        (root / 'images' / split / 'image.jpg').write_bytes(content)
        (root / 'labels' / split / 'image.txt').write_text('0 0.5 0.5 0.2 0.2\n')
    config = root / 'data.yaml'
    config.write_text(json.dumps({'path': '.', 'train': 'images/train',
                                 'val': 'images/val', 'names': {'0': 'pill_bottle'},
                                 'class_descriptions': {'pill_bottle': 'purple bottle'}}))
    return config


def test_preserves_splits_labels_backgrounds_and_adds_new_classes(tmp_path):
    config = make_dataset(tmp_path / 'source')
    (config.parent / 'labels/val/image.txt').write_text('')
    names, labels, splits, descriptions = load_labeled(config)
    assert descriptions == {'pill_bottle': 'purple bottle'}
    fresh = tmp_path / 'new.jpg'
    fresh.write_bytes(b'new picture')
    names.append('trash_bin')
    labels[fresh] = [(1, 0.9, 0.4, 0.5, 0.3, 0.4)]
    output = tmp_path / 'combined'
    data, train, val = finetune.write_dataset(labels, names, output, splits)
    assert (train, val) == (2, 1)
    assert json.loads(data.read_text())['names'] == ['pill_bottle', 'trash_bin']
    assert [p.read_bytes() for p in (output / 'images/val').iterdir()] == [b'val image']
    assert next((output / 'labels/val').iterdir()).read_text() == ''
    annotations = ''.join(p.read_text() for p in (output / 'labels/train').iterdir())
    assert '1 0.400000 0.500000 0.300000 0.400000' in annotations
    assert '0 0.500000 0.500000 0.200000 0.200000' in annotations


def test_identical_train_val_image_keeps_validation_copy(tmp_path):
    config = make_dataset(tmp_path)
    duplicate = tmp_path / 'images/train/duplicate.jpg'
    duplicate.write_bytes((tmp_path / 'images/val/image.jpg').read_bytes())
    annotation = tmp_path / 'labels/train/duplicate.txt'
    annotation.write_text('0 0.5 0.5 0.2 0.2\n')
    _, labels, splits, _ = load_labeled(config)
    assert len(labels) == 2
    assert duplicate not in labels
    assert sorted(splits.values()) == ['train', 'val']
    annotation.write_text('0 0.5 0.5 0.1 0.1\n')
    with pytest.raises(ValueError, match='Conflicting labels'):
        load_labeled(config)


@pytest.mark.parametrize('annotation', ['missing', '5 0.5 0.5 0.2 0.2',
                                       '0 nan 0.5 0.2 0.2', '0 0.5 0.5 -0.1 0.2'])
def test_rejects_missing_or_invalid_annotation(tmp_path, annotation):
    config = make_dataset(tmp_path)
    path = tmp_path / 'labels/train/image.txt'
    if annotation == 'missing':
        path.unlink()
    else:
        path.write_text(annotation)
    with pytest.raises(ValueError):
        load_labeled(config)


def test_new_purple_class_is_labelled_in_another_objects_photo(tmp_path):
    class Values:
        def __init__(self, values):
            self.values = values

        def tolist(self):
            return self.values

    class Model:
        def __init__(self, x):
            self.x = x

        def predict(self, *args, **kwargs):
            boxes = SimpleNamespace(cls=Values([0]), conf=Values([0.9]),
                                    xywhn=Values([[self.x, 0.5, 0.2, 0.2]]))
            return [SimpleNamespace(boxes=boxes)]

    path = tmp_path / 'box_photo.jpg'
    options = SimpleNamespace(known_conf=0.4, confidence=0.15)
    labels, skipped = finetune.label_photos(
        [(path, 'cardboard_box')], ['pill_bottle', 'cardboard_box'],
        Model(0.2), {0: 'cardboard_box'},
        lambda: (Model(0.8), ['pill_bottle']), options)
    assert {b[0] for b in labels[path]} == {0, 1}
    assert skipped == []
