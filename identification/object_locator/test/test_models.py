import io
import json
import tarfile
import zipfile

import pytest

from object_locator import models


def make_archive(path, classes=('mug',)):
    """Write a minimal NN Archive with a config.json listing classes."""
    config = {'model': {'heads': [{'metadata': {'classes': list(classes)}}]}}
    data = json.dumps(config).encode()
    with tarfile.open(path, 'w:xz') as archive:
        info = tarfile.TarInfo('config.json')
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))
    return path


def test_auto_without_install_uses_zoo(tmp_path):
    assert models.resolve_model('auto', tmp_path) == (
        'zoo', models.DEFAULT_ZOO_MODEL)
    assert models.resolve_model('', tmp_path)[0] == 'zoo'


def test_install_makes_it_current(tmp_path):
    source = make_archive(tmp_path / 'mug_oak.tar.xz')
    store = tmp_path / 'store'
    installed, classes = models.install(source, store)
    assert classes == ['mug']
    assert installed == store / 'mug_oak.tar.xz'
    assert models.resolve_model('auto', store) == ('archive', installed)
    assert models.installed_models(store) == ['mug_oak.tar.xz']


def test_install_from_zip(tmp_path):
    archive = make_archive(tmp_path / 'cup_oak.tar.xz', ['cup'])
    bundle = tmp_path / 'download.zip'
    with zipfile.ZipFile(bundle, 'w') as z:
        z.write(archive, 'nested/cup_oak.tar.xz')
    installed, classes = models.install(bundle, tmp_path / 'store')
    assert installed.name == 'cup_oak.tar.xz'
    assert classes == ['cup']


def test_switch_and_default(tmp_path):
    store = tmp_path / 'store'
    models.install(make_archive(tmp_path / 'a.tar.xz', ['a']), store)
    models.install(make_archive(tmp_path / 'b.tar.xz', ['b']), store)
    assert models.current_model(store).name == 'b.tar.xz'
    models.set_current('a.tar.xz', store)
    assert models.current_model(store).name == 'a.tar.xz'
    models.clear_current(store)
    assert models.resolve_model('auto', store)[0] == 'zoo'


def test_rejects_non_archive(tmp_path):
    bad = tmp_path / 'photo.jpg'
    bad.write_bytes(b'not a model')
    with pytest.raises(ValueError):
        models.install(bad, tmp_path / 'store')


def test_rejects_archive_without_config(tmp_path):
    bad = tmp_path / 'bad.tar.xz'
    with tarfile.open(bad, 'w:xz'):
        pass
    store = tmp_path / 'store'
    with pytest.raises(ValueError):
        models.install(bad, store)
    assert models.installed_models(store) == []
    assert models.current_model(store) is None


def test_explicit_values(tmp_path):
    archive = make_archive(tmp_path / 'm.tar.xz')
    assert models.resolve_model(str(archive), tmp_path) == ('archive', archive)
    assert models.resolve_model('yolov6-nano', tmp_path) == (
        'zoo', 'yolov6-nano')
    with pytest.raises(ValueError):
        models.resolve_model(str(tmp_path / 'missing.tar.xz'), tmp_path)


def make_blob_zip(path, labels=('pill_bottle',), anchors=()):
    """Write a tools.luxonis.com style result.zip (blob + DepthAI v2 json)."""
    blob_json = {
        'model': {'xml': 'best.xml', 'bin': 'best.bin'},
        'nn_config': {
            'output_format': 'detection', 'NN_family': 'YOLO',
            'input_size': '416x416',
            'NN_specific_metadata': {
                'classes': len(labels), 'coordinates': 4,
                'anchors': list(anchors), 'anchor_masks': {},
                'iou_threshold': 0.5, 'confidence_threshold': 0.5,
            },
        },
        'mappings': {'labels': list(labels)},
        'version': 1,
    }
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('best-simplified.onnx', b'onnx')
        z.writestr('best_openvino_2022.1_6shave.blob', b'blob-bytes')
        z.writestr('best.json', json.dumps(blob_json))
    return path


def test_install_tools_luxonis_result_zip(tmp_path):
    bundle = make_blob_zip(tmp_path / 'result.zip')
    installed, classes = models.install(bundle, tmp_path / 'store')
    assert installed.name == 'pill_bottle_oak.tar.xz'
    assert classes == ['pill_bottle']
    with tarfile.open(installed) as archive:
        names = sorted(archive.getnames())
        config = json.load(archive.extractfile('config.json'))
        blob = archive.extractfile('best_openvino_2022.1_6shave.blob').read()
    assert names == ['best_openvino_2022.1_6shave.blob', 'config.json']
    assert blob == b'blob-bytes'
    model = config['model']
    assert model['metadata']['path'] == 'best_openvino_2022.1_6shave.blob'
    assert model['inputs'][0]['shape'] == [1, 3, 416, 416]
    assert [o['shape'] for o in model['outputs']] == [
        [1, 6, 52, 52], [1, 6, 26, 26], [1, 6, 13, 13]]
    assert model['heads'][0]['metadata']['n_classes'] == 1


def test_blob_zip_two_classes_named_after_both(tmp_path):
    bundle = make_blob_zip(tmp_path / 'result.zip', ['pill_bottle', 'remote'])
    installed, classes = models.install(bundle, tmp_path / 'store')
    assert installed.name == 'pill_bottle-remote_oak.tar.xz'
    assert classes == ['pill_bottle', 'remote']


def test_blob_zip_rejects_anchor_models(tmp_path):
    bundle = make_blob_zip(tmp_path / 'r.zip', anchors=[10, 13, 16, 30])
    with pytest.raises(ValueError, match='Anchor'):
        models.install(bundle, tmp_path / 'store')


def test_zip_with_nothing_usable(tmp_path):
    bundle = tmp_path / 'junk.zip'
    with zipfile.ZipFile(bundle, 'w') as z:
        z.writestr('notes.txt', 'hello')
    with pytest.raises(ValueError, match='tools.luxonis.com'):
        models.install(bundle, tmp_path / 'store')


def test_models_dir_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv('OBJECT_LOCATOR_MODELS_DIR', str(tmp_path))
    assert models.default_models_dir() == tmp_path


def test_models_dir_prefers_repo_folder(tmp_path, monkeypatch):
    monkeypatch.delenv('OBJECT_LOCATOR_MODELS_DIR', raising=False)
    monkeypatch.setattr(models, 'REPO_MODELS_DIR', tmp_path)
    assert models.default_models_dir() == tmp_path
    monkeypatch.setattr(models, 'REPO_MODELS_DIR', tmp_path / 'missing')
    assert models.default_models_dir() == models.FALLBACK_MODELS_DIR
