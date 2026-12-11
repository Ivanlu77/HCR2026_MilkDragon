"""Install and choose detection models for object_locator (no DepthAI).

Custom models are Luxonis NN Archives (the file the training notebook
downloads, e.g. ``mug_oak.tar.xz``). A tools.luxonis.com ``result.zip``
(an RVC2 .blob plus its DepthAI v2 .json) is wrapped into one on install.
Installed ones live in MODELS_DIR, and the ``current`` symlink there names
the one the node loads when its ``model`` parameter is ``auto``.

MODELS_DIR is the repository's ``identification/models/`` folder, so trained
models are committed with the code. It is found next to this package's
source, which works with ``colcon build --symlink-install``. Set
``OBJECT_LOCATOR_MODELS_DIR`` to use another folder. Without either,
``~/.local/share/object_locator/models`` is used.
"""

import io
import json
import os
from pathlib import Path
import shutil
import tarfile
import zipfile

REPO_MODELS_DIR = Path(__file__).resolve().parents[2] / 'models'
FALLBACK_MODELS_DIR = (
    Path.home() / '.local' / 'share' / 'object_locator' / 'models')


def default_models_dir():
    """Return the folder models are installed into and loaded from."""
    override = os.environ.get('OBJECT_LOCATOR_MODELS_DIR', '').strip()
    if override:
        return Path(override).expanduser()
    if REPO_MODELS_DIR.is_dir():
        return REPO_MODELS_DIR
    return FALLBACK_MODELS_DIR


MODELS_DIR = default_models_dir()
DEFAULT_ZOO_MODEL = 'yolov6-nano'
ARCHIVE_SUFFIXES = ('.tar.xz', '.tar.gz', '.tgz', '.tar')


def is_archive_name(name):
    """Return True if a file name looks like an NN Archive."""
    return str(name).lower().endswith(ARCHIVE_SUFFIXES)


def archive_classes(path):
    """Return the class names stored in an NN Archive's config.json.

    Raises ValueError if the file is not a readable NN Archive.
    """
    try:
        with tarfile.open(path) as archive:
            member = next(
                (m for m in archive.getmembers()
                 if Path(m.name).name == 'config.json'),
                None,
            )
            if member is None:
                raise ValueError(f'{path} has no config.json; not an NN Archive')
            config = json.load(archive.extractfile(member))
    except (tarfile.TarError, OSError, json.JSONDecodeError) as exc:
        raise ValueError(f'Cannot read NN Archive {path}: {exc}') from exc

    classes = []
    for head in config.get('model', {}).get('heads', []):
        classes.extend(head.get('metadata', {}).get('classes') or [])
    return [str(name) for name in classes]


def archive_config_from_blob_json(blob_json, blob_name):
    """Build an NN Archive config.json for a tools.luxonis.com RVC2 blob.

    blob_json is the DepthAI v2 JSON from tools.luxonis.com (``nn_config``
    with ``NN_family: YOLO``). Only anchor-free YOLO exports (YOLOv6 R2+,
    YOLOv8, YOLO11) are supported: they produce the three standard
    ``output{1,2,3}_yolov6r2`` heads at strides 8, 16 and 32.
    """
    nn = blob_json.get('nn_config', {})
    meta = nn.get('NN_specific_metadata', {})
    labels = [str(n) for n in blob_json.get('mappings', {}).get('labels', [])]
    if str(nn.get('NN_family', '')).upper() != 'YOLO':
        raise ValueError('Only YOLO detection models are supported')
    if meta.get('anchors'):
        raise ValueError(
            'Anchor-based YOLO (v5/v7) exports are not supported; train '
            'YOLOv8 (the notebook default)'
        )
    try:
        width, height = (int(v) for v in
                         str(nn['input_size']).lower().split('x'))
    except (KeyError, ValueError) as exc:
        raise ValueError('input_size must look like "416x416"') from exc
    n_classes = int(meta.get('classes', len(labels)))
    if not labels:
        labels = [f'class_{i}' for i in range(n_classes)]
    if len(labels) != n_classes or n_classes < 1:
        raise ValueError(
            f'{n_classes} classes but {len(labels)} label names'
        )

    outputs = []
    for index, stride in enumerate((8, 16, 32), 1):
        if height % stride or width % stride:
            raise ValueError(f'Input {width}x{height} is not a multiple of 32')
        outputs.append({
            'name': f'output{index}_yolov6r2',
            'dtype': 'float16',
            'shape': [1, 5 + n_classes, height // stride, width // stride],
            'layout': 'NCDE',
        })
    names = [o['name'] for o in outputs]
    return {
        'config_version': '1.0',
        'model': {
            'metadata': {
                'name': Path(blob_name).stem,
                'path': Path(blob_name).name,
                'precision': 'float16',
            },
            # tools.luxonis.com folds scaling and BGR order into the blob,
            # like the zoo models: feed it BGR planar uint8 as is.
            'inputs': [{
                'name': 'images',
                'dtype': 'uint8',
                'input_type': 'image',
                'shape': [1, 3, height, width],
                'layout': 'NCHW',
                'preprocessing': {
                    'mean': [0.0, 0.0, 0.0],
                    'scale': [1.0, 1.0, 1.0],
                    'reverse_channels': False,
                    'interleaved_to_planar': False,
                    'dai_type': 'BGR888p',
                },
            }],
            'outputs': outputs,
            'heads': [{
                'name': None,
                'parser': 'YOLO',
                'metadata': {
                    'postprocessor_path': None,
                    'classes': labels,
                    'n_classes': n_classes,
                    'is_softmax': None,
                    'iou_threshold': float(meta.get('iou_threshold', 0.5)),
                    'conf_threshold': float(
                        meta.get('confidence_threshold', 0.5)),
                    'max_det': 300,
                    'anchors': None,
                    'yolo_outputs': names,
                    'mask_outputs': None,
                    'protos_outputs': None,
                    'keypoints_outputs': None,
                    'angles_outputs': None,
                    'subtype': 'yolov6r2',
                    'n_prototypes': None,
                    'n_keypoints': None,
                },
                'outputs': names,
            }],
        },
    }


def _archive_from_blob_zip(bundle, zip_path, destination):
    """Wrap a tools.luxonis.com result.zip (blob + json) as an NN Archive."""
    names = bundle.namelist()
    blobs = [n for n in names if n.lower().endswith('.blob')]
    configs = [n for n in names if n.lower().endswith('.json')]
    if len(blobs) != 1 or len(configs) != 1:
        raise ValueError(
            f'{zip_path} has no NN Archive (.tar.xz) and is not a '
            'tools.luxonis.com result (one .blob and one .json)'
        )
    try:
        blob_json = json.loads(bundle.read(configs[0]))
    except json.JSONDecodeError as exc:
        raise ValueError(f'{configs[0]} is not valid JSON: {exc}') from exc
    blob_name = Path(blobs[0]).name
    config = archive_config_from_blob_json(blob_json, blob_name)

    labels = config['model']['heads'][0]['metadata']['classes']
    stem = '-'.join(labels) if len('-'.join(labels)) <= 60 else (
        Path(zip_path).stem)
    target = destination / f'{stem}_oak.tar.xz'
    config_bytes = json.dumps(config, indent=2).encode()
    blob_bytes = bundle.read(blobs[0])
    with tarfile.open(target, 'w:xz') as archive:
        for name, data in (('config.json', config_bytes),
                           (blob_name, blob_bytes)):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return target


def _extract_from_zip(zip_path, destination):
    """Get an NN Archive from a zip: one inside it, or built from a blob."""
    with zipfile.ZipFile(zip_path) as bundle:
        names = [n for n in bundle.namelist() if is_archive_name(n)]
        if len(names) > 1:
            raise ValueError(
                f'{zip_path} contains {len(names)} NN Archives; expected one'
            )
        if not names:
            return _archive_from_blob_zip(bundle, zip_path, destination)
        target = destination / Path(names[0]).name
        with bundle.open(names[0]) as source, open(target, 'wb') as out:
            shutil.copyfileobj(source, out)
    return target


def install(source, models_dir=MODELS_DIR):
    """Copy an NN Archive (or a zip holding one) in and make it current.

    Returns (installed_path, class_names).
    """
    source = Path(source).expanduser()
    if not source.is_file():
        raise ValueError(f'No such file: {source}')
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    if source.suffix.lower() == '.zip':
        installed = _extract_from_zip(source, models_dir)
    elif is_archive_name(source.name):
        installed = models_dir / source.name
        if source.resolve() != installed.resolve():
            shutil.copy2(source, installed)
    else:
        raise ValueError(
            f'{source.name}: expected an NN Archive (.tar.xz) or a .zip '
            'containing one'
        )

    try:
        classes = archive_classes(installed)
    except ValueError:
        installed.unlink(missing_ok=True)
        raise
    set_current(installed.name, models_dir)
    return installed, classes


def installed_models(models_dir=MODELS_DIR):
    """Return installed archive file names, sorted."""
    models_dir = Path(models_dir)
    if not models_dir.is_dir():
        return []
    return sorted(p.name for p in models_dir.iterdir()
                  if p.is_file() and not p.is_symlink()
                  and is_archive_name(p.name))


def set_current(name, models_dir=MODELS_DIR):
    """Point the ``current`` symlink at an installed archive."""
    models_dir = Path(models_dir)
    target = models_dir / name
    if not target.is_file():
        raise ValueError(f'{name} is not installed in {models_dir}')
    link = models_dir / 'current'
    link.unlink(missing_ok=True)
    link.symlink_to(name)


def clear_current(models_dir=MODELS_DIR):
    """Go back to the default model zoo model."""
    (Path(models_dir) / 'current').unlink(missing_ok=True)


def current_model(models_dir=MODELS_DIR):
    """Return the installed current archive path, or None."""
    link = Path(models_dir) / 'current'
    if link.is_symlink() and link.resolve().is_file():
        return link.resolve()
    return None


def resolve_model(value, models_dir=MODELS_DIR):
    """Decide what the node should load.

    Returns ('archive', Path) for a local NN Archive or ('zoo', name) for a
    Luxonis model zoo model. ``auto`` means the installed current model if
    there is one, otherwise the default zoo model.
    """
    value = str(value).strip()
    if value in ('', 'auto'):
        current = current_model(models_dir)
        if current is not None:
            return 'archive', current
        return 'zoo', DEFAULT_ZOO_MODEL
    path = Path(value).expanduser()
    if is_archive_name(value) or path.is_file():
        if not path.is_file():
            raise ValueError(f'Model file not found: {path}')
        return 'archive', path
    return 'zoo', value
