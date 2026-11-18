"""
Camera pictures for the console page. No ROS imports.

The page shows a camera as a JPEG it asks for a few times a second.
Compressed image topics already hold a JPEG; a raw ``sensor_msgs/Image``
is encoded here, with OpenCV if this Python has it.
"""

from pathlib import Path
import re
import time

# id -> (topic, 'raw' or 'compressed', what the page calls it)
SOURCES = {
    'detect': ('/object_depth/image', 'raw', 'Detections'),
    'rgb': ('/oak/rgb/image_raw', 'raw', 'Camera'),
    'head': ('/so101/head/image/compressed', 'compressed', 'Policy: head'),
    'wrist': ('/so101/wrist/image/compressed', 'compressed',
              'Policy: wrist'),
}
MAX_WIDTH = 960     # wider pictures are halved until they fit


def to_bgr(width, height, encoding, step, data):
    """
    Return a raw image as an OpenCV BGR (or mono) array, or None.

    Handles the 8-bit encodings the cameras publish: ``bgr8``, ``rgb8``,
    ``bgra8``, ``rgba8`` and ``mono8``.
    """
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    channels = {'bgr8': 3, 'rgb8': 3, 'bgra8': 4, 'rgba8': 4, 'mono8': 1}
    count = channels.get(str(encoding).lower())
    if count is None or width <= 0 or height <= 0 or step < width * count:
        return None
    flat = np.frombuffer(bytes(data), dtype=np.uint8)
    if flat.size < height * step:
        return None
    picture = flat[:height * step].reshape(height, step)[:, :width * count]
    picture = picture.reshape(height, width, count)
    name = str(encoding).lower()
    if name == 'rgb8':
        picture = cv2.cvtColor(picture, cv2.COLOR_RGB2BGR)
    elif name == 'rgba8':
        picture = cv2.cvtColor(picture, cv2.COLOR_RGBA2BGR)
    elif name == 'bgra8':
        picture = cv2.cvtColor(picture, cv2.COLOR_BGRA2BGR)
    elif name == 'mono8':
        picture = picture[:, :, 0]
    return picture


def to_jpeg(width, height, encoding, step, data, quality=70):
    """
    Return a raw image as JPEG bytes, or None if it cannot be encoded.

    Pictures wider than MAX_WIDTH are halved until they fit.
    """
    picture = to_bgr(width, height, encoding, step, data)
    if picture is None:
        return None
    import cv2
    while picture.shape[1] > MAX_WIDTH:
        picture = cv2.resize(
            picture, (picture.shape[1] // 2, picture.shape[0] // 2),
            interpolation=cv2.INTER_AREA)
    done, encoded = cv2.imencode(
        '.jpg', picture, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return encoded.tobytes() if done else None


# ---- training photos ----------------------------------------------------
# Photos taken from the page for training a detector: one folder per
# object under the photo root, as the training notebook wants them
# (identification/object_locator/training/train_custom_object.ipynb).

PHOTO_NAME = re.compile(r'^[a-z0-9_]{1,40}$')
PHOTO_SUFFIX = '.jpg'


def photo_object(name):
    """Return the object name for a photo folder; ValueError if unusable."""
    name = str(name or '').strip().lower()
    if not PHOTO_NAME.match(name):
        raise ValueError('object name: 1-40 of a-z, 0-9, _')
    return name


def save_photo(root, name, width, height, encoding, step, data, when=None):
    """
    Save a raw image at full size as ``<root>/<name>/<time>.jpg``.

    Returns the path, or None if the image cannot be encoded.
    """
    import cv2
    picture = to_bgr(width, height, encoding, step, data)
    if picture is None:
        return None
    folder = Path(root).expanduser() / photo_object(name)
    folder.mkdir(parents=True, exist_ok=True)
    when = time.time() if when is None else when
    stem = time.strftime('%Y%m%d_%H%M%S', time.localtime(when))
    stem += f'_{int(when * 1000) % 1000:03d}'
    path = folder / (stem + PHOTO_SUFFIX)
    number = 1
    while path.exists():
        path = folder / f'{stem}_{number}{PHOTO_SUFFIX}'
        number += 1
    if not cv2.imwrite(str(path), picture, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        return None
    return path


def photo_counts(root):
    """Return ``{object: number of photos}`` for every folder under root."""
    root = Path(root).expanduser()
    if not root.is_dir():
        return {}
    return {
        folder.name: sum(1 for f in folder.iterdir()
                         if f.suffix.lower() == PHOTO_SUFFIX)
        for folder in sorted(root.iterdir())
        if folder.is_dir() and PHOTO_NAME.match(folder.name)
    }
