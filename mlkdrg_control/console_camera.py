"""
Camera pictures for the console page. No ROS imports.

The page shows a camera as a JPEG it asks for a few times a second.
Compressed image topics already hold a JPEG; a raw ``sensor_msgs/Image``
is encoded here, with OpenCV if this Python has it.
"""

# id -> (topic, 'raw' or 'compressed', what the page calls it)
SOURCES = {
    'detect': ('/object_depth/image', 'raw', 'Detections'),
    'rgb': ('/oak/rgb/image_raw', 'raw', 'Camera'),
    'head': ('/so101/head/image/compressed', 'compressed', 'Policy: head'),
    'wrist': ('/so101/wrist/image/compressed', 'compressed',
              'Policy: wrist'),
}
MAX_WIDTH = 960     # wider pictures are halved until they fit


def to_jpeg(width, height, encoding, step, data, quality=70):
    """
    Return a raw image as JPEG bytes, or None if it cannot be encoded.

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
    while picture.shape[1] > MAX_WIDTH:
        picture = cv2.resize(
            picture, (picture.shape[1] // 2, picture.shape[0] // 2),
            interpolation=cv2.INTER_AREA)
    done, encoded = cv2.imencode(
        '.jpg', picture, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return encoded.tobytes() if done else None
