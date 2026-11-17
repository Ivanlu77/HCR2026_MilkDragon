"""File naming for CapturePhoto, free of ROS and DepthAI."""

from datetime import datetime
from pathlib import Path
import re

_PREFIX = re.compile(r'[A-Za-z0-9_-]{1,64}')


def clean_prefix(prefix):
    """Return a safe file-name prefix, or raise ValueError."""
    prefix = prefix.strip() or 'photo'
    if not _PREFIX.fullmatch(prefix):
        raise ValueError(
            f'Prefix {prefix!r} may only use letters, digits, "-" and "_" '
            '(up to 64 characters)'
        )
    return prefix


def resolve_folder(folder, default):
    """Return the absolute folder to save into ("~" expanded)."""
    folder = folder.strip() or str(default)
    path = Path(folder).expanduser()
    if not path.is_absolute():
        raise ValueError(
            f'Folder {folder!r} must be an absolute path or start with ~'
        )
    return path


def photo_stem(folder, prefix, now=None):
    """Return a unique path stem like <folder>/mug_20261117_143005_123456."""
    now = now or datetime.now()
    stem = folder / f'{prefix}_{now.strftime("%Y%m%d_%H%M%S_%f")}'
    count = 1
    candidate = stem
    while candidate.with_name(candidate.name + '.png').exists():
        candidate = stem.with_name(f'{stem.name}_{count}')
        count += 1
    return candidate
