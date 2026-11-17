from datetime import datetime
from pathlib import Path

import pytest

from object_locator.photos import clean_prefix, photo_stem, resolve_folder

NOW = datetime(2026, 11, 17, 14, 30, 5, 123456)


def test_clean_prefix():
    assert clean_prefix('') == 'photo'
    assert clean_prefix(' mug_1 ') == 'mug_1'
    for bad in ('../x', 'a b', 'x/y', 'é', 'a' * 65):
        with pytest.raises(ValueError):
            clean_prefix(bad)


def test_resolve_folder(tmp_path):
    assert resolve_folder('', tmp_path) == tmp_path
    assert resolve_folder('~/shots', tmp_path) == Path.home() / 'shots'
    assert resolve_folder(str(tmp_path / 'a'), '/x') == tmp_path / 'a'
    with pytest.raises(ValueError):
        resolve_folder('relative/dir', tmp_path)


def test_photo_stem_is_unique(tmp_path):
    first = photo_stem(tmp_path, 'mug', NOW)
    assert first == tmp_path / 'mug_20261117_143005_123456'
    first.with_name(first.name + '.png').write_bytes(b'')
    second = photo_stem(tmp_path, 'mug', NOW)
    assert second == tmp_path / 'mug_20261117_143005_123456_1'
