"""Capture storage and chassis heartbeat regression tests."""

import cv2

from mlkdrg_control.capture_gui import DriveCommand, PhotoSession

import numpy as np

import pytest


def test_save_preserves_dimensions_and_rejects_repeated_or_old_frames(tmp_path):
    session = PhotoSession()
    frame = np.full((480, 640, 3), (30, 100, 200), dtype=np.uint8)
    path = session.save(tmp_path, 'mug', frame, 1, 10, now=11)
    assert path.parent == tmp_path / 'mug'
    assert cv2.imread(str(path)).shape == frame.shape
    with pytest.raises(ValueError, match='已经保存'):
        session.save(tmp_path, 'mug', frame, 1, 10, now=11)
    with pytest.raises(ValueError, match='过期'):
        session.save(tmp_path, 'mug', frame, 2, 10, now=13)
    with pytest.raises(ValueError):
        session.save(tmp_path, '../outside', frame, 2, 10, now=11)
    assert len(list(tmp_path.rglob('*.jpg'))) == 1


def test_failed_write_does_not_consume_sample(tmp_path, monkeypatch):
    session = PhotoSession()
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    with monkeypatch.context() as patch:
        patch.setattr(cv2, 'imencode', lambda *a: (False, None))
        with pytest.raises(ValueError, match='编码失败'):
            session.save(tmp_path, 'mug', frame, 1, 10, now=11)
    assert session.save(tmp_path, 'mug', frame, 1, 10, now=11).exists()


def test_drive_requires_enable_and_recent_heartbeat():
    command = DriveCommand()
    command.direction = (0.1, -0.1, 0.35)
    command.deadline = 10.3
    assert command.velocity(10) == (0, 0, 0)
    command.enabled = True
    assert command.velocity(10) == (0.1, -0.1, 0.35)
    assert command.velocity(10.31) == (0, 0, 0)
