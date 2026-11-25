"""Tests for the saved per-wake-word thresholds."""

import json

from mlkdrg_control import wake_thresholds


def test_defaults_without_a_file(tmp_path):
    values = wake_thresholds.load(tmp_path / 'none.json')
    assert values == {'milk_dragon': wake_thresholds.DEFAULT,
                      'nailong': wake_thresholds.DEFAULT}


def test_save_then_load(tmp_path):
    path = tmp_path / 'wake.json'
    saved = wake_thresholds.save({'milk_dragon': 0.42, 'nailong': 0.66},
                                 path)
    assert saved == {'milk_dragon': 0.42, 'nailong': 0.66}
    assert wake_thresholds.load(path) == saved


def test_load_clamps_and_skips_bad_values(tmp_path):
    path = tmp_path / 'wake.json'
    path.write_text(json.dumps({'milk_dragon': 5, 'nailong': 'x'}))
    assert wake_thresholds.load(path) == {
        'milk_dragon': wake_thresholds.HIGH,
        'nailong': wake_thresholds.DEFAULT}


def test_broken_file_gives_defaults(tmp_path):
    path = tmp_path / 'wake.json'
    path.write_text('{not json')
    assert set(wake_thresholds.load(path).values()) == {
        wake_thresholds.DEFAULT}


def test_wake_key_from_model_names():
    assert wake_thresholds.wake_key('MilkDragon') == 'milk_dragon'
    assert wake_thresholds.wake_key('hey_nailong') == 'nailong'
    assert wake_thresholds.wake_key('alexa') is None
