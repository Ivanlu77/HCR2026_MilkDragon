"""Tests for align_slots: the slots file, model lookup, class choice."""

from pathlib import Path

from mlkdrg_control.align_slots import (
    find_model,
    load_slots,
    missing_targets,
    pick_classes,
    ready_slots,
    reference_file,
)
import pytest

CONFIG = Path(__file__).parent.parent / 'config' / 'align_slots.yaml'


def test_shipped_file_has_one_class_per_task_on_one_model():
    slots = load_slots(CONFIG)
    assert {name: slot['target'] for name, slot in slots.items()} == {
        'box': 'cardboard_box',
        'table': 'pill_bottle',
        'light_switch': 'dragon_drawing',
        'rubbish_bin': 'trash_bin',
    }
    assert {slot['model'] for slot in slots.values()} == {'task_objects.pt'}


def test_slots_share_the_model_unless_they_name_their_own(tmp_path):
    path = tmp_path / 'slots.yaml'
    path.write_text('model: all.pt\nslots:\n  box:\n    target: Cup\n'
                    '  table:\n  bin:\n    model: bin.pt\n')
    assert load_slots(path) == {
        'box': {'model': 'all.pt', 'target': 'Cup'},
        'table': {'model': 'all.pt', 'target': ''},
        'bin': {'model': 'bin.pt', 'target': ''},
    }
    path.write_text('')
    assert load_slots(path) == {}


def test_slot_is_ready_with_a_target_and_the_model_file(tmp_path):
    first, second = tmp_path / 'one', tmp_path / 'two'
    first.mkdir()
    second.mkdir()
    slots = {'box': {'model': 'all.pt', 'target': 'pill_bottle'},
             'table': {'model': 'all.pt', 'target': ''}}
    assert ready_slots(slots, [first, second]) == {}
    assert missing_targets(slots, [first, second]) == []
    (second / 'all.pt').write_bytes(b'x')
    assert ready_slots(slots, [first, second]) == {'box': second / 'all.pt'}
    assert missing_targets(slots, [first, second]) == ['table']
    # The first folder wins.
    (first / 'all.pt').write_bytes(b'x')
    assert find_model('all.pt', [first, second]) == first / 'all.pt'


def test_model_may_be_an_absolute_path(tmp_path):
    model = tmp_path / 'm.pt'
    assert find_model(str(model), []) is None
    model.write_bytes(b'x')
    assert find_model(str(model), []) == model


def test_each_slot_has_its_own_reference_file(tmp_path):
    assert reference_file(tmp_path, 'box').name == (
        'mlkdrg_object_reference_box.yaml')
    assert reference_file(tmp_path, 'box') != reference_file(tmp_path, 'bin')


def test_target_picks_its_class_whatever_the_case():
    names = {0: 'person', 39: 'bottle'}
    assert pick_classes(names, 'Bottle') == ([39], 'bottle')
    with pytest.raises(ValueError, match='not a class'):
        pick_classes(names, 'switch')
