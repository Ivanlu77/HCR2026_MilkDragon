"""Tests for align_slots: the slots file, model lookup, class choice."""

from pathlib import Path

from mlkdrg_control.align_slots import (
    describe,
    find_model,
    has_class,
    load_slots,
    pick_classes,
    ready_slots,
    reference_file,
    slot_states,
)
import pytest

CONFIG = Path(__file__).parent.parent / 'config' / 'align_slots.yaml'


def test_shipped_file_has_one_class_per_task_on_one_model():
    slots = load_slots(CONFIG)
    assert {name: slot['target'] for name, slot in slots.items()} == {
        'box': 'cardboard_box',
        'table': 'pill_bottle',
        'table_left': 'pill_bottle',
        'table_right': 'pill_bottle',
        'light_switch': 'dragon_drawing',
        'rubbish_bin': 'trash_bin',
        'home': 'cardboard_box',
    }
    assert len({slot['model'] for slot in slots.values()}) == 1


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
    (second / 'all.pt').write_bytes(b'x')
    assert ready_slots(slots, [first, second]) == {'box': second / 'all.pt'}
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


def fake_model(path, names):
    """Write a zip laid out like a YOLO .pt, naming these classes."""
    import pickle
    import zipfile
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('best/data.pkl', pickle.dumps({'names': names}))
    return path


def test_slot_needs_its_class_to_be_in_the_model(tmp_path):
    model = fake_model(tmp_path / 'two.pt',
                       {0: 'pill_bottle', 1: 'cardboard_box'})
    assert has_class(model, 'pill_bottle')
    assert not has_class(model, 'trash_bin')
    slots = {'box': {'model': 'two.pt', 'target': 'cardboard_box'},
             'table': {'model': 'two.pt', 'target': 'pill_bottle'},
             'bin': {'model': 'two.pt', 'target': 'trash_bin'},
             'switch': {'model': 'two.pt', 'target': ''},
             'door': {'model': 'none.pt', 'target': 'handle'}}
    states = slot_states(slots, [tmp_path])
    assert list(ready_slots(slots, [tmp_path])) == ['box', 'table']
    assert states['bin'] == (None, 'not in the model')
    assert states['switch'] == (None, 'no target')
    assert states['door'] == (None, 'no model file')
    text = describe(slots, [tmp_path])
    assert text.startswith('Fine positioning after Nav2 at: box, table.')
    assert "bin ('trash_bin': not in the model)" in text


def test_shipped_model_fills_every_slot_but_the_bin():
    models = CONFIG.parent.parent / 'identification' / 'models'
    ready = ready_slots(load_slots(CONFIG), [models])
    assert list(ready) == ['box', 'table', 'table_left', 'table_right',
                           'light_switch', 'home']
