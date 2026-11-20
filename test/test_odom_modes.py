"""The odometry modes name files that exist, and requests are checked."""
from pathlib import Path

from mlkdrg_control import odom_modes
import pytest

CONFIG = Path(__file__).resolve().parents[1] / 'config'


def test_every_mode_names_an_ekf_file_in_config():
    for mode, file in odom_modes.FILES.items():
        assert (CONFIG / file).is_file(), f'{mode}: {file}'


def test_auto_is_the_wheels_and_other_names_pass_through():
    assert odom_modes.resolve('auto') == 'wheel'
    assert odom_modes.resolve(' mice ') == 'mice'


def test_an_unknown_mode_is_refused():
    with pytest.raises(ValueError):
        odom_modes.resolve('gps')


def test_compass_modes_are_the_ones_marked():
    assert set(odom_modes.COMPASS_MODES) == {'mouse_compass', 'fused'}
    assert [c['id'] for c in odom_modes.choices()] == list(odom_modes.MODES)
