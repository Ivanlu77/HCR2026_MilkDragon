"""Tests for what the microphone service changes in the device's readings."""

from mlkdrg_control.xvf_service import default_repo_dir, gate_speech


def state(speech, energy):
    """Return a device snapshot with this speech flag and beam energy."""
    return {
        'DOA_VALUE': [175, speech],
        'AEC_SPENERGY_VALUES': [0.0, 0.0, energy, energy],
        'AEC_AZIMUTH_VALUES': [1.0, 2.0, 3.0, 3.0],
    }


def test_speech_flag_without_energy_is_cleared():
    """A set flag with no sound energy is not speech."""
    gated = gate_speech(state(1, 0.0), 2e4)
    assert gated['DOA_VALUE'] == [175, 0]
    assert gated['AEC_AZIMUTH_VALUES'] == [1.0, 2.0, 3.0, 3.0]


def test_speech_with_energy_is_kept():
    """Real speech passes unchanged."""
    loud = state(1, 3e5)
    assert gate_speech(loud, 2e4) is loud


def test_no_speech_stays_no_speech():
    """Energy alone does not set the flag."""
    assert gate_speech(state(0, 3e5), 2e4)['DOA_VALUE'] == [175, 0]


def test_repo_dir_holds_the_voice_modules():
    """The checkout is found from the source tree."""
    assert (default_repo_dir() / 'sound_localization' / 'server.py').exists()
