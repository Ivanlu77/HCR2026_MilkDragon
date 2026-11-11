"""Tests for lining up the microphone's directions with base turns."""

from mlkdrg_control import direction_calibration as cal

import pytest


def test_counter_clockwise_device():
    """A left turn makes a counter-clockwise device angle drop."""
    result = cal.solve(200, 90, 110, back_deg=201)
    assert result['sign'] == 1
    assert result['offset_deg'] == pytest.approx(160)
    assert result['scale'] == pytest.approx(1.0)
    assert result['problems'] == []


def test_clockwise_device_gets_sign_minus_one():
    """A device angle that rises on a left turn runs clockwise."""
    assert cal.solve(200, 90, 290)['sign'] == -1


def test_change_across_zero():
    """The change is measured the short way round."""
    result = cal.solve(10, 88, 280)
    assert result['sign'] == 1
    assert result['direction_change_deg'] == pytest.approx(-90)


def test_calibrated_angles_match_the_robot_frame():
    """Offset and sign map device angles onto robot angles."""
    result = cal.solve(200, 90, 290)

    def to_robot(device):
        return result['sign'] * cal.wrap_deg(device + result['offset_deg'])

    assert to_robot(200) == pytest.approx(0)
    assert to_robot(290) == pytest.approx(-90)  # user on the robot's right


def test_wrong_size_change_and_poor_repeat_are_reported():
    """Both checks add a problem."""
    result = cal.solve(200, 90, 170, back_deg=240)
    assert len(result['problems']) == 2


def test_no_change_is_an_error():
    """A direction that did not move cannot give a sign."""
    with pytest.raises(ValueError):
        cal.solve(200, 90, 200)


def test_circular_mean_and_spread_across_zero():
    """Angles either side of zero average to zero."""
    assert cal.wrap_deg(cal.circular_mean_deg([350, 10])) == pytest.approx(
        0, abs=1e-6
    )
    assert cal.spread_deg([350, 10]) == pytest.approx(10)


def test_main_cluster_ignores_a_few_outliers():
    """Stray readings do not move the centre."""
    centre, inliers = cal.main_cluster([198, 202, 205, 199, 201, 203, 20, 95])
    assert centre == pytest.approx(201, abs=2)
    assert len(inliers) == 6


def test_main_cluster_across_zero():
    """A cluster that straddles zero is found whole."""
    centre, inliers = cal.main_cluster([355, 358, 2, 5, 180])
    assert cal.wrap_deg(centre) == pytest.approx(0, abs=1)
    assert len(inliers) == 4


def test_two_equal_clusters_do_not_pass_the_agreement_check():
    """Two sources of equal weight are not one direction."""
    readings = [10, 12, 14, 190, 192, 194]
    _, inliers = cal.main_cluster(readings)
    assert len(inliers) / len(readings) < cal.MIN_INLIER_FRACTION


def test_histogram():
    """Readings are counted per 30 degree sector."""
    assert cal.histogram([185, 200, 359, 0]) == '0-30:1 180-210:2 330-360:1'


def test_save_and_load_sign(tmp_path):
    """The sign survives a save and load."""
    path = tmp_path / 'nested' / 'c.json'
    assert cal.load_sign(path) is None
    cal.save(cal.solve(200, 90, 290), path)
    assert cal.load_sign(path) == -1


def test_relative_yaw_for_a_clockwise_device():
    """With sign -1, a larger device angle is to the robot's right."""
    assert cal.relative_yaw_deg(243.5, 175.1, -1) == pytest.approx(-68.4)
    assert cal.relative_yaw_deg(96.0, 175.1, -1) == pytest.approx(79.1)
    assert cal.relative_yaw_deg(355.0, 175.1, -1) == pytest.approx(-179.9)


def test_load_needs_the_front_angle_and_sign(tmp_path):
    """A complete calibration loads; a missing or partial one does not."""
    path = tmp_path / 'calibration.json'
    assert cal.load(path) is None
    cal.save(cal.solve(175.1, 61.3, 243.5, back_deg=175.7), path)
    saved = cal.load(path)
    assert (saved['sign'], saved['front_device_deg']) == (-1, 175.1)
    path.write_text('{"sign": 1}')
    assert cal.load(path) is None


def test_the_standard_calibration_in_the_repository_loads():
    """The committed standard is complete and is the clap calibration."""
    standard = cal.load(cal.standard_files()[0])
    assert standard['sign'] == -1
    assert standard['front_device_deg'] == pytest.approx(175.1)
    assert standard['offset_deg'] == pytest.approx(184.9)
    assert standard['problems'] == []
