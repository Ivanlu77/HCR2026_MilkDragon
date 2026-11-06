"""Tests for the navigation goal helpers."""

import math

from mlkdrg_control.nav_goal import load_waypoint, make_goal_pose

import pytest


WAYPOINTS = """
waypoints:
  home:
    x: 0.0
    y: 0.0
    yaw_degrees: 0.0
  bench:
    x: 1.25
    y: -0.5
    yaw_degrees: 90.0
  broken:
    x: 1.0
    y: 2.0
  infinite:
    x: .inf
    y: 0.0
    yaw_degrees: 0.0
"""


@pytest.fixture
def waypoint_file(tmp_path):
    """Write a waypoint file and return its path."""
    path = tmp_path / 'waypoints.yaml'
    path.write_text(WAYPOINTS)
    return str(path)


def test_load_waypoint_reads_values(waypoint_file):
    """A well-formed entry is returned as (x, y, yaw_degrees)."""
    assert load_waypoint(waypoint_file, 'bench') == (1.25, -0.5, 90.0)
    assert load_waypoint(waypoint_file, 'home') == (0.0, 0.0, 0.0)


def test_load_waypoint_reports_unknown_names(waypoint_file):
    """An unknown name lists what is actually available."""
    with pytest.raises(KeyError) as error:
        load_waypoint(waypoint_file, 'kitchen')
    assert 'bench' in str(error.value)


def test_load_waypoint_rejects_incomplete_entries(waypoint_file):
    """A missing yaw must fail loudly rather than default to zero."""
    with pytest.raises(ValueError):
        load_waypoint(waypoint_file, 'broken')


def test_load_waypoint_rejects_non_finite(waypoint_file):
    """Infinite coordinates would be sent straight to Nav2."""
    with pytest.raises(ValueError):
        load_waypoint(waypoint_file, 'infinite')


def test_load_waypoint_missing_file(tmp_path):
    """A missing file raises rather than silently finding nothing."""
    with pytest.raises(FileNotFoundError):
        load_waypoint(str(tmp_path / 'absent.yaml'), 'home')


def test_load_waypoint_handles_empty_file(tmp_path):
    """An empty file is a valid document with no waypoints."""
    path = tmp_path / 'empty.yaml'
    path.write_text('')
    with pytest.raises(KeyError):
        load_waypoint(str(path), 'home')


def test_make_goal_pose_sets_frame_and_position():
    """Position and frame must pass through unchanged."""
    pose = make_goal_pose(1.5, -2.0, 0.0, 'map', None)
    assert pose.header.frame_id == 'map'
    assert pose.pose.position.x == pytest.approx(1.5)
    assert pose.pose.position.y == pytest.approx(-2.0)
    assert pose.pose.orientation.w == pytest.approx(1.0)
    assert pose.pose.orientation.z == pytest.approx(0.0)


def test_make_goal_pose_encodes_yaw_as_quaternion():
    """Yaw degrees must become a normalized +Z quaternion."""
    pose = make_goal_pose(0.0, 0.0, 90.0, 'map', None)
    assert pose.pose.orientation.z == pytest.approx(math.sqrt(0.5))
    assert pose.pose.orientation.w == pytest.approx(math.sqrt(0.5))

    for yaw in (-180.0, -45.0, 0.0, 30.0, 179.0):
        pose = make_goal_pose(0.0, 0.0, yaw, 'map', None)
        norm = math.hypot(pose.pose.orientation.z, pose.pose.orientation.w)
        assert norm == pytest.approx(1.0)
        recovered = 2.0 * math.atan2(
            pose.pose.orientation.z, pose.pose.orientation.w
        )
        assert math.degrees(recovered) == pytest.approx(yaw)
