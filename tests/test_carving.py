import warnings

import numpy as np
import pytest
import roboticstoolbox as rtb

from sculptor.carving import Settings, carving_order, load_log, make_plan, make_schedule, run, save_log, side_of
from sculptor.cell import Cell
from sculptor.model import Voxels

warnings.filterwarnings("ignore", category=SyntaxWarning)


def test_side_numbers_start_at_the_positive_x_axis_and_corners_go_counterclockwise():
    centers = np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]])
    np.testing.assert_array_equal(side_of(centers), [0, 1, 2, 3])
    corners = np.array([[1, 1, 0], [-1, 1, 0], [-1, -1, 0], [1, -1, 0]])
    np.testing.assert_array_equal(side_of(corners), [1, 2, 3, 0])


def test_carving_order_is_top_first_and_leaves_the_statue_out():
    centers = np.array([[0.06, 0, 0.015], [0.03, 0, 0.015], [-0.03, 0, 0.045], [0.03, 0, 0.045], [0, 0, 0.015]])
    is_statue = np.array([False, False, False, False, True])
    marble = centers[~is_statue]
    np.testing.assert_array_equal(carving_order(marble), [3, 2, 0, 1])


@pytest.fixture(scope="module")
def small_carving():
    # One statue cube on the table and three marble cubes high up, two on one side and one on the next
    centers = np.array([[0, 0, 0.015], [0.12, 0, 0.435], [0.09, 0, 0.435], [0, 0.12, 0.435]])
    voxels = Voxels(centers, np.array([True, False, False, False]), 0.03)
    robot, cell = rtb.models.Panda(), Cell()
    plan = make_plan(robot, cell, voxels)
    return robot, cell, voxels, make_schedule(robot, cell, voxels, [plan])


def test_without_noise_every_marble_cube_goes_and_the_statue_stays(small_carving):
    log = run(*small_carving, Settings())
    np.testing.assert_array_equal(log.removed_at >= 0, [False, True, True, True])
    # The table turns once, and the goal is missing only then
    assert np.isnan(log.goal).any()


@pytest.mark.parametrize("posture", [True, False])
def test_open_and_closed_loop_match_without_noise(small_carving, posture):
    closed = run(*small_carving, Settings(posture_task=posture))
    opened = run(*small_carving, Settings(closed_loop=False, posture_task=posture))
    np.testing.assert_allclose(opened.q, closed.q, atol=1e-12)


def test_save_and_load_give_the_same_log(small_carving, tmp_path):
    log = run(*small_carving, Settings(noise_std=0.001, seed=3))
    save_log(log, tmp_path / "log.npz")
    loaded = load_log(tmp_path / "log.npz")
    np.testing.assert_array_equal(loaded.q, log.q)
    np.testing.assert_array_equal(loaded.removed_at, log.removed_at)
    assert loaded.settings == log.settings


def test_rough_targets_are_marble_groups_around_their_point():
    from sculptor.carving import rough_targets
    from sculptor.collision import cubes_at
    from sculptor.model import from_grid

    # A statue of one cube in a corner of a grid of 3 x 3 x 2, so the block is 5 x 5 x 3
    statue = np.zeros((3, 3, 2), dtype=bool)
    statue[0, 0, 0] = True
    voxels = from_grid(statue, 0.03)
    groups, points = rough_targets(voxels)
    assert len(groups) == len(points) > 0
    lowest = voxels.centers[:, 2].min()
    for cubes, point in zip(groups, points):
        assert 1 <= len(cubes) <= 8
        assert not voxels.is_statue[cubes].any()
        # The rough tool at the point removes exactly the cubes of the group
        removed = cubes_at(point, voxels.centers, voxels.size, cut=2)
        np.testing.assert_array_equal(np.sort(removed), np.sort(cubes))
        # No group reaches under the block
        assert point[2] - voxels.size / 2 >= lowest - 1e-9
