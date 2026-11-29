import numpy as np
import trimesh

from sculptor.model import MODELS, STATUE_HEIGHT, from_grid, voxelize


def test_from_grid_adds_marble_and_keeps_coordinates():
    grid = np.zeros((2, 3, 2), dtype=bool)
    grid[0, 2, 0] = True
    grid[1, 0, 1] = True
    voxels = from_grid(grid, size=0.1)

    # One layer of marble on the sides and on top: (2 + 2) x (3 + 2) x (2 + 1) cubes
    assert voxels.centers.shape == (60, 3)
    np.testing.assert_allclose(voxels.centers[voxels.is_statue], [[-0.05, 0.1, 0.05], [0.05, -0.1, 0.15]])
    np.testing.assert_allclose(voxels.centers.min(axis=0), [-0.15, -0.2, 0.05])


def test_voxelize_fills_a_box(tmp_path):
    # A box of 9 x 9 x 12 cm, in millimetres and away from the origin, like a downloaded model
    box = trimesh.creation.box(extents=[90, 90, 120])
    box.apply_translation([50, -20, 7])
    box.export(tmp_path / "box.stl")

    voxels = voxelize(tmp_path / "box.stl", height=0.12, size=0.03)

    # Scaled to 12 cm and centred on the axis: 3 x 3 cubes across and 4 layers
    statue = voxels.centers[voxels.is_statue]
    assert len(statue) == 3 * 3 * 4
    np.testing.assert_allclose(np.unique(statue[:, 2].round(9)), [0.015, 0.045, 0.075, 0.105])


def test_voxelize_fills_overlapping_parts(tmp_path):
    # Two closed boxes that overlap in z, like a model glued from pieces. The ray crosses the
    # surface twice in the overlap, so counting all triangles together would leave it out
    lower = trimesh.creation.box(extents=[0.09, 0.09, 0.06])
    lower.apply_translation([0, 0, 0.03])
    upper = lower.copy()
    upper.apply_translation([0, 0, 0.03])
    trimesh.util.concatenate([lower, upper]).export(tmp_path / "parts.stl")

    voxels = voxelize(tmp_path / "parts.stl", height=0.09, size=0.03)

    assert voxels.is_statue.sum() == 3 * 3 * 3


def test_the_pawn_gives_the_block_of_the_notebooks():
    voxels = voxelize(MODELS / "Chess_Pawn.stl", STATUE_HEIGHT)
    assert (len(voxels.centers), int(voxels.is_statue.sum())) == (1815, 208)
