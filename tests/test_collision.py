import numpy as np
import pytest

from sculptor.collision import capsule_spheres, cubes_at, touched


@pytest.mark.parametrize("point, expected", [
    ([0.0, 0.0, 0.0], [0]), ([0.4, 0.0, 0.0], [0]),
    ([2.0, 0.0, 0.0], [1]), ([1.2, 0.0, 0.0], []), ([0.0, 0.0, 1.0], []),
])
def test_cubes_at_with_one_cube_per_side(point, expected):
    cubes = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    np.testing.assert_array_equal(cubes_at(np.array(point), cubes, size=1.0), expected)


def test_cubes_at_with_two_cubes_per_side_takes_the_group_around_the_point():
    # A 3 x 3 x 3 block of unit cubes; the point at a corner shared by 8 of them
    grid = np.stack(np.meshgrid(*[np.arange(3.0)] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    taken = grid[cubes_at(np.array([0.5, 0.5, 0.5]), grid, size=1.0, cut=2)]
    assert len(taken) == 8
    assert taken.max() == 1.0


def test_touched_handles_inside_nearby_and_distant_cubes():
    cubes = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
    centers = np.array([[0.0, 0.0, 0.0], [2.6, 0.0, 0.0]])
    np.testing.assert_array_equal(touched(centers, np.array([0.1, 0.2]), cubes, 1.0),
                                  [True, True, False])


@pytest.mark.parametrize("center, radius", [([1.0, 0.0, 0.0], 0.5), ([0.0, 0.0, 0.0], 0.0)])
def test_touched_requires_strict_overlap(center, radius):
    result = touched(np.array([center]), np.array([radius]), np.zeros((1, 3)), 1.0)
    np.testing.assert_array_equal(result, [False])


def test_capsule_spheres_include_both_ends_without_gaps():
    start = np.array([0.0, 0.0, 0.0])
    end = np.array([0.3, 0.0, 0.0])
    centers, radii = capsule_spheres(start, end, radius=0.1)
    np.testing.assert_allclose(centers[0], start)
    np.testing.assert_allclose(centers[-1], end)
    offsets = np.diff(centers, axis=0)
    distances = np.linalg.norm(offsets, axis=1)
    assert np.all(distances <= 0.05 + 1e-12)
    assert np.all(radii >= 0.1)


def test_each_sphere_sits_in_the_frame_of_its_own_link():
    import roboticstoolbox as rtb
    import spatialmath as sm
    from sculptor.cell import Cell
    from sculptor.collision import Hitboxes

    # Taking the spheres back to the frame of their link, with fkine of that link, must give
    # the centers stored in that frame, at any joints
    robot = rtb.models.Panda()
    hitboxes = Hitboxes(robot, Cell())
    hand = sm.SE3(robot.grippers[0].links[0].Ts)
    q = robot.qr + 0.3
    world, _ = hitboxes.world(q)
    first = 0
    for name, centers, _ in hitboxes._links:
        if name == "panda_hand":
            T = robot.fkine(q, end="panda_link8") * hand
        else:
            T = robot.fkine(q, end=name)
        back = (T.inv() * world[first:first + len(centers)].T).T
        np.testing.assert_allclose(back, centers, atol=1e-9)
        first += len(centers)


def test_in_table_on_the_top_inside_at_the_side_and_outside():
    from sculptor.cell import TABLE_RADIUS, Cell
    from sculptor.collision import in_table

    cell = Cell()
    x, y, top = cell.table_top.t
    r = 0.01
    centers = np.array([[x, y, top + r / 2],                    # half into the top
                        [x, y, top - 0.02],                     # inside, 2 cm under the top
                        [x + TABLE_RADIUS + r / 2, y, top / 2],  # half into the side
                        [x, y, top + 2 * r],                    # above the top, apart from it
                        [x + TABLE_RADIUS + 0.05, y, top + 0.05]])  # past the edge, above the top
    np.testing.assert_array_equal(in_table(centers, np.full(5, r), cell), [True, True, True, False, False])
