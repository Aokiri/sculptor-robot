import numpy as np
import pytest

from sculptor.collision import capsule_spheres, cube_at, touched


@pytest.mark.parametrize("point, expected", [
    ([0.0, 0.0, 0.0], 0), ([0.5, 0.0, 0.0], 0),
    ([2.0, 0.0, 0.0], 1), ([1.0, 0.0, 0.0], -1), ([0.0, 0.0, 1.0], -1),
])
def test_cube_at_inside_boundary_and_outside(point, expected):
    cubes = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    assert cube_at(np.array(point), cubes, size=1.0) == expected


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
