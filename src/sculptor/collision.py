"""Hitboxes of the arm and the chisel, and how they meet the cubes of the block and the table.

Every hitbox is a sphere and none of them is drawn in Swift.
A sphere touches a cube when the point of the cube closest to its center is nearer than its radius.
"""

import numpy as np
import roboticstoolbox as rtb
import spatialgeometry as sg
import spatialmath as sm

from sculptor.cell import CHISEL, TABLE_RADIUS, Cell, Tool
from sculptor.model import Voxels

# Hitboxes are this much bigger than the shapes Swift draws [m],
# so no collision here means no collision on screen either
MARGIN: float = 0.003

# Links that get close to the block; the base and the first links stay far away from it.
NEAR_LINKS: tuple[str, ...] = ("panda_link5", "panda_link6", "panda_link7", "panda_hand")


def capsule_spheres(a: np.ndarray, b: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """A row of spheres that covers the capsule from a to b.

    They are half a radius apart and slightly bigger than the capsule, so the row has no gaps.
    """
    # Enough spheres for neighbours to be at most r/2 apart, both ends included
    n = int(np.ceil(np.linalg.norm(b - a) / (radius / 2))) + 1
    # Points a + s (b - a) for s evenly spaced from 0 to 1
    centers = []
    for s in np.linspace(0.0, 1.0, n):
        centers.append(a + s * (b - a))
    centers = np.array(centers)
    # Neighbours are d = r/2 apart. The surface point farthest from both centers is halfway
    # between them, r/4 along the axis and r away from it, so the spheres need the radius
    # sqrt(r^2 + (r/4)^2) = r sqrt(1 + 1/16) to leave no gaps.
    return centers, np.full(n, radius * np.sqrt(1 + 1 / 16))


class Hitboxes:
    """Spheres of the last links and the hand of the Panda, and of the tool.

    The arm and the hand use the collision shapes that come with the Panda in the toolbox
    (spheres and cylinders; each cylinder becomes a capsule).
    The tool is one capsule as wide as the part that cuts, from the fingers to the point.
    """

    def __init__(self, robot: rtb.Robot, cell: Cell, tool: Tool = CHISEL) -> None:
        self._robot = robot
        self._cell = cell
        # fkine_all returns one pose per link number (the base frame comes first), not per position in links
        self._link_index = {link.name: link.number for link in robot.links}
        # The hand is a link of the gripper, fixed to link 8
        self._hand_offset = sm.SE3(robot.grippers[0].links[0].Ts)
        # The links of the arm and of the gripper, by name, and the spheres of the ones near the block
        links = {}
        for link in list(robot.links) + list(robot.grippers[0].links):
            links[link.name] = link
        self._links = []
        for name in NEAR_LINKS:
            centers, radii = self._link_spheres(links[name])
            self._links.append((name, centers, radii))
        point = tool.tip.t[2]
        self._chisel = capsule_spheres(np.array([0.0, 0.0, point - tool.length]),
                                       np.array([0.0, 0.0, point]), tool.width / 2 + MARGIN)

    @staticmethod
    def _link_spheres(link: rtb.Link) -> tuple[np.ndarray, np.ndarray]:
        """Spheres of the collision shapes of a link, in the frame of the link."""
        centers, radii = [], []
        for shape in link.collision:
            if isinstance(shape, sg.Sphere):
                centers.append(shape.T[:3, 3])
                radii.append(shape.radius)
            elif isinstance(shape, sg.Cylinder):
                # The axis of a cylinder is the z axis of its pose (third column of the rotation),
                # so its ends are the center plus and minus half the length along it.
                half = shape.T[:3, 2] * shape.length / 2
                c, r = capsule_spheres(shape.T[:3, 3] - half, shape.T[:3, 3] + half, shape.radius)
                centers.extend(c)
                radii.extend(r)
        return np.array(centers), np.array(radii) + MARGIN

    @property
    def count(self) -> dict[str, int]:
        """Number of spheres of each part."""
        count = {}
        for name, _, radii in self._links:
            count[name] = len(radii)
        count["chisel"] = len(self._chisel[1])
        return count

    def world(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Centers (S, 3) and radii (S,) of all the spheres in the world, for joints q."""
        T_links = self._robot.fkine_all(q)
        T_hand = T_links[self._link_index["panda_link8"]] * self._hand_offset
        centers, radii = [], []
        # Each center is stored in the frame of its link, and p^W = T p^L moves it to the world
        for name, c, r in self._links:
            T = T_hand if name == "panda_hand" else T_links[self._link_index[name]]
            centers.append((T * c.T).T)
            radii.append(r)
        T_ee = self._robot.fkine(q)
        centers.append((T_ee * self._chisel[0].T).T)
        radii.append(self._chisel[1])
        return np.vstack(centers), np.concatenate(radii)

    def blocked(self, voxels: Voxels, targets: list[np.ndarray], phi: np.ndarray, q: np.ndarray,
                removed: np.ndarray) -> list[int]:
        """Positions of the targets, in their order, whose pose touches a cube that is still there.

        phi and q are the table angle and the joints for each target; `removed` marks the cubes
        that are gone before the first target.
        """
        present = ~removed
        blocked = []
        for k, (cubes, angle, q_k) in enumerate(zip(targets, phi, q)):
            # The target goes first, since the point of the tool is meant to be inside it
            present[cubes] = False
            if self.touches(q_k, angle, voxels, present):
                blocked.append(k)
                present[cubes] = True  # the tool never removes them, so they stay in the way of the next targets
        return blocked

    def touches_table(self, q: np.ndarray) -> bool:
        """Whether a hitbox is inside the table, for joints q."""
        centers, radii = self.world(q)
        return bool((table_gap(centers, radii, self._cell) < 0).any())

    def touches(self, q: np.ndarray, phi: float, voxels: Voxels, present: np.ndarray) -> bool:
        """Whether a hitbox touches one of the cubes still there (a mask over all cubes), with the table at phi."""
        centers, radii = self.world(q)
        centers = self._cell.world_to_block(centers, phi)
        return bool(touched(centers, radii, voxels.centers[present], voxels.size).any())


def touched(centers: np.ndarray, radii: np.ndarray, cubes: np.ndarray, size: float) -> np.ndarray:
    """For each cube, whether any sphere touches it. Everything in the block frame."""
    low = cubes - size / 2    # (N, 3) lowest corner of each cube
    high = cubes + size / 2   # (N, 3) highest corner of each cube
    hit = np.zeros(len(cubes), dtype=bool)
    for center, radius in zip(centers, radii):
        # The point of a cube closest to the center of the sphere is the center clipped to the cube,
        # one coordinate at a time. This works because the cubes are aligned with the block frame.
        closest = np.clip(center, low, high)                      # (N, 3)
        distance = np.linalg.norm(closest - center, axis=1)       # (N,)
        hit |= distance < radius
    return hit


def table_gap(centers: np.ndarray, radii: np.ndarray, cell: Cell) -> np.ndarray:
    """Gap [m] between each sphere, centers in the world, and the table: a cylinder from the floor to the
    table top. Negative means the sphere is inside the table."""
    x, y, top = cell.table_top.t
    # How far each center is outside the side of the table, and outside its top or the floor
    radial = np.hypot(centers[:, 0] - x, centers[:, 1] - y) - TABLE_RADIUS
    vertical = np.abs(centers[:, 2] - top / 2) - top / 2
    # Outside the cylinder: the distance to its nearest point. Inside: minus the distance to its nearest face
    outside = np.hypot(np.maximum(radial, 0.0), np.maximum(vertical, 0.0))
    inside = np.minimum(np.maximum(radial, vertical), 0.0)
    return outside + inside - radii


def sphere_cube_clearance(centers: np.ndarray, radii: np.ndarray, cubes: np.ndarray, size: float) -> np.ndarray:
    """Gap [m] between each sphere and each cube, (S, N), in the block frame. Negative means they overlap."""
    low = cubes - size / 2
    high = cubes + size / 2
    gap = np.zeros((len(centers), len(cubes)))
    for s, (center, radius) in enumerate(zip(centers, radii)):
        closest = np.clip(center, low, high)
        distance = np.linalg.norm(closest - center, axis=1)
        # With the center inside a cube that distance is 0. There the distance to the nearest face,
        # taken as negative, says how deep the center is in the cube.
        inside = distance == 0
        to_low = center - low[inside]     # (M, 3) from each lower face up to the center
        to_high = high[inside] - center   # (M, 3) from the center up to each upper face
        nearest_face = np.minimum(to_low, to_high).min(axis=1)
        distance[inside] = -nearest_face
        gap[s] = distance - radius
    return gap


def cubes_at(point: np.ndarray, cubes: np.ndarray, size: float, cut: int = 1) -> np.ndarray:
    """Indices of the cubes that a tool cutting `cut` cubes per side removes with its point here (block frame).

    With cut = 1 that is the cube the point is in, and with cut = 2 the group of 2 x 2 x 2 cubes around it.
    """
    # How far the center of each cube is from the point, along x, y and z
    distance = np.abs(cubes - point)
    # The tool reaches cut / 2 cubes from its point in each direction: half a cube for the chisel,
    # one cube for the rough tool
    reach = cut * size / 2
    # A cube goes when its center is within reach along the three axes at once
    within_reach = np.all(distance <= reach, axis=1)
    return np.flatnonzero(within_reach)
