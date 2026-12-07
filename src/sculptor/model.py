"""The block as a set of cubes in the block frame, and the voxelization of a 3D model.

The block frame has its origin at the center of the bottom face of the block, with z up.
The table carries it (see cell.py), so a cube never changes its coordinates while the table turns.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh

# Chosen in notebook 02, section 3: detail of the statue against the number of cubes
CUBE_SIZE: float = 0.03

# The arm reaches every cube up to 0.54 m; 0.42 m has fewer cubes, so every run is shorter (notebook 03)
STATUE_HEIGHT: float = 0.42

# Folder of the 3D models of the statues
MODELS: Path = Path(__file__).resolve().parents[2] / "models"

# Moves the rays of `inside` a few micrometres sideways, so none runs exactly along an edge
# or through a vertex (it would cross two triangles at the same point and count twice)
RAY_SHIFT = np.array([3.1e-6, 1.7e-6])


@dataclass(frozen=True)
class Voxels:
    """The cubes of the block: a box around the statue, with one layer of marble on the sides and on top."""

    centers: np.ndarray    # (N, 3) in the block frame [m]
    is_statue: np.ndarray  # (N,) True for the cubes of the statue
    size: float            # side of a cube [m]

    def __post_init__(self) -> None:
        # A wrong block fails here, as soon as it is built
        assert self.centers.ndim == 2 and self.centers.shape[1] == 3, "centers must be (N, 3)"
        assert self.is_statue.shape == (len(self.centers),), "one is_statue per cube"
        assert self.is_statue.dtype == bool, "is_statue must be bool"
        assert self.is_statue.any() and not self.is_statue.all(), "need statue and marble"
        assert np.isclose(self.centers[:, 2].min(), self.size / 2), "the block must sit on z = 0"
        # Frozen only stops reassigning the fields, so the arrays are made read-only too
        self.centers.flags.writeable = False
        self.is_statue.flags.writeable = False


def from_grid(statue: np.ndarray, size: float) -> Voxels:
    """Turn a filled grid of the statue into the cubes of the block.

    `statue[i, j, k]` is True when the cube is inside the statue; k = 0 is the layer on the table.
    The statue should be centered in x and y.
    """
    # One layer of marble around the statue, except below it (that is the table)
    statue = np.pad(statue, ((1, 1), (1, 1), (0, 1)))
    i, j, k = np.indices(statue.shape).reshape(3, -1)
    n_x, n_y, _ = statue.shape
    centers = np.column_stack([(i - (n_x - 1) / 2) * size,
                               (j - (n_y - 1) / 2) * size,
                               (k + 0.5) * size])
    return Voxels(centers, statue.ravel(), size)


def place(mesh: trimesh.Trimesh, height: float) -> trimesh.Trimesh:
    """A copy of the mesh, `height` metres tall, standing on z = 0 and centered on the z axis."""
    mesh = mesh.copy()
    mesh.apply_scale(height / mesh.extents[2])
    low, high = mesh.bounds
    mesh.apply_translation([-(low[0] + high[0]) / 2, -(low[1] + high[1]) / 2, -low[2]])
    return mesh


def grid_centers(mesh: trimesh.Trimesh, size: float) -> np.ndarray:
    """Centers of a grid of cubes around a placed mesh, as an (n, n, n_z, 3) array."""
    widest = np.abs(mesh.bounds[:, :2]).max()     # farthest the mesh goes from the axis, in x or y [m]
    half = np.ceil(widest / size)                  # cubes from the axis to the side
    xy = np.arange(-half, half + 1) * size         # odd number of cubes, one column on the axis
    n_layers = round(mesh.extents[2] / size)
    z = (np.arange(n_layers) + 0.5) * size         # center of each layer
    x, y, z = np.meshgrid(xy, xy, z, indexing="ij")
    return np.stack([x, y, z], axis=-1)


def inside(mesh: trimesh.Trimesh, centers: np.ndarray) -> np.ndarray:
    """True for the cubes whose center is inside the mesh.

    A vertical ray goes up through each column of cubes, and a center is inside a closed part
    of the mesh when the ray crosses that part an odd number of times above it. Each part is
    tested on its own and a center counts as inside when it is inside any of them, so pieces
    that overlap still count as inside.
    """
    statue = np.zeros(centers.shape[:3], dtype=bool)
    for part in mesh.split(only_watertight=False):
        triangles = part.triangles
        # The box of each triangle seen from above, to skip the ones far from the ray
        low = triangles[:, :, :2].min(axis=1)
        high = triangles[:, :, :2].max(axis=1)
        for i, j in np.ndindex(statue.shape[:2]):
            x, y = centers[i, j, 0, :2] + RAY_SHIFT
            near = (low[:, 0] <= x) & (x <= high[:, 0]) & (low[:, 1] <= y) & (y <= high[:, 1])
            heights = crossings(triangles[near], x, y)
            statue[i, j] |= (heights > centers[i, j, :, 2, None]).sum(axis=1) % 2 == 1
    return statue


def crossings(triangles: np.ndarray, x: float, y: float) -> np.ndarray:
    """Heights where the vertical line through (x, y) passes through the triangles."""
    if len(triangles) == 0:
        return np.empty(0)
    flat = triangles * [1, 1, 0]  # the triangles seen from above
    point = np.tile([x, y, 0.0], (len(triangles), 1))
    with np.errstate(divide="ignore", invalid="ignore"):  # walls seen edge-on give NaN: never hit
        weights = trimesh.triangles.points_to_barycentric(flat, point)
        hit = (weights >= 0).all(axis=1)
        return (weights * triangles[:, :, 2]).sum(axis=1)[hit]


def voxelize(mesh_path: Path, height: float, size: float = CUBE_SIZE) -> Voxels:
    """The block of a 3D model of the statue, scaled to `height` metres and standing on the table."""
    mesh = place(trimesh.load(mesh_path, force="mesh"), height)
    return from_grid(inside(mesh, grid_centers(mesh, size)), size)
