"""Helpers for the Swift scene."""

import base64
import io
import tarfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import roboticstoolbox as rtb
import spatialgeometry as sg
import spatialmath as sm
import swift
import trimesh
from IPython.display import HTML
from PIL import Image

from sculptor.carving import Log
from sculptor.cell import CHISEL_LENGTH, CHISEL_RADIUS, ROUGH, TIP_LENGTH, TIP_WIDTH, Cell
from sculptor.model import Voxels

# Kept before fix_mesh_paths replaces it, so calling the fix twice does no harm
_mesh_to_dict = sg.Mesh.to_dict


def _mesh_to_dict_posix(self: sg.Mesh) -> dict[str, Any]:
    shape = _mesh_to_dict(self)
    if shape.get("filename"):
        shape["filename"] = Path(shape["filename"]).as_posix()
    return shape


def fix_mesh_paths() -> None:
    """Send the paths of the meshes to Swift with forward slashes.

    On Windows the paths have backslashes, and the Swift page asks its file server for them
    as they are. The server only understands forward slashes, so no mesh loads, not even the
    robot. Call this once before adding anything to Swift. On macOS and Linux it changes nothing.
    """
    sg.Mesh.to_dict = _mesh_to_dict_posix


# One color per thing in the scene; marble and statue checked with palette_check.py
MARBLE: list[float] = [0.92, 0.92, 0.88, 1.0]   # #ebebe0
STATUE: list[float] = [0.63, 0.32, 0.18, 1.0]   # #a0522d
WOOD: list[float] = [0.40, 0.30, 0.20, 1.0]
STEEL: list[float] = [0.30, 0.30, 0.30, 1.0]
POLISHED_STEEL: list[float] = [0.55, 0.55, 0.58, 1.0]
ROUGH_TOOL: list[float] = [0.76, 0.49, 0.0, 1.0]   # #c27c00, the rough tool in the figures of notebook 08

# Only used for drawing [m]; the sizes of the chisel are in cell.py
TABLE_RADIUS: float = 0.22

# Swift has no cones, so the tip of the chisel is a mesh made once with trimesh
TIP_MESH: Path = Path(__file__).resolve().parents[2] / "models" / "chisel_tip.stl"

# The body of the chisel and its pointed tip, in this order
Chisel = tuple[sg.Cylinder, sg.Mesh]

# Where the tool that is not in the hand waits, under the floor and out of sight
AWAY: sm.SE3 = sm.SE3(0.0, 0.0, -5.0)
# Steps the replay waits at a tool change, before and after it, so the change shows in a recording
HOLD_STEPS: int = 20


def add_table(env: swift.Swift, cell: Cell) -> None:
    """A cylinder from the floor to the table top. It looks the same at any angle, so it never moves."""
    x, y, height = cell.table_top.t
    env.add(sg.Cylinder(radius=TABLE_RADIUS, length=height, pose=sm.SE3(x, y, height / 2), color=WOOD))


def place_block(cubes: list[sg.Cuboid], voxels: Voxels, cell: Cell, phi: float) -> None:
    """Put every cube where it is with the table turned by phi."""
    T_block = cell.block_pose(phi)
    for cube, p in zip(cubes, voxels.centers):
        cube.T = T_block * sm.SE3(p)


def add_block(env: swift.Swift, voxels: Voxels, cell: Cell, phi: float = 0.0) -> tuple[list[sg.Cuboid], list[int]]:
    """Add one cube per voxel. The ids are kept because removing by id is much faster."""
    cubes = [sg.Cuboid(scale=[voxels.size] * 3, color=STATUE if s else MARBLE)
             for s in voxels.is_statue]
    place_block(cubes, voxels, cell, phi)
    ids = [env.add(cube) for cube in cubes]
    return cubes, ids


def add_model(env: swift.Swift, path: Path, height: float, cell: Cell, phi: float = 0.0,
              rgba: list[float] | None = None) -> tuple[sg.Mesh, sm.SE3]:
    """The 3D model of the statue, see-through, where voxelize places it: height tall, centred on the
    axis of the table and standing on it.

    Returns the mesh and its pose in the block frame, so it can turn with the table:
    model.T = cell.block_pose(phi) * offset. The default color is the statue, see-through.
    """
    mesh = trimesh.load(path, force="mesh")
    scale = height / mesh.extents[2]
    low, high = mesh.bounds * scale
    offset = sm.SE3(-(low[0] + high[0]) / 2, -(low[1] + high[1]) / 2, -low[2])
    model = sg.Mesh(str(Path(path).resolve()), scale=[scale] * 3, pose=cell.block_pose(phi) * offset,
                    color=rgba if rgba is not None else [*STATUE[:3], 0.35])
    env.add(model)
    return model, offset


def replay(env: swift.Swift, log: Log, cubes: list[sg.Cuboid], ids: list[int], robot: rtb.Robot,
           chisel: "Chisel", cell: Cell, every: int = 1, rough: sg.Cylinder | None = None,
           cut: np.ndarray | None = None) -> None:
    """Play a carving log in Swift, drawing one step in every `every`.

    Every cube still goes at the step the log removed it, also on the steps that are not drawn.
    With the rough tool and the cut of each step (Schedule.cut), the hand holds the rough tool where
    cut is ROUGH.cut and the chisel elsewhere; each tool change is drawn and held for a moment.
    """
    # The cubes removed at each step
    removals: dict[int, list[int]] = {}
    for cube, step in enumerate(log.removed_at):
        if step >= 0:
            removals.setdefault(int(step), []).append(cube)

    rough_in_hand = rough is not None and cut[0] == ROUGH.cut
    last = len(log.t) - 1
    angle_shown = None
    for step in range(len(log.t)):
        for cube in removals.get(step, []):
            env.remove(ids[cube])
        change = rough is not None and (cut[step] == ROUGH.cut) != rough_in_hand
        if step % every != 0 and step != last and not change:
            continue
        if log.phi[step] != angle_shown:
            place_block(cubes, log.voxels, cell, log.phi[step])
            angle_shown = log.phi[step]
        robot.q = log.q[step]
        T_tip = robot.fkine(log.q[step], tool=cell.tip)
        if change:
            # The arm is at the toolbox: a moment with the old tool, then the new one
            _hold_tool(env, chisel, rough, rough_in_hand, T_tip, HOLD_STEPS)
            rough_in_hand = not rough_in_hand
        _hold_tool(env, chisel, rough, rough_in_hand, T_tip, HOLD_STEPS if change else 1)


def _hold_tool(env: swift.Swift, chisel: "Chisel", rough: sg.Cylinder | None, rough_in_hand: bool,
               T_tip: sm.SE3, steps: int) -> None:
    """Put the tool in hand at the point, the other one away, and draw it for some steps."""
    if rough_in_hand:
        place_chisel(chisel, AWAY)
        place_rough_tool(rough, T_tip)
    else:
        place_chisel(chisel, T_tip)
        if rough is not None:
            place_rough_tool(rough, AWAY)
    for _ in range(steps):
        env.step(0.05)


def _tip_mesh() -> Path:
    """The cone of the tip as an .stl file, with its base at z = 0 and its point at z = TIP_LENGTH."""
    if not TIP_MESH.exists():
        TIP_MESH.parent.mkdir(parents=True, exist_ok=True)
        trimesh.creation.cone(radius=TIP_WIDTH / 2, height=TIP_LENGTH, sections=24).export(TIP_MESH)
    return TIP_MESH


def place_chisel(chisel: Chisel, T_tip: sm.SE3) -> None:
    """Body and tip of the chisel, from the pose of the point."""
    body, tip = chisel
    body_length = CHISEL_LENGTH - TIP_LENGTH
    body.T = T_tip * sm.SE3(0.0, 0.0, -TIP_LENGTH - body_length / 2)
    tip.T = T_tip * sm.SE3(0.0, 0.0, -TIP_LENGTH)


def add_chisel(env: swift.Swift, T_tip: sm.SE3) -> Chisel:
    """A point chisel, a thin steel body with a polished cone at its end."""
    chisel = (sg.Cylinder(radius=CHISEL_RADIUS, length=CHISEL_LENGTH - TIP_LENGTH, color=STEEL),
              sg.Mesh(str(_tip_mesh()), color=POLISHED_STEEL))
    place_chisel(chisel, T_tip)
    for part in chisel:
        env.add(part)
    return chisel


def place_rough_tool(rough: sg.Cylinder, T_tip: sm.SE3) -> None:
    """The rough tool, a cylinder that ends at the point."""
    rough.T = T_tip * sm.SE3(0.0, 0.0, -ROUGH.length / 2)


def add_rough_tool(env: swift.Swift, T_tip: sm.SE3) -> sg.Cylinder:
    """The rough tool: a flat-ended cylinder as wide as the part that cuts (ROUGH.width)."""
    rough = sg.Cylinder(radius=ROUGH.width / 2, length=ROUGH.length, color=ROUGH_TOOL)
    place_rough_tool(rough, T_tip)
    env.add(rough)
    return rough


# Recordings of the notebooks, apart from the numeric results. Names start with the notebook
# number, so one notebook can have several (01_cell_frames_turn.gif, ...)
RECORDINGS: Path = Path(__file__).resolve().parents[2] / "results" / "recordings"
# Swift can only ask the browser to download a recording, so it lands in the downloads folder
DOWNLOADS: Path = Path.home() / "Downloads"

# Same view in every recording, from the side so the robot and the table are both in sight
CAMERA_POSITION: list[float] = [0.45, -1.35, 0.85]
CAMERA_LOOK_AT: list[float] = [0.45, 0.0, 0.3]

# Part of the browser window that shows the robot and the table (left, top, right, bottom,
# as fractions of the window), and the size of the GIF, so it stays light
CROP: tuple[float, float, float, float] = (0.25, 0.18, 0.75, 0.78)
GIF_WIDTH: int = 560
KEEP_EVERY: int = 3


@contextmanager
def recording(env: swift.Swift, gif: Path, downloads: Path = DOWNLOADS,
              camera: tuple[list[float], list[float]] = (CAMERA_POSITION, CAMERA_LOOK_AT)) -> Iterator[None]:
    """Record what Swift draws inside the with block and save it as `gif`.

    Swift saves PNG frames, which the browser writes much faster than a GIF, and the GIF is
    built here from them. It plays at the real speed of the recording. camera is the position
    of the camera and the point it looks at.
    """
    download = downloads / f"{gif.stem}.tar"
    # The browser renames a download that already exists, so an old one would hide the new one
    download.unlink(missing_ok=True)
    env.set_camera_pose(*camera)
    # The framerate only names the frames; their real timing is measured below
    env.start_recording(gif.stem, 20, format="png")
    started = time.perf_counter()
    yield
    elapsed = time.perf_counter() - started
    env.stop_recording()
    _save_gif(download, gif, elapsed)


def _wait_for_download(download: Path, timeout: float) -> None:
    """Wait until the file exists and its size stops changing (the browser writes it at the end)."""
    deadline = time.time() + timeout
    last_size = -1
    while time.time() < deadline:
        if download.exists():
            size = download.stat().st_size
            if size > 0 and size == last_size:
                return
            last_size = size
        time.sleep(1.0)
    raise TimeoutError(f"{download} did not appear; is the browser saving downloads to {download.parent}?")


def _save_gif(download: Path, gif: Path, elapsed: float, timeout: float = 120.0) -> None:
    """Build the GIF from the downloaded frames, crop and shrink it, and delete the download."""
    _wait_for_download(download, timeout)
    with tarfile.open(download) as tar:
        names = sorted(member.name for member in tar.getmembers() if member.isfile())
        frames = []
        for name in names[::KEEP_EVERY]:
            data = tar.extractfile(name).read()
            frames.append(Image.open(io.BytesIO(data)).convert("RGB"))
    # A browser does not draw a tab it does not show, and then the recording misses most frames
    if len(frames) < 0.5 * elapsed * 20 / KEEP_EVERY:
        download.unlink()
        raise RuntimeError("the recording is missing frames; keep the Swift tab on screen while it records")
    w, h = frames[0].size
    box = (int(w * CROP[0]), int(h * CROP[1]), int(w * CROP[2]), int(h * CROP[3]))
    size = (GIF_WIDTH, round(GIF_WIDTH * (box[3] - box[1]) / (box[2] - box[0])))
    frames = [frame.crop(box).resize(size) for frame in frames]
    # Spread the real duration over the frames we keep
    duration = round(1000 * elapsed / len(frames))
    gif.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=duration, loop=0, optimize=True)
    download.unlink()


def show_gif(gif: Path) -> HTML:
    """Show a GIF in the output. It is embedded, so the HTML export shows it without the file."""
    data = base64.b64encode(gif.read_bytes()).decode()
    return HTML(f'<img src="data:image/gif;base64,{data}" alt="{gif.stem}">')
