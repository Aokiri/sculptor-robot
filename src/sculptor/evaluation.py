"""What a carving run did: the cubes it removed and how close the tip got to each target."""

from dataclasses import asdict, dataclass

import numpy as np
import roboticstoolbox as rtb

from sculptor.carving import Log, Schedule
from sculptor.cell import Cell
from sculptor.collision import Hitboxes, sphere_cube_clearance


def tip_in_block(robot: rtb.Robot, cell: Cell, log: Log, steps: np.ndarray) -> np.ndarray:
    """Position of the tip in the block frame (len(steps), 3) at some steps of the log."""
    return np.array([cell.world_to_block(robot.fkine(log.q[s], tool=cell.tip).t, log.phi[s])[0] for s in steps])


def arrival_errors(robot: rtb.Robot, cell: Cell, log: Log) -> np.ndarray:
    """Distance from the tip to the center of its target cube when each move ends [m]."""
    tip = tip_in_block(robot, cell, log, log.arrivals)
    return np.linalg.norm(tip - log.voxels.centers[log.target[log.arrivals]], axis=1)


@dataclass(frozen=True)
class Contact:
    """One overlapping sphere and voxel. Move is a schedule index, or None during a table turn."""

    step: int
    move: int | None
    sphere: int
    part: str
    voxel: int
    clearance: float  # [m], zero at tangency


def _step_clearances(hitboxes: Hitboxes, cell: Cell, log: Log, step: int) -> tuple[np.ndarray, np.ndarray]:
    """IDs of nearby eligible cubes and their signed gaps to every hitbox sphere [m]."""
    voxels = log.voxels
    target = log.target[step]
    if target == -1:
        present = (log.removed_at < 0) | (log.removed_at >= step)
    else:
        present = (log.removed_at < 0) | (log.removed_at > step)
        present[target] = False

    world, radii = hitboxes.world(log.q[step])
    centers = cell.world_to_block(world, log.phi[step])
    # A cube outside the box around all spheres cannot overlap any of them.
    low = (centers - radii[:, None]).min(axis=0) - voxels.size / 2
    high = (centers + radii[:, None]).max(axis=0) + voxels.size / 2
    nearby = np.all((voxels.centers >= low) & (voxels.centers <= high), axis=1)
    ids = np.flatnonzero(present & nearby)
    return ids, sphere_cube_clearance(centers, radii, voxels.centers[ids], voxels.size)


def contact_trace(robot: rtb.Robot, cell: Cell, log: Log, schedule: Schedule) -> list[Contact]:
    """Contacts during turns and joint-space moves, in sample order.

    A turn sees the block at the start of the step. A joint-space move uses notebook 04's
    convention and leaves out its target and all cubes removed through the current step.
    """
    hitboxes = Hitboxes(robot, cell)
    parts = [name for name, count in hitboxes.count.items() for _ in range(count)]
    move_at = np.full(len(log.target), -1, dtype=int)
    for index, move in enumerate(schedule.moves):
        if move.tip_goal is None:
            move_at[move.start:move.stop] = index

    contacts = []
    for step in np.flatnonzero((log.target == -1) | (move_at >= 0)):
        move_id = None if log.target[step] == -1 else int(move_at[step])
        ids, gap = _step_clearances(hitboxes, cell, log, step)
        for sphere, cube in zip(*np.nonzero(gap < 0)):
            contacts.append(Contact(int(step), move_id, int(sphere), parts[sphere],
                                    int(ids[cube]), float(gap[sphere, cube])))
    return contacts


def hitbox_contacts(robot: rtb.Robot, cell: Cell, log: Log, schedule: Schedule) -> int:
    """Distinct joint-space steps with contact, as counted in notebook 04."""
    hitboxes = Hitboxes(robot, cell)
    contacts = 0
    for move in schedule.moves:
        if move.tip_goal is None:
            for step in range(move.start, move.stop):
                _, gap = _step_clearances(hitboxes, cell, log, step)
                contacts += bool((gap < 0).any())
    return contacts


def summarize(robot: rtb.Robot, cell: Cell, log: Log) -> dict:
    """One row per run: its settings, the cubes removed and the arrival error of the tip."""
    removed = log.removed_at >= 0
    statue = log.voxels.is_statue
    errors = arrival_errors(robot, cell, log)
    return {**asdict(log.settings),
            "statue removed": int((removed & statue).sum()),
            "marble left": int((~removed & ~statue).sum()),
            "arrival RMSE [mm]": 1000 * np.sqrt(np.mean(errors**2)),
            "time [min]": log.t[-1] / 60}
