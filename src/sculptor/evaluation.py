"""What a carving run did: the cubes it removed and how close the tip got to each target."""

from dataclasses import asdict, dataclass

import numpy as np
import roboticstoolbox as rtb

from sculptor.carving import Log, Schedule
from sculptor.cell import CHISEL, ROUGH, Cell
from sculptor.collision import Hitboxes, cubes_at, sphere_cube_clearance, touched


def tip_in_block(robot: rtb.Robot, cell: Cell, log: Log, steps: np.ndarray) -> np.ndarray:
    """Position of the tip in the block frame (len(steps), 3) at some steps of the log."""
    points = []
    for step in steps:
        tip_W = robot.fkine(log.q[step], tool=cell.tip).t
        points.append(cell.world_to_block(tip_W, log.phi[step])[0])
    return np.array(points)


def arrival_errors(robot: rtb.Robot, cell: Cell, log: Log) -> np.ndarray:
    """Distance from the tip to the point of its target when each move ends [m]."""
    tip = tip_in_block(robot, cell, log, log.arrivals)
    goal = log.goal[log.arrivals]
    return np.linalg.norm(tip - goal, axis=1)


def present_at(log: Log, schedule: Schedule, step: int) -> np.ndarray:
    """Mask of the cubes a hitbox may not touch at a step: the ones still there, without the target of the tool."""
    goal = log.goal[step]
    if np.isnan(goal[0]):
        # The table turns and the arm waits, so a cube the tip removes at this step was hit by it
        return (log.removed_at < 0) | (log.removed_at >= step)
    present = (log.removed_at < 0) | (log.removed_at > step)
    target = cubes_at(goal, log.voxels.centers, log.voxels.size, schedule.cut[step])
    present[target] = False
    return present


def joint_move_steps(schedule: Schedule) -> list[int]:
    """The steps of the joint-space moves, the moves without a goal for the tip."""
    steps = []
    for move in schedule.moves:
        if move.tip_goal is None:
            steps.extend(range(move.start, move.stop))
    return steps


def hitbox_contacts(robot: rtb.Robot, cell: Cell, log: Log, schedule: Schedule) -> int:
    """Steps of the joint-space moves at which a hitbox touches a cube that is still there.

    These moves cross the space around the block, away from the tip goals of the controller,
    so they are where the hand or the tool could hit the block. The cubes of the target are left out.
    """
    # The hitboxes of each tool, by how many cubes per side it cuts
    hitboxes = {CHISEL.cut: Hitboxes(robot, cell, CHISEL), ROUGH.cut: Hitboxes(robot, cell, ROUGH)}
    voxels = log.voxels
    contacts = 0
    for step in joint_move_steps(schedule):
        present = present_at(log, schedule, step)
        centers, radii = hitboxes[schedule.cut[step]].world(log.q[step])
        centers = cell.world_to_block(centers, log.phi[step])
        if touched(centers, radii, voxels.centers[present], voxels.size).any():
            contacts += 1
    return contacts


def table_contacts(robot: rtb.Robot, cell: Cell, log: Log, schedule: Schedule) -> int:
    """Steps of the whole carving at which a hitbox of the arm or of the tool held is inside the table."""
    hitboxes = {CHISEL.cut: Hitboxes(robot, cell, CHISEL), ROUGH.cut: Hitboxes(robot, cell, ROUGH)}
    contacts = 0
    for step in range(len(log.t)):
        if hitboxes[schedule.cut[step]].touches_table(log.q[step]):
            contacts += 1
    return contacts


@dataclass(frozen=True)
class Contact:
    """One hitbox sphere inside one cube at one step."""

    step: int
    move: int | None   # index in schedule.moves, or None while the table turns
    sphere: int
    part: str          # the link, the hand or the chisel
    voxel: int
    clearance: float   # gap between the sphere and the cube [m], negative since they overlap


def contact_trace(robot: rtb.Robot, cell: Cell, log: Log, schedule: Schedule) -> list[Contact]:
    """Every sphere-cube overlap during the table turns and the joint-space moves, in the order of the steps."""
    hitboxes = {CHISEL.cut: Hitboxes(robot, cell, CHISEL), ROUGH.cut: Hitboxes(robot, cell, ROUGH)}
    # The part of each sphere, in the order of Hitboxes.world; the tools differ in their number of spheres
    parts = {}
    for cut, boxes in hitboxes.items():
        parts[cut] = []
        for name, count in boxes.count.items():
            parts[cut].extend([name] * count)

    # The joint-space move of each step, or -1
    move_at = np.full(len(log.t), -1)
    for index, move in enumerate(schedule.moves):
        if move.tip_goal is None:
            move_at[move.start:move.stop] = index
    turning = np.isnan(log.goal[:, 0])

    voxels = log.voxels
    contacts = []
    for step in range(len(log.t)):
        if not turning[step] and move_at[step] < 0:
            continue
        ids = np.flatnonzero(present_at(log, schedule, step))
        cut = schedule.cut[step]
        centers, radii = hitboxes[cut].world(log.q[step])
        centers = cell.world_to_block(centers, log.phi[step])
        gap = sphere_cube_clearance(centers, radii, voxels.centers[ids], voxels.size)
        move = None if turning[step] else int(move_at[step])
        for sphere, cube in zip(*np.nonzero(gap < 0)):
            contacts.append(Contact(step, move, int(sphere), parts[cut][sphere], int(ids[cube]),
                                    float(gap[sphere, cube])))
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
