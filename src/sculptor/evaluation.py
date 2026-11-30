"""What a carving run did: the cubes it removed and how close the tip got to each target."""

from dataclasses import asdict

import numpy as np
import roboticstoolbox as rtb

from sculptor.carving import Log, Schedule
from sculptor.cell import CHISEL, ROUGH, Cell
from sculptor.collision import Hitboxes, cubes_at, touched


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


def hitbox_contacts(robot: rtb.Robot, cell: Cell, log: Log, schedule: Schedule) -> int:
    """Steps of the joint-space moves at which a hitbox touches a cube that is still there.

    These moves cross the space around the block, away from the tip goals of the controller,
    so they are where the hand or the tool could hit the block. The cubes of the target are left out.
    """
    # The hitboxes of each tool, by how many cubes per side it cuts
    hitboxes = {CHISEL.cut: Hitboxes(robot, cell, CHISEL), ROUGH.cut: Hitboxes(robot, cell, ROUGH)}
    voxels = log.voxels
    contacts = 0
    for move in schedule.moves:
        if move.tip_goal is not None:
            continue
        for step in range(move.start, move.stop):
            cut = schedule.cut[step]
            present = (log.removed_at < 0) | (log.removed_at > step)
            target = cubes_at(log.goal[step], voxels.centers, voxels.size, cut)
            present[target] = False
            centers, radii = hitboxes[cut].world(log.q[step])
            centers = cell.world_to_block(centers, log.phi[step])
            if touched(centers, radii, voxels.centers[present], voxels.size).any():
                contacts += 1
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
