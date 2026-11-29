"""The carving: which cubes the chisel goes to, how the arm and the table move, and the log of a run.

The simulation runs without Swift. It saves every step in a log, and Swift only replays it.
"""

from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import roboticstoolbox as rtb
import spatialmath as sm

from sculptor.cell import N_SIDES, Cell, wrap_angle
from sculptor.collision import Hitboxes, cube_at
from sculptor.controller import K0, RETRACT, joint_move, joint_velocity, rrmc, servo
from sculptor.model import Voxels
from sculptor.table import turn

# Time step of the simulation [s]
DT: float = 0.05


# The plan: which marble cubes, in which order, with which table angle and arm pose

def side_of(centers: np.ndarray) -> np.ndarray:
    """Side of the block of each cube, from 0 to N_SIDES - 1, counted from the x axis of the block."""
    # A cube belongs to the side its angle around the axis of the table is closest to. A cube on a
    # diagonal is as close to two sides, and goes to the next one counterclockwise
    theta = np.arctan2(centers[:, 1], centers[:, 0])
    return np.floor(theta / (2 * np.pi / N_SIDES) + 0.5).astype(int) % N_SIDES


def carving_order(voxels: Voxels) -> np.ndarray:
    """Indices of the marble cubes in the order they are removed.

    Layer by layer from the top. In each layer the table shows one side after the other, and on
    each side the arm starts with the cubes closest to it.
    """
    c = voxels.centers
    side = side_of(c)
    angle = side * 2 * np.pi / N_SIDES
    # How far each cube sticks out toward the robot once its side faces it
    out = c[:, 0] * np.cos(angle) + c[:, 1] * np.sin(angle)
    # lexsort sorts by the last key first: height (top first), then side, then closest to the robot
    order = np.lexsort((-out, side, -c[:, 2]))
    return order[~voxels.is_statue[order]]


def solve_poses(robot: rtb.Robot, cell: Cell, voxels: Voxels, order: np.ndarray, phi: np.ndarray,
                seed: int = 0) -> np.ndarray:
    """IK pose (len(order), 7) with the tip on each cube of the order.

    Each IK starts from the pose of the previous cube, so neighbours get similar poses.
    The seed fixes the random restarts of ikine_LM, so every run gives the same poses.
    """
    poses, q0 = [], robot.qr
    for i, angle in zip(order, phi):
        target = cell.tip_target(cell.block_to_world(voxels.centers[i], angle)[0]) * cell.tip.inv()
        solution = robot.ikine_LM(target, q0=q0, seed=seed)
        assert solution.success, f"no IK pose for cube {i}"
        poses.append(solution.q)
        q0 = solution.q
    return np.array(poses)


@dataclass(frozen=True)
class Plan:
    """The marble cubes the chisel goes to, in order, with the table angle and the IK pose of each."""

    order: np.ndarray    # (K,) cube indices
    phi: np.ndarray      # (K,) table angle [rad]
    q_ik: np.ndarray     # (K, 7) arm pose with the tip on the cube [rad]
    blocked: np.ndarray  # marble cubes left in the block, because the arm would hit a cube to reach them


def make_plan(robot: rtb.Robot, cell: Cell, voxels: Voxels, seed: int = 0) -> Plan:
    """The carving order without the cubes the hitboxes block (notebook 03)."""
    order = carving_order(voxels)
    phi = cell.side_angle(side_of(voxels.centers[order]))
    q_ik = solve_poses(robot, cell, voxels, order, phi, seed)
    blocked = Hitboxes(robot, cell).blocked(voxels, order, phi, q_ik)
    keep = ~np.isin(order, blocked)
    return Plan(order[keep], phi[keep], q_ik[keep], np.array(blocked, dtype=int))


def is_cut(voxels: Voxels, order: np.ndarray) -> np.ndarray:
    """For each move of the order (len(order) - 1), whether the arm cuts its way to the next cube.

    It cuts when both cubes are on the same side and share a face or an edge; otherwise it leaves
    the block and comes back.
    """
    centers = voxels.centers[order]
    side = side_of(centers)
    same_side = side[1:] == side[:-1]
    # A face neighbour is one cube away and an edge neighbour sqrt(2) cubes; a corner (sqrt(3)) does not count
    distance = np.linalg.norm(centers[1:] - centers[:-1], axis=1)
    return same_side & (distance < 1.5 * voxels.size)


# The schedule: the moves of the arm and the angle of the table at every step

@dataclass(frozen=True)
class Move:
    """Steps [start, stop) of one move of the arm."""

    start: int
    stop: int
    q_ref: np.ndarray            # posture for the null space, or the goal of a joint-space move
    tip_goal: sm.SE3 | None      # goal of the tip for resolved-rate control; None for a joint-space move


@dataclass(frozen=True)
class Schedule:
    """What happens at each step of a carving, found once with the closed loop and no noise.

    Every run follows the same schedule, so open and closed loop get the same targets and the same time.
    """

    q0: np.ndarray           # (7,) arm pose at the first cube
    moves: list[Move]
    phi: np.ndarray          # (T,) table angle at each step [rad]
    target: np.ndarray       # (T,) cube the tip is going to, -1 while the table turns
    arrivals: np.ndarray     # step at which the tip arrives at each cube after the first


def make_schedule(robot: rtb.Robot, cell: Cell, voxels: Voxels, plan: Plan, retract: float = RETRACT) -> Schedule:
    """Go over the plan with the controllers and keep when each move starts and ends.

    Between neighbours the tip cuts its way with resolved-rate control. Otherwise it backs out
    along the chisel by `retract`, the table turns if the side changes, the arm moves in joint
    space to `retract` in front of the next cube, and the tip goes in with resolved-rate control.
    """
    cut = is_cut(voxels, plan.order)

    def tip_goal(k: int, back: float = 0.0) -> sm.SE3:
        p_W = cell.block_to_world(voxels.centers[plan.order[k]], plan.phi[k])[0]
        return cell.tip_target(p_W) * sm.SE3(0.0, 0.0, -back)

    def ik_pose(k: int, back: float) -> np.ndarray:
        # The IK pose of a point in front of the cube, found next to the IK pose of the cube
        solution = robot.ikine_LM(tip_goal(k, back) * cell.tip.inv(), q0=plan.q_ik[k], seed=0)
        assert solution.success, f"no IK pose {back} m in front of cube {plan.order[k]}"
        return solution.q

    q = plan.q_ik[0]
    moves: list[Move] = []
    phi, target, arrivals = [plan.phi[0]], [plan.order[0]], []

    def add_move(path: np.ndarray, q_ref: np.ndarray, goal: sm.SE3 | None, angle: float, cube: int) -> np.ndarray:
        start = len(phi)
        moves.append(Move(start, start + len(path), q_ref, goal))
        phi.extend([angle] * len(path))
        target.extend([cube] * len(path))
        return path[-1]

    for k in range(1, len(plan.order)):
        if cut[k - 1]:
            q = add_move(servo(robot, cell, q, tip_goal(k), plan.q_ik[k], DT), plan.q_ik[k], tip_goal(k),
                         plan.phi[k], plan.order[k])
        else:
            # Back out of the block, along the chisel
            q_back = ik_pose(k - 1, retract)
            q = add_move(servo(robot, cell, q, tip_goal(k - 1, retract), q_back, DT), q_back,
                         tip_goal(k - 1, retract), plan.phi[k - 1], plan.order[k - 1])
            # The table turns to the next side while the arm waits
            if not np.isclose(plan.phi[k], plan.phi[k - 1]):
                start = plan.phi[k - 1]
                angles = turn(start, start + wrap_angle(plan.phi[k] - start), DT)
                phi.extend(angles)
                target.extend([-1] * len(angles))
            # Joint-space move to the front of the next cube, then in with the controller
            q_front = ik_pose(k, retract)
            q = add_move(joint_move(q, q_front, DT, robot.qlim), q_front, None, plan.phi[k], plan.order[k])
            q = add_move(servo(robot, cell, q, tip_goal(k), plan.q_ik[k], DT), plan.q_ik[k], tip_goal(k),
                         plan.phi[k], plan.order[k])
        arrivals.append(len(phi) - 1)

    # A turn ends with the table within PHI_TOLERANCE of the new side (1 mm at the corner of the
    # block). The cuts then use the exact angle of the side, as if the PID held the table there.
    return Schedule(plan.q_ik[0], moves, np.array(phi), np.array(target), np.array(arrivals))


# A run: the arm follows the schedule, with or without feedback and noise

@dataclass(frozen=True)
class Settings:
    """What changes from one run to another."""

    closed_loop: bool = True    # False: the arm replays the commands of the run without noise
    posture_task: bool = True   # the null-space task that pulls the arm toward the IK pose
    noise_std: float = 0.0      # std of the noise added to every joint at every step of a move [rad]
    seed: int = 0               # seed of the noise


@dataclass(frozen=True)
class Log:
    """Every step of a run (T steps), and the step at which each cube was removed (N cubes)."""

    t: np.ndarray           # (T,) time [s]
    q: np.ndarray           # (T, 7) joints [rad]
    phi: np.ndarray         # (T,) table angle [rad]
    target: np.ndarray      # (T,) cube the tip is going to, -1 while the table turns
    arrivals: np.ndarray    # step at which the tip arrives at each cube after the first
    removed_at: np.ndarray  # (N,) step at which each cube was removed, -1 if never
    voxels: Voxels
    settings: Settings


def joint_path(robot: rtb.Robot, cell: Cell, schedule: Schedule, settings: Settings,
               commands: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Joints (T, 7) at every step and the joint velocity commanded at each (T, 7).

    Closed loop: the command comes from the joints of this run. Open loop: it is `commands`,
    the ones of the run without noise. The noise is added after each step of a move, and the
    joints stop at their limits.
    """
    k0 = K0 if settings.posture_task else 0.0
    rng = np.random.default_rng(settings.seed)
    n_steps = len(schedule.phi)
    q_path = np.empty((n_steps, robot.n))
    velocity = np.zeros((n_steps, robot.n))
    q = schedule.q0
    q_path[0] = q
    done = 1
    for move in schedule.moves:
        q_path[done:move.start] = q   # the arm waits while the table turns
        for step in range(move.start, move.stop):
            if not settings.closed_loop:
                velocity[step] = commands[step]
            elif move.tip_goal is None:
                velocity[step] = joint_velocity(q, move.q_ref)
            else:
                velocity[step] = rrmc(robot, cell, q, move.tip_goal, move.q_ref, k0=k0)
            q = q + velocity[step] * DT
            if settings.noise_std > 0:
                q = q + rng.normal(0.0, settings.noise_std, robot.n)
            q = np.clip(q, robot.qlim[0], robot.qlim[1])
            q_path[step] = q
        done = move.stop
    q_path[done:] = q
    return q_path, velocity


def removals(robot: rtb.Robot, cell: Cell, voxels: Voxels, q: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Step at which each cube is removed, -1 if never: a cube goes the first time the tip is inside it."""
    removed_at = np.full(len(voxels.centers), -1)
    for step in range(len(q)):
        tip_W = robot.fkine(q[step], tool=cell.tip).t
        cube = cube_at(cell.world_to_block(tip_W, phi[step])[0], voxels.centers, voxels.size)
        if cube >= 0 and removed_at[cube] < 0:
            removed_at[cube] = step
    return removed_at


def run(robot: rtb.Robot, cell: Cell, voxels: Voxels, schedule: Schedule, settings: Settings) -> Log:
    """Carve once along the schedule."""
    commands = None
    if not settings.closed_loop:
        # The open loop replays what the closed loop commands without noise, with the same posture task
        _, commands = joint_path(robot, cell, schedule, Settings(posture_task=settings.posture_task))
    q, _ = joint_path(robot, cell, schedule, settings, commands)
    return Log(t=np.arange(len(q)) * DT, q=q, phi=schedule.phi, target=schedule.target,
               arrivals=schedule.arrivals, removed_at=removals(robot, cell, voxels, q, schedule.phi),
               voxels=voxels, settings=settings)


def save_log(log: Log, path: Path) -> None:
    """Save a run in one .npz file, with its block and its settings."""
    np.savez_compressed(path, t=log.t, q=log.q, phi=log.phi, target=log.target, arrivals=log.arrivals,
                        removed_at=log.removed_at, centers=log.voxels.centers,
                        is_statue=log.voxels.is_statue, size=log.voxels.size, **asdict(log.settings))


def load_log(path: Path) -> Log:
    """Load a run saved with save_log."""
    with np.load(path) as data:
        voxels = Voxels(data["centers"], data["is_statue"], data["size"].item())
        settings = Settings(**{f.name: data[f.name].item() for f in fields(Settings)})
        return Log(data["t"], data["q"], data["phi"], data["target"], data["arrivals"],
                   data["removed_at"], voxels, settings)
