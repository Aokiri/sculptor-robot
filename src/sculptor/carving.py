"""The carving: which cubes the tool goes to, how the arm and the table move, and the log of a run.

A target is a set of cubes that the tool removes at once: one cube for the chisel, a group of
2 x 2 x 2 cubes for the rough tool. The simulation runs without Swift. It saves every step in a log,
and Swift only replays it.
"""

import itertools
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import roboticstoolbox as rtb
import spatialmath as sm

from sculptor.cell import APPROACH_TILT, CHISEL, N_SIDES, Cell, Tool, wrap_angle
from sculptor.collision import Hitboxes, cubes_at
from sculptor.controller import K0, RETRACT, joint_move, joint_velocity, rrmc, servo
from sculptor.model import Voxels
from sculptor.table import turn

# Time step of the simulation [s]
DT: float = 0.05

# The toolbox stands where the hand is at the ready pose qr of the Panda, and a change of tool
# takes this long there [s] (an assumed value)
TOOLBOX: np.ndarray = rtb.models.Panda().qr
TOOL_CHANGE_TIME: float = 10.0

# Distances the tool can back out before it moves to a target that is not a neighbour [m]. With more
# than one, the schedule takes the shortest whose way out and transfer touch no cube (adaptive retreat)
RETREATS: tuple[float, ...] = (RETRACT, 0.12, 0.15, 0.20)


# The targets: which cubes each move of the tool removes

def chisel_targets(voxels: Voxels, removed: np.ndarray) -> list[np.ndarray]:
    """One target per marble cube that is still in the block."""
    targets = []
    for cube in range(len(voxels.centers)):
        if not voxels.is_statue[cube] and not removed[cube]:
            targets.append(np.array([cube]))
    return targets


def rough_targets(voxels: Voxels) -> tuple[list[np.ndarray], np.ndarray]:
    """Groups of 2 x 2 x 2 cubes without statue, laid on the block to cover as much marble as possible,
    and the point of the tool for each group (K, 3), the center of the group in the block frame.

    Along each axis the groups can start on the first or on the second cube of the block; of the 8 ways
    to lay them, we keep the one that covers the most cubes. At the sides and the top of the block a group
    can be cut short, and the tool still goes to the center of the whole group, partly outside the block.
    Otherwise the outer layer left out of the groups would stay in the way of the tool.
    """
    corner = voxels.centers.min(axis=0)
    # Position of every cube on the grid of the block, counted in cubes from the corner
    grid = np.round((voxels.centers - corner) / voxels.size).astype(int)
    best: list[np.ndarray] = []
    best_points = np.empty((0, 3))
    best_covered = 0
    for start in itertools.product([0, 1], repeat=3):
        shift = np.array(start)
        # Cubes that fall in the same group share the same (x // 2, y // 2, z // 2)
        groups: dict[tuple[int, int, int], list[int]] = {}
        for cube, (x, y, z) in enumerate(grid - shift):
            groups.setdefault((x // 2, y // 2, z // 2), []).append(cube)
        kept, points, covered = [], [], 0
        for key, cubes in groups.items():
            # Grid position of the first cube of the whole group, which can be outside the block
            first = 2 * np.array(key) + shift
            if first[2] < 0:
                continue  # the group would reach under the block, into the table
            if voxels.is_statue[cubes].any():
                continue
            kept.append(np.array(cubes))
            points.append(corner + (first + 0.5) * voxels.size)
            covered += len(cubes)
        if covered > best_covered:
            best, best_points, best_covered = kept, np.array(points), covered
    return best, best_points


# The plan: in which order, with which table angle and which arm pose

def side_of(points: np.ndarray) -> np.ndarray:
    """Side of the block of each point, from 0 to N_SIDES - 1, counted from the x axis of the block."""
    # A point belongs to the side its angle around the axis of the table is closest to. A point on a
    # diagonal is as close to two sides, and goes to the next one counterclockwise
    theta = np.arctan2(points[:, 1], points[:, 0])   # angle of each point around the axis, -pi to pi
    sides_away = theta / (2 * np.pi / N_SIDES)        # the same angle counted in sides, from side 0
    nearest = np.floor(sides_away + 0.5).astype(int)  # rounded to the nearest side, ties upward
    return nearest % N_SIDES                          # -1 is side 3, and so on


def carving_order(points: np.ndarray) -> np.ndarray:
    """Positions of the targets in the order they are carved, from their points (K, 3) in the block frame.

    Layer by layer from the top. In each layer the table shows one side after the other, and on
    each side the tool starts with the targets closest to the robot.
    """
    side = side_of(points)
    angle = side * 2 * np.pi / N_SIDES
    # How far each point sticks out toward the robot once its side faces it
    out = points[:, 0] * np.cos(angle) + points[:, 1] * np.sin(angle)
    # lexsort sorts by the last key first: height (top first), then side, then closest to the robot
    return np.lexsort((-out, side, -points[:, 2]))


def solve_poses(robot: rtb.Robot, cell: Cell, points: np.ndarray, phi: np.ndarray, seed: int = 0) -> np.ndarray:
    """IK pose (len(points), 7) with the tip on each point of the block, with the table at phi.

    Each IK starts from the pose of the previous point, so neighbours get similar poses.
    The seed fixes the random restarts of ikine_LM, so every run gives the same poses.
    """
    poses, q0 = [], robot.qr
    for point, angle in zip(points, phi):
        target = cell.tip_target(cell.block_to_world(point, angle)[0]) * cell.tip.inv()
        solution = robot.ikine_LM(target, q0=q0, seed=seed)
        assert solution.success, f"no IK pose for the point {point}"
        poses.append(solution.q)
        q0 = solution.q
    return np.array(poses)


@dataclass(frozen=True)
class Plan:
    """The targets of one tool, in the order they are carved, with the table angle and the IK pose of each."""

    tool: Tool
    targets: list[np.ndarray]   # cubes of each target
    points: np.ndarray          # (K, 3) where the point of the tool goes: the center of the cubes of the target [m]
    phi: np.ndarray             # (K,) table angle [rad]
    q_ik: np.ndarray            # (K, 7) arm pose with the point of the tool there [rad]
    tilt: np.ndarray            # (K,) how far the tool points down [rad]
    yaw: np.ndarray             # (K,) how far the tool is turned sideways from pointing at the table [rad]
    blocked: list[np.ndarray]   # targets left in the block, because the arm or the tool would hit a cube


# Orientations tried in the finishing pass: tilt from 30 degrees up to 60 degrees down, and a turn
# sideways of up to 40 degrees, every 10 degrees
SEARCH_TILTS: np.ndarray = np.deg2rad(np.arange(-30, 61, 10))
SEARCH_YAWS: np.ndarray = np.deg2rad(np.arange(-40, 41, 10))
# How far the joints may move from the pose of the previous target in the finishing pass [rad]
MAX_SWING: float = 1.0


def search_orientation(robot: rtb.Robot, cell: Cell, hitboxes: Hitboxes, voxels: Voxels, present: np.ndarray,
                       point: np.ndarray, phi: float, q_start: np.ndarray, max_swing: float,
                       last: tuple[float, float]) -> tuple[float, float, np.ndarray] | None:
    """The first orientation (tilt, yaw) that reaches the point without touching a cube, with its IK pose.

    The orientations are tried from the closest to `last`, the one of the previous target: neighbours
    often need the same, and the tool does not swing between two targets. The IK starts from q_start,
    and a pose more than max_swing away from it does not count. None if no orientation works.
    """
    candidates = []
    for tilt in SEARCH_TILTS:
        for yaw in SEARCH_YAWS:
            distance = abs(tilt - last[0]) + abs(yaw - last[1])
            candidates.append((distance, tilt, yaw))
    candidates.sort(key=lambda candidate: candidate[0])

    p_W = cell.block_to_world(point, phi)[0]
    for _, tilt, yaw in candidates:
        target = cell.tip_target(p_W, tilt, yaw) * cell.tip.inv()
        solution = robot.ikine_LM(target, q0=q_start, seed=0)
        if not solution.success:
            continue
        # The IK can land on another configuration of the arm, with the base turned far round; going
        # there from the previous target would swing the whole arm through the block
        if np.linalg.norm(solution.q - q_start) > max_swing:
            continue
        if not hitboxes.touches(solution.q, phi, voxels, present):
            return float(tilt), float(yaw), solution.q
    return None


def make_plan(robot: rtb.Robot, cell: Cell, voxels: Voxels, tool: Tool = CHISEL,
              removed: np.ndarray | None = None, finish: bool = False, seed: int = 0) -> Plan:
    """The targets of the tool in the carving order, without the ones the hitboxes block (notebook 03).

    `removed` marks the cubes an earlier pass already took; the chisel only goes to the marble that is left.
    With `finish`, every target gets the first orientation that reaches it without touching a cube
    (search_orientation). The first target may take any configuration of the arm, and the next ones
    stay close to the pose of the previous target, so the whole pass keeps that configuration.
    """
    if removed is None:
        removed = np.zeros(len(voxels.centers), dtype=bool)
    if tool.cut == 1:
        targets = chisel_targets(voxels, removed)
        # The point of the chisel goes to the center of its cube
        points = []
        for cubes in targets:
            points.append(voxels.centers[cubes[0]])
        points = np.array(points)
    else:
        targets, points = rough_targets(voxels)

    order = carving_order(points)
    targets = [targets[k] for k in order]
    points = points[order]
    phi = cell.side_angle(side_of(points))
    q_ik = solve_poses(robot, cell, points, phi, seed)
    tilt = np.full(len(points), APPROACH_TILT)
    yaw = np.zeros(len(points))

    # Go over the targets in order, as the carving will, with the cubes still there at each one
    hitboxes = Hitboxes(robot, cell, tool)
    present = ~removed
    keep, blocked = [], []
    previous, last = None, (APPROACH_TILT, 0.0)
    for k, cubes in enumerate(targets):
        # The target goes first, since the point of the tool is meant to be inside it
        present[cubes] = False
        if finish:
            if previous is None:
                found = search_orientation(robot, cell, hitboxes, voxels, present, points[k], phi[k],
                                           q_ik[k], np.inf, last)
            else:
                found = search_orientation(robot, cell, hitboxes, voxels, present, points[k], phi[k],
                                           previous, MAX_SWING, last)
            if found is not None:
                tilt[k], yaw[k], q_ik[k] = found
                previous, last = q_ik[k], (tilt[k], yaw[k])
                keep.append(k)
                continue
        elif not hitboxes.touches(q_ik[k], phi[k], voxels, present):
            keep.append(k)
            continue
        blocked.append(k)
        present[cubes] = True  # the tool never removes them, so they stay in the way of the next targets

    return Plan(tool, [targets[k] for k in keep], points[keep], phi[keep], q_ik[keep], tilt[keep], yaw[keep],
                [targets[k] for k in blocked])


def is_cut(points: np.ndarray, size: float, cut: int) -> np.ndarray:
    """For each move between targets (len(points) - 1), whether the tool cuts its way to the next one.

    It cuts when both targets are on the same side and next to each other, sharing a face or an edge;
    otherwise it leaves the block and comes back.
    """
    side = side_of(points)
    same_side = side[1:] == side[:-1]
    # A face neighbour is one target away and an edge neighbour sqrt(2) targets; a corner (sqrt(3)) does not count
    distance = np.linalg.norm(points[1:] - points[:-1], axis=1)
    return same_side & (distance < 1.5 * cut * size)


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

    q0: np.ndarray           # (7,) arm pose at the first target
    moves: list[Move]
    phi: np.ndarray          # (T,) table angle at each step [rad]
    goal: np.ndarray         # (T, 3) point of the target in the block frame, NaN while the table turns [m]
    arrivals: np.ndarray     # step at which the tip arrives at each target after the first
    cut: np.ndarray          # (T,) cubes per side that the tool held at each step removes (Tool.cut)


def make_schedule(robot: rtb.Robot, cell: Cell, voxels: Voxels, plans: list[Plan],
                  retreats: tuple[float, ...] = (RETRACT,)) -> Schedule:
    """Go over the plans, one per tool and in this order, and keep when each move starts and ends.

    Between neighbours the tip cuts its way with resolved-rate control. Otherwise it backs out
    along the tool, the table turns if the side changes, the arm moves in joint space to the same
    distance in front of the next target, and the tip goes in with resolved-rate control.
    Between two plans the arm also stops at the toolbox to change the tool. When the joint-space move
    to the next target would go through the table, the arm folds at the toolbox pose, turns its base
    there and unfolds instead.
    With one distance in `retreats` the tool always backs out that far. With several (RETREATS),
    it takes the shortest whose way out and transfer (or way to the toolbox) touch neither a cube
    still in the block nor the table.
    """
    # All the targets of all the plans in one list, with the plan each one comes from
    points = np.concatenate([plan.points for plan in plans])
    angles = np.concatenate([plan.phi for plan in plans])
    q_ik = np.concatenate([plan.q_ik for plan in plans])
    tilts = np.concatenate([plan.tilt for plan in plans])
    yaws = np.concatenate([plan.yaw for plan in plans])
    plan_of = []
    for i, plan in enumerate(plans):
        plan_of.extend([i] * len(plan.points))
    # Which moves are cuts, plan by plan
    cut = []
    for i, plan in enumerate(plans):
        cut.extend(is_cut(plan.points, voxels.size, plan.tool.cut))
        if i < len(plans) - 1:
            cut.append(False)  # from the last target of a plan to the first of the next, the tool changes
    # The tool changes its orientation only out of the block: turning while it cuts can drive a joint
    # to its limit, so two neighbours with different orientations are not a cut
    for k in range(1, len(points)):
        if tilts[k] != tilts[k - 1] or yaws[k] != yaws[k - 1]:
            cut[k - 1] = False
    no_goal = np.full(3, np.nan)

    # For the adaptive retreat: the cubes of every target in order, and the hitboxes of each tool
    all_targets = [cubes for plan in plans for cubes in plan.targets]
    hitboxes = [Hitboxes(robot, cell, plan.tool) for plan in plans]

    def touches(path: np.ndarray, k: int, tool_plan: int, angle: float) -> bool:
        # Whether a hitbox touches a cube along the path, with the cubes still there when the tool
        # goes to target k: the statue and every target from k on
        present = voxels.is_statue.copy()
        for cubes in all_targets[k:]:
            present[cubes] = True
        for q_step in path:
            if hitboxes[tool_plan].touches(q_step, angle, voxels, present):
                return True
        return False

    def through_table(path: np.ndarray, tool_plan: int) -> bool:
        for q_step in path:
            if hitboxes[tool_plan].touches_table(q_step):
                return True
        return False

    def transfer(q_from: np.ndarray, q_to: np.ndarray, tool_plan: int) -> list[tuple[np.ndarray, np.ndarray]]:
        # The joint-space move between two targets, as (path, goal) pieces: straight in joint space, or,
        # when that line goes through the table, folded at the toolbox pose with the base turned there
        direct = joint_move(q_from, q_to, DT, robot.qlim)
        if not through_table(direct, tool_plan):
            return [(direct, q_to)]
        turned = TOOLBOX.copy()
        turned[0] = q_to[0]
        fold = joint_move(q_from, TOOLBOX, DT, robot.qlim)
        turn_base = joint_move(TOOLBOX, turned, DT, robot.qlim)
        unfold = joint_move(turned, q_to, DT, robot.qlim)
        return [(fold, TOOLBOX), (turn_base, turned), (unfold, q_to)]

    def tip_goal(k: int, back: float = 0.0) -> sm.SE3:
        p_W = cell.block_to_world(points[k], angles[k])[0]
        return cell.tip_target(p_W, tilts[k], yaws[k]) * sm.SE3(0.0, 0.0, -back)

    def ik_pose(k: int, back: float) -> np.ndarray:
        # The IK pose of a point in front of the target, found next to the IK pose of the target
        solution = robot.ikine_LM(tip_goal(k, back) * cell.tip.inv(), q0=q_ik[k], seed=0)
        assert solution.success, f"no IK pose {back} m in front of target {k}"
        return solution.q

    q = q_ik[0]
    moves: list[Move] = []
    phi, goal, tool_cut, arrivals = [angles[0]], [points[0]], [plans[0].tool.cut], []

    def add_move(path: np.ndarray, q_ref: np.ndarray, tip: sm.SE3 | None, angle: float, k: int) -> np.ndarray:
        start = len(phi)
        moves.append(Move(start, start + len(path), q_ref, tip))
        phi.extend([angle] * len(path))
        goal.extend([points[k]] * len(path))
        tool_cut.extend([plans[plan_of[k]].tool.cut] * len(path))
        return path[-1]

    def wait(table: np.ndarray, k: int) -> None:
        # Steps with the arm still: the table angle at each one, no goal, and the tool of target k
        phi.extend(table)
        goal.extend([no_goal] * len(table))
        tool_cut.extend([plans[plan_of[k]].tool.cut] * len(table))

    def retreat(k: int, q: np.ndarray) -> float:
        # How far to back out from target k - 1 before going to target k
        if len(retreats) == 1:
            return retreats[0]
        for back in retreats:
            out = servo(robot, cell, q, tip_goal(k - 1, back), ik_pose(k - 1, back), DT)
            if touches(out, k, plan_of[k - 1], angles[k - 1]) or through_table(out, plan_of[k - 1]):
                continue
            if plan_of[k] == plan_of[k - 1]:
                # The transfer to the next target
                pieces = transfer(out[-1], ik_pose(k, back), plan_of[k])
                across = np.concatenate([path for path, _ in pieces])
                if touches(across, k, plan_of[k], angles[k]):
                    continue
            else:
                # Between plans the arm goes to the toolbox instead
                to_box = joint_move(out[-1], TOOLBOX, DT, robot.qlim)
                if touches(to_box, k, plan_of[k - 1], angles[k - 1]) or through_table(to_box, plan_of[k - 1]):
                    continue
            return back
        return retreats[-1]  # none is clean: the longest

    def table_turn(k: int) -> np.ndarray:
        # The angles of the table from the side of target k - 1 to the side of target k (none if it is the same)
        if np.isclose(angles[k], angles[k - 1]):
            return np.empty(0)
        start = angles[k - 1]
        return turn(start, start + wrap_angle(angles[k] - start), DT)

    for k in range(1, len(points)):
        if cut[k - 1]:
            q = add_move(servo(robot, cell, q, tip_goal(k), q_ik[k], DT), q_ik[k], tip_goal(k), angles[k], k)
        else:
            # Back out of the block, along the tool
            back = retreat(k, q)
            q_back = ik_pose(k - 1, back)
            q = add_move(servo(robot, cell, q, tip_goal(k - 1, back), q_back, DT), q_back,
                         tip_goal(k - 1, back), angles[k - 1], k - 1)
            if plan_of[k] != plan_of[k - 1]:
                # Change the tool: to the toolbox in joint space, then wait while the tool is swapped.
                # The table turns to the next side in the meantime, if it has to
                path = joint_move(q, TOOLBOX, DT, robot.qlim)
                q = add_move(path, TOOLBOX, None, angles[k - 1], k - 1)
                table = table_turn(k)
                swap = round(TOOL_CHANGE_TIME / DT)
                if len(table) < swap:
                    table = np.append(table, np.full(swap - len(table), angles[k]))
                wait(table, k)
            else:
                # The table turns to the next side while the arm waits
                wait(table_turn(k), k)
            # Joint-space move to the front of the next target, then in with the controller
            q_front = ik_pose(k, back)
            if plan_of[k] != plan_of[k - 1]:
                # From the toolbox, turn the base first, with the arm still folded and away from the block:
                # the next plan may start in another configuration of the arm, and unfolding while the base
                # turns would sweep the tool through the block
                turned = TOOLBOX.copy()
                turned[0] = q_front[0]
                q = add_move(joint_move(q, turned, DT, robot.qlim), turned, None, angles[k], k)
                q = add_move(joint_move(q, q_front, DT, robot.qlim), q_front, None, angles[k], k)
            else:
                for path, goal_q in transfer(q, q_front, plan_of[k]):
                    q = add_move(path, goal_q, None, angles[k], k)
            q = add_move(servo(robot, cell, q, tip_goal(k), q_ik[k], DT), q_ik[k], tip_goal(k), angles[k], k)
        arrivals.append(len(phi) - 1)

    # A turn ends with the table within PHI_TOLERANCE of the new side (1 mm at the corner of the
    # block). The cuts then use the exact angle of the side, as if the PID held the table there.
    return Schedule(q0=q_ik[0], moves=moves, phi=np.array(phi), goal=np.array(goal), arrivals=np.array(arrivals),
                    cut=np.array(tool_cut))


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
    goal: np.ndarray        # (T, 3) point of the target in the block frame, NaN while the table turns [m]
    arrivals: np.ndarray    # step at which the tip arrives at each target after the first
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


def removals(robot: rtb.Robot, cell: Cell, voxels: Voxels, q: np.ndarray, phi: np.ndarray,
             cut: np.ndarray) -> np.ndarray:
    """Step at which each cube is removed, -1 if never: a cube goes the first time the tool reaches it."""
    removed_at = np.full(len(voxels.centers), -1)
    for step in range(len(q)):
        tip_W = robot.fkine(q[step], tool=cell.tip).t
        tip_B = cell.world_to_block(tip_W, phi[step])[0]
        cubes = cubes_at(tip_B, voxels.centers, voxels.size, cut[step])
        for cube in cubes:
            if removed_at[cube] < 0:  # only the first time
                removed_at[cube] = step
    return removed_at


def run(robot: rtb.Robot, cell: Cell, voxels: Voxels, schedule: Schedule, settings: Settings) -> Log:
    """Carve once along the schedule."""
    commands = None
    if not settings.closed_loop:
        # The open loop replays what the closed loop commands without noise, with the same posture task
        _, commands = joint_path(robot, cell, schedule, Settings(posture_task=settings.posture_task))
    q, _ = joint_path(robot, cell, schedule, settings, commands)
    return Log(t=np.arange(len(q)) * DT, q=q, phi=schedule.phi, goal=schedule.goal,
               arrivals=schedule.arrivals, removed_at=removals(robot, cell, voxels, q, schedule.phi, schedule.cut),
               voxels=voxels, settings=settings)


def save_log(log: Log, path: Path) -> None:
    """Save a run in one .npz file, with its block and its settings."""
    np.savez_compressed(path, t=log.t, q=log.q, phi=log.phi, goal=log.goal, arrivals=log.arrivals,
                        removed_at=log.removed_at, centers=log.voxels.centers,
                        is_statue=log.voxels.is_statue, size=log.voxels.size, **asdict(log.settings))


def load_log(path: Path) -> Log:
    """Load a run saved with save_log."""
    with np.load(path) as data:
        voxels = Voxels(data["centers"], data["is_statue"], data["size"].item())
        settings = Settings(**{f.name: data[f.name].item() for f in fields(Settings)})
        return Log(data["t"], data["q"], data["phi"], data["goal"], data["arrivals"],
                   data["removed_at"], voxels, settings)
