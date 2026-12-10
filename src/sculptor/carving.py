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
    marble_left = np.flatnonzero(~voxels.is_statue & ~removed)
    return [np.array([cube]) for cube in marble_left]


def lay_groups(voxels: Voxels, shift: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    """Groups of 2 x 2 x 2 cubes without statue, starting `shift` cubes (0 or 1 per axis) from the corner
    of the block, and the point of the tool for each group (K, 3): the center of the whole group."""
    corner = voxels.centers.min(axis=0)
    # Position of every cube on the grid of the block, counted in cubes from the corner
    grid = np.round((voxels.centers - corner) / voxels.size).astype(int)
    # Cubes that fall in the same group share the same (x // 2, y // 2, z // 2)
    groups: dict[tuple[int, int, int], list[int]] = {}
    for cube, (x, y, z) in enumerate(grid - shift):
        groups.setdefault((x // 2, y // 2, z // 2), []).append(cube)
    kept, points = [], []
    for key, cubes in groups.items():
        # Grid position of the first cube of the whole group, which can be outside the block
        first = 2 * np.array(key) + shift
        if first[2] < 0:
            continue  # the group would reach under the block, into the table
        if voxels.is_statue[cubes].any():
            continue
        kept.append(np.array(cubes))
        points.append(corner + (first + 0.5) * voxels.size)
    return kept, np.array(points)


def rough_targets(voxels: Voxels) -> tuple[list[np.ndarray], np.ndarray]:
    """The groups of the rough tool and the point of the tool for each (lay_groups), laid on the block to
    cover as much marble as possible.

    Along each axis the groups can start on the first or on the second cube of the block; of the 8 ways
    to lay them, we keep the one that covers the most cubes. At the sides and the top of the block a group
    can be cut short, and the tool still goes to the center of the whole group, partly outside the block.
    Otherwise the outer layer left out of the groups would stay in the way of the tool.
    """
    best, best_points, best_covered = [], np.empty((0, 3)), 0
    for shift in itertools.product([0, 1], repeat=3):
        groups, points = lay_groups(voxels, np.array(shift))
        covered = sum(len(cubes) for cubes in groups)
        if covered > best_covered:
            best, best_points, best_covered = groups, points, covered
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
    # Sorted by height (top first), then by side, then by how far it sticks out toward the robot (most first)
    keys = [(-points[k, 2], side[k], -out[k]) for k in range(len(points))]
    return np.array(sorted(range(len(points)), key=lambda k: keys[k]))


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


#Generated by LLM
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


#Generated by LLM
def search_orientation(robot: rtb.Robot, cell: Cell, hitboxes: Hitboxes, voxels: Voxels, present: np.ndarray,
                       point: np.ndarray, phi: float, q_start: np.ndarray, max_swing: float,
                       last: tuple[float, float]) -> tuple[float, float, np.ndarray] | None:
    """The first orientation (tilt, yaw) that reaches the point without touching a cube, with its IK pose.

    The orientations are tried from the closest to `last`, the one of the previous target: neighbours
    often need the same, and the tool does not swing between two targets. The IK starts from q_start,
    and a pose more than max_swing away from it does not count. None if no orientation works.
    """
    candidates = []
    for tilt, yaw in itertools.product(SEARCH_TILTS, SEARCH_YAWS):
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


#Generated by LLM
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

    # Go over the targets in order, as the carving will, with the cubes still there at each one
    hitboxes = Hitboxes(robot, cell, tool)
    if finish:
        tilt, yaw, q_ik, blocked = finishing_pass(robot, cell, hitboxes, voxels, targets, points, phi, q_ik, removed)
    else:
        tilt = np.full(len(points), APPROACH_TILT)
        yaw = np.zeros(len(points))
        blocked = hitboxes.blocked(voxels, targets, phi, q_ik, removed)
    keep = [k for k in range(len(targets)) if k not in blocked]

    return Plan(tool, [targets[k] for k in keep], points[keep], phi[keep], q_ik[keep], tilt[keep], yaw[keep],
                [targets[k] for k in blocked])


#Generated by LLM
def finishing_pass(robot: rtb.Robot, cell: Cell, hitboxes: Hitboxes, voxels: Voxels, targets: list[np.ndarray],
                   points: np.ndarray, phi: np.ndarray, q_ik: np.ndarray,
                   removed: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """The orientation of the tool and the IK pose of every target, in order, for the finishing pass.

    Each target gets the first orientation that reaches it without touching a cube still there
    (search_orientation). The first target may take any configuration of the arm, and the next ones
    stay close to the pose of the previous target, so the whole pass keeps that configuration.
    Returns the tilt, the yaw and the IK pose of each target, and the positions of the targets that
    no orientation reaches.
    """
    tilt = np.full(len(points), APPROACH_TILT)
    yaw = np.zeros(len(points))
    q_ik = q_ik.copy()
    present = ~removed
    blocked = []
    previous, last = None, (APPROACH_TILT, 0.0)
    for k, cubes in enumerate(targets):
        # The target goes first, since the point of the tool is meant to be inside it
        present[cubes] = False
        if previous is None:
            q_start, max_swing = q_ik[k], np.inf
        else:
            q_start, max_swing = previous, MAX_SWING
        found = search_orientation(robot, cell, hitboxes, voxels, present, points[k], phi[k], q_start, max_swing, last)
        if found is None:
            blocked.append(k)
            present[cubes] = True  # the tool never removes them, so they stay in the way of the next targets
            continue
        tilt[k], yaw[k], q_ik[k] = found
        previous, last = q_ik[k], (tilt[k], yaw[k])
    return tilt, yaw, q_ik, blocked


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


class Scheduler:
    """Goes over the plans, one per tool and in this order, and keeps when each move starts and ends.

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

    def __init__(self, robot: rtb.Robot, cell: Cell, voxels: Voxels, plans: list[Plan],
                 retreats: tuple[float, ...] = (RETRACT,)) -> None:
        self._robot = robot
        self._cell = cell
        self._voxels = voxels
        self._plans = plans
        self._retreats = retreats
        # All the targets of all the plans in one list, with the plan each one comes from
        self._points = np.concatenate([plan.points for plan in plans])
        self._angles = np.concatenate([plan.phi for plan in plans])
        self._q_ik = np.concatenate([plan.q_ik for plan in plans])
        self._tilts = np.concatenate([plan.tilt for plan in plans])
        self._yaws = np.concatenate([plan.yaw for plan in plans])
        self._plan_of = []
        for i, plan in enumerate(plans):
            self._plan_of.extend([i] * len(plan.points))
        self._is_cut = self._cuts()
        # For the adaptive retreat: the cubes of every target in order, and the hitboxes of each tool
        self._all_targets = [cubes for plan in plans for cubes in plan.targets]
        self._hitboxes = [Hitboxes(robot, cell, plan.tool) for plan in plans]
        # What the schedule keeps, step by step
        self._moves: list[Move] = []
        self._phi = [self._angles[0]]
        self._goal = [self._points[0]]
        self._tool_cut = [plans[0].tool.cut]
        self._arrivals: list[int] = []

    def make(self) -> Schedule:
        """The schedule of the whole carving."""
        q = self._q_ik[0]
        for k in range(1, len(self._points)):
            if self._is_cut[k - 1]:
                q = self._go_in(k, q)
            else:
                q = self._reposition(k, q)
            self._arrivals.append(len(self._phi) - 1)
        # A turn ends with the table within PHI_TOLERANCE of the new side (1 mm at the corner of the
        # block). The cuts then use the exact angle of the side, as if the PID held the table there.
        return Schedule(q0=self._q_ik[0], moves=self._moves, phi=np.array(self._phi), goal=np.array(self._goal),
                        arrivals=np.array(self._arrivals), cut=np.array(self._tool_cut))

    def _cuts(self) -> list[bool]:
        """Which moves are cuts, plan by plan: the move from target k to target k + 1 is cut[k]."""
        cut = []
        for i, plan in enumerate(self._plans):
            cut.extend(is_cut(plan.points, self._voxels.size, plan.tool.cut))
            if i < len(self._plans) - 1:
                cut.append(False)  # from the last target of a plan to the first of the next, the tool changes
        # The tool changes its orientation only out of the block: turning while it cuts can drive a joint
        # to its limit, so two neighbours with different orientations are not a cut
        for k in range(1, len(self._points)):
            if self._tilts[k] != self._tilts[k - 1] or self._yaws[k] != self._yaws[k - 1]:
                cut[k - 1] = False
        return cut

    def _reposition(self, k: int, q: np.ndarray) -> np.ndarray:
        """From target k - 1 to target k when they are not neighbours: out, across and in again."""
        back = self._retreat(k, q)
        q = self._back_out(k - 1, back, q)
        q_front = self._ik_pose(k, back)
        if self._plan_of[k] != self._plan_of[k - 1]:
            q = self._change_tool(k, q, q_front)
        else:
            # The table turns to the next side while the arm waits, then the arm goes in front of the target
            self._wait(self._table_turn(k), k)
            for path, goal_q in self._transfer(q, q_front, self._plan_of[k]):
                q = self._add_move(path, goal_q, None, self._angles[k], k)
        return self._go_in(k, q)

    def _go_in(self, k: int, q: np.ndarray) -> np.ndarray:
        """The tip to target k with the controller."""
        path = servo(self._robot, self._cell, q, self._tip_goal(k), self._q_ik[k], DT)
        return self._add_move(path, self._q_ik[k], self._tip_goal(k), self._angles[k], k)

    def _back_out(self, k: int, back: float, q: np.ndarray) -> np.ndarray:
        """The tip backs out of target k along the tool, by `back` metres, with the controller."""
        q_back = self._ik_pose(k, back)
        path = servo(self._robot, self._cell, q, self._tip_goal(k, back), q_back, DT)
        return self._add_move(path, q_back, self._tip_goal(k, back), self._angles[k], k)

    def _change_tool(self, k: int, q: np.ndarray, q_front: np.ndarray) -> np.ndarray:
        """To the toolbox, wait while the tool is swapped (the table turns meanwhile if it has to), and
        on to the front of target k, the first of the next plan."""
        path = joint_move(q, TOOLBOX, DT, self._robot.qlim)
        q = self._add_move(path, TOOLBOX, None, self._angles[k - 1], k - 1)
        table = self._table_turn(k)
        swap = round(TOOL_CHANGE_TIME / DT)
        if len(table) < swap:
            table = np.append(table, np.full(swap - len(table), self._angles[k]))
        self._wait(table, k)
        # Turn the base first, with the arm still folded and away from the block: the next plan may start
        # in another configuration of the arm, and unfolding while the base turns would sweep the tool
        # through the block
        turned = TOOLBOX.copy()
        turned[0] = q_front[0]
        q = self._add_move(joint_move(q, turned, DT, self._robot.qlim), turned, None, self._angles[k], k)
        return self._add_move(joint_move(q, q_front, DT, self._robot.qlim), q_front, None, self._angles[k], k)

    def _retreat(self, k: int, q: np.ndarray) -> float:
        """How far to back out from target k - 1 before going to target k."""
        if len(self._retreats) == 1:
            return self._retreats[0]
        before, after = self._plan_of[k - 1], self._plan_of[k]
        for back in self._retreats:
            out = servo(self._robot, self._cell, q, self._tip_goal(k - 1, back), self._ik_pose(k - 1, back), DT)
            if self._touches(out, k, before, self._angles[k - 1]) or self._through_table(out, before):
                continue
            if after == before:
                # The transfer to the next target
                pieces = self._transfer(out[-1], self._ik_pose(k, back), after)
                across = np.concatenate([path for path, _ in pieces])
                if self._touches(across, k, after, self._angles[k]):
                    continue
            else:
                # Between plans the arm goes to the toolbox instead
                to_box = joint_move(out[-1], TOOLBOX, DT, self._robot.qlim)
                if self._touches(to_box, k, before, self._angles[k - 1]) or self._through_table(to_box, before):
                    continue
            return back
        return self._retreats[-1]  # none is clean: the longest

    def _transfer(self, q_from: np.ndarray, q_to: np.ndarray, tool_plan: int) -> list[tuple[np.ndarray, np.ndarray]]:
        """The joint-space move between two targets, as (path, goal) pieces: straight in joint space, or,
        when that line goes through the table, folded at the toolbox pose with the base turned there."""
        direct = joint_move(q_from, q_to, DT, self._robot.qlim)
        if not self._through_table(direct, tool_plan):
            return [(direct, q_to)]
        turned = TOOLBOX.copy()
        turned[0] = q_to[0]
        fold = joint_move(q_from, TOOLBOX, DT, self._robot.qlim)
        turn_base = joint_move(TOOLBOX, turned, DT, self._robot.qlim)
        unfold = joint_move(turned, q_to, DT, self._robot.qlim)
        return [(fold, TOOLBOX), (turn_base, turned), (unfold, q_to)]

    def _table_turn(self, k: int) -> np.ndarray:
        """The angles of the table from the side of target k - 1 to the side of target k (none if it is the same)."""
        if np.isclose(self._angles[k], self._angles[k - 1]):
            return np.empty(0)
        start = self._angles[k - 1]
        return turn(start, start + wrap_angle(self._angles[k] - start), DT)

    def _touches(self, path: np.ndarray, k: int, tool_plan: int, angle: float) -> bool:
        """Whether a hitbox touches a cube along the path, with the cubes still there when the tool goes to
        target k: the statue and every target from k on."""
        present = self._voxels.is_statue.copy()
        for cubes in self._all_targets[k:]:
            present[cubes] = True
        for q_step in path:
            if self._hitboxes[tool_plan].touches(q_step, angle, self._voxels, present):
                return True
        return False

    def _through_table(self, path: np.ndarray, tool_plan: int) -> bool:
        """Whether a hitbox goes into the table along the path."""
        for q_step in path:
            if self._hitboxes[tool_plan].touches_table(q_step):
                return True
        return False

    def _tip_goal(self, k: int, back: float = 0.0) -> sm.SE3:
        """The pose of the tip at target k, or `back` metres before it along the tool."""
        p_W = self._cell.block_to_world(self._points[k], self._angles[k])[0]
        return self._cell.tip_target(p_W, self._tilts[k], self._yaws[k]) * sm.SE3(0.0, 0.0, -back)

    def _ik_pose(self, k: int, back: float) -> np.ndarray:
        """The IK pose of a point in front of target k, found next to the IK pose of the target."""
        solution = self._robot.ikine_LM(self._tip_goal(k, back) * self._cell.tip.inv(), q0=self._q_ik[k], seed=0)
        assert solution.success, f"no IK pose {back} m in front of target {k}"
        return solution.q

    def _add_move(self, path: np.ndarray, q_ref: np.ndarray, tip: sm.SE3 | None, angle: float, k: int) -> np.ndarray:
        """Keep one move toward target k; returns where the arm ends."""
        start = len(self._phi)
        self._moves.append(Move(start, start + len(path), q_ref, tip))
        self._phi.extend([angle] * len(path))
        self._goal.extend([self._points[k]] * len(path))
        self._tool_cut.extend([self._plans[self._plan_of[k]].tool.cut] * len(path))
        return path[-1]

    def _wait(self, table: np.ndarray, k: int) -> None:
        """Steps with the arm still: the table angle at each one, no goal, and the tool of target k."""
        self._phi.extend(table)
        self._goal.extend([np.full(3, np.nan)] * len(table))
        self._tool_cut.extend([self._plans[self._plan_of[k]].tool.cut] * len(table))


def make_schedule(robot: rtb.Robot, cell: Cell, voxels: Voxels, plans: list[Plan],
                  retreats: tuple[float, ...] = (RETRACT,)) -> Schedule:
    """The schedule of a carving with these plans and retreats (see Scheduler)."""
    return Scheduler(robot, cell, voxels, plans, retreats).make()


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
        # Only the first time the tool reaches a cube counts
        new = cubes[removed_at[cubes] < 0]
        removed_at[new] = step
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