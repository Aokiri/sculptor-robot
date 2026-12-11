"""Resolved-rate control of the chisel tip, with a posture task in the null space, and moves in joint space."""

import numpy as np
import roboticstoolbox as rtb
import spatialmath as sm

from sculptor.cell import Cell

# Gains of the task and of the posture task, set by hand. With 3 the tip reaches a neighbouring
# cube in about a second (notebook 04); the posture task pulls a bit slower, so it never leads.
GAIN: float = 3.0
K0: float = 2.0

# A target counts as reached when the tip is this close to it [m]
TOLERANCE: float = 0.001

# Gain of the joint-space moves between sides: the joints cover 0.1 of what is left at every 0.05 s
# step, or less when a joint would go past its speed limit (limit_speed). These moves cross empty
# space, so a plain proportional move is enough
K_JOINT: float = 2.0

# The arm backs out this far along the chisel axis before it moves elsewhere [m] (notebook 04)
RETRACT: float = 0.09

# Largest speed of each joint of the Panda [rad/s]. A command above it is scaled down as a whole
MAX_SPEED: np.ndarray = rtb.models.Panda().qdlim[:7]

# Steps after which a move that has not reached its target is an error
MAX_STEPS: int = 600


def limit_speed(qd: np.ndarray) -> np.ndarray:
    """The joint velocity scaled down until no joint goes faster than its limit.

    Every joint is divided by the same number, so the arm still moves in the same direction.
    """
    # How many times its limit the fastest joint asks for; at most 1 leaves the command as it is
    ratio = np.max(np.abs(qd) / MAX_SPEED)
    return qd / max(1.0, ratio)


def rrmc(robot: rtb.Robot, cell: Cell, q: np.ndarray, target: sm.SE3, q_posture: np.ndarray,
         axis: bool = True, gain: float = GAIN, k0: float = K0) -> np.ndarray:
    """Joint velocities that move the chisel tip toward the target.

    The task is the position of the tip and, with axis=True, also the direction of the chisel.
    The posture task pulls the joints toward q_posture without moving the tip.
    """
    T = robot.fkine(q, tool=cell.tip)
    J = robot.jacob0(q, tool=cell.tip)
    error = target.t - T.t
    if axis:
        # a x a*: zero when the chisel points along the target axis, otherwise the axis to turn about
        error = np.concatenate([error, np.cross(T.R[:, 2], target.R[:, 2])])
    else:
        J = J[:3]
    J_pinv = np.linalg.pinv(J)
    # The posture task, projected on the null space of J so it never moves the tip
    P = np.eye(robot.n) - J_pinv @ J
    return limit_speed(gain * J_pinv @ error + P @ (k0 * (q_posture - q)))


def servo(robot: rtb.Robot, cell: Cell, q: np.ndarray, target: sm.SE3, q_posture: np.ndarray, dt: float,
          tol: float = TOLERANCE) -> np.ndarray:
    """Joints at every step (steps, 7) while the controller brings the tip to target.

    A joint that reaches one of its limits stays there, as on the real arm.
    """
    path = []
    for _ in range(MAX_STEPS):  # at most 600 steps, 30 s
        q = q + rrmc(robot, cell, q, target, q_posture) * dt  # one step of the controller, integrated
        q = np.clip(q, robot.qlim[0], robot.qlim[1]) # a joint at its limit stays there
        path.append(q)
        if np.linalg.norm(target.t - robot.fkine(q, tool=cell.tip).t) < tol:  # within 1mm: arrived
            return np.array(path)
    raise RuntimeError("the tip did not reach its target")


def joint_velocity(q: np.ndarray, q_goal: np.ndarray, gain: float = K_JOINT) -> np.ndarray:
    """Joint velocity [rad/s] of a move in joint space: proportional to what is left to the goal."""
    return limit_speed(gain * (q_goal - q))


def joint_move(q: np.ndarray, q_goal: np.ndarray, dt: float, limits: np.ndarray, tol: float = 1e-3) -> np.ndarray:
    """Joints at every step (steps, 7) of a move in joint space, until q_goal is within tol."""
    path = []
    while np.linalg.norm(q_goal - q) > tol:
        if len(path) == MAX_STEPS:
            raise RuntimeError("the joint-space move did not reach its goal")
        q = np.clip(q + joint_velocity(q, q_goal) * dt, limits[0], limits[1])
        path.append(q)
    return np.array(path)