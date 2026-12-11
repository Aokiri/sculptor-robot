"""Frames of the table, the block on it and the chisel tip, and the tools the hand can hold."""

from dataclasses import dataclass

import numpy as np
import spatialmath as sm

from sculptor.model import CUBE_SIZE

# Center of the table top in the world (robot base) frame, away from the hand at qr
TABLE_TOP = sm.SE3(0.75, 0.0, 0.2)
# The table is a cylinder from the floor to the table top, this wide [m]
TABLE_RADIUS: float = 0.22

# The chisel is held along the z axis of the end-effector, so its tip is a fixed offset
CHISEL_LENGTH: float = 0.15
# The point sticks out 0.105 m past the fingers; the rest of the chisel is held between them
TIP = sm.SE3(0.0, 0.0, 0.105)

# 20 degrees is the smallest tilt that reaches every cube (notebook 03); 30 leaves a margin
APPROACH_TILT: float = np.deg2rad(30)

# The block is square, so the table shows it one face at a time and the arm carves that side
N_SIDES: int = 4

# The tip is a cone one cube long and half a cube wide, and only its point removes cubes.
# The body is thinner than the base of the tip, like a real point chisel.
TIP_LENGTH: float = CUBE_SIZE
TIP_WIDTH: float = CUBE_SIZE / 2
CHISEL_RADIUS: float = CUBE_SIZE / 5


@dataclass(frozen=True)
class Tool:
    """A tool the hand holds along its z axis: a straight body that ends in a point."""

    name: str
    tip: sm.SE3     # pose of the point in the frame of the hand
    length: float   # from the fingers to the point [m]
    width: float    # of the part that cuts [m]
    cut: int        # cubes per side it removes at once: 1, or 2 for a group of 2 x 2 x 2


# The chisel of the minimum, and a roughing tool that takes a group of 2 x 2 x 2 marble cubes.
# Both have their point at TIP, so the kinematics (cell.tip) do not change with the tool.
# The rough tool is a bit narrower than the group, so its hitboxes do not touch the cubes around it.
CHISEL = Tool("chisel", TIP, CHISEL_LENGTH, TIP_WIDTH, 1)
ROUGH = Tool("rough", TIP, CHISEL_LENGTH, 0.05, 2)


def wrap_angle(angle: np.ndarray | float) -> np.ndarray | float:
    """The same angle between -pi and pi, so a turn by it goes the short way round."""
    return np.arctan2(np.sin(angle), np.cos(angle))


class Cell:
    """Pose of the table top in the world and of the chisel tip on the hand."""

    def __init__(self, table_top: sm.SE3 = TABLE_TOP, tip: sm.SE3 = TIP) -> None:
        self._table_top = table_top
        self._tip = tip

    @property
    def table_top(self) -> sm.SE3:
        return self._table_top

    @property
    def tip(self) -> sm.SE3:
        return self._tip

    def block_pose(self, phi: float) -> sm.SE3:
        """Pose of the block frame in the world, with the table turned by phi."""
        return self._table_top * sm.SE3.Rz(phi)

    def block_to_world(self, p_B: np.ndarray, phi: float) -> np.ndarray:
        """Points from the block frame to the world, as an (N, 3) array."""
        p_B = np.atleast_2d(p_B)
        return (self.block_pose(phi) * p_B.T).T

    def world_to_block(self, p_W: np.ndarray, phi: float) -> np.ndarray:
        """Points from the world to the block frame, as an (N, 3) array."""
        p_W = np.atleast_2d(p_W)
        return (self.block_pose(phi).inv() * p_W.T).T

    def side_angle(self, side: np.ndarray) -> np.ndarray:
        """Angle of the table that brings a side of the block in front of the robot.

        Side k points along the angle 2 pi k / N_SIDES of the block frame; the table turns it
        until it points from the axis of the table toward the base of the robot.
        """
        x, y = self._table_top.t[:2]
        return np.arctan2(-y, -x) - side * 2 * np.pi / N_SIDES

    def tip_target(self, p_W: np.ndarray, tilt: float = APPROACH_TILT, yaw: float = 0.0) -> sm.SE3:
        """Pose of the chisel tip at a point of the world, pointing at the table, tilted down by tilt
        and turned sideways by yaw (which is a turn about the vertical, used mostly for the finishing pass)."""
        x, y = self._table_top.t[:2]
        # This one is readed left to right, important.
        return sm.SE3(p_W) * sm.SE3.Rz(np.arctan2(y, x) + yaw) * sm.SE3.Ry(np.pi / 2 + tilt)