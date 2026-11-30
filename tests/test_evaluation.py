from dataclasses import replace

import numpy as np
import pytest
import spatialmath as sm

from sculptor import evaluation
from sculptor.carving import DT, Log, Move, Schedule, Settings
from sculptor.cell import Cell
from sculptor.model import Voxels


@pytest.fixture
def quarter_turn(monkeypatch):
    # At 45 degrees the last cube passes directly below these two fixed spheres.
    class FixedHitboxes:
        count = {"panda_hand": 1, "chisel": 1}

        def __init__(self, robot, cell):
            pass

        def world(self, q):
            xy = np.sqrt(0.5)
            return np.array([[xy, xy, 0.01], [xy, xy, 0.025]]), np.array([0.01, 0.01])

    monkeypatch.setattr(evaluation, "Hitboxes", FixedHitboxes)
    phi = np.deg2rad([0, 0, 45, 90])
    target = np.array([0, -1, -1, -1])
    voxels = Voxels(np.array([[2.0, 0, 0.01], [1.0, 0, 0.01]]), np.array([False, True]), 0.02)
    log = Log(np.arange(4) * DT, np.zeros((4, 7)), phi, target, np.array([], dtype=int),
              np.array([-1, -1]), voxels, Settings())
    schedule = Schedule(log.q[0], [], phi, target, log.arrivals)
    return Cell(table_top=sm.SE3()), log, schedule


@pytest.mark.parametrize("removed_at, expected_parts", [
    (-1, ["panda_hand", "chisel"]), (1, []), (2, ["panda_hand", "chisel"]),
])
def test_turn_checks_last_cube_at_logged_angle_before_removal(quarter_turn, removed_at, expected_parts):
    cell, log, schedule = quarter_turn
    # Only the measured angle passes the cube at this sample.
    schedule = replace(schedule, phi=np.deg2rad([0, 0, 90, 90]))
    log = replace(log, removed_at=np.array([-1, removed_at]))
    trace = evaluation.contact_trace(None, cell, log, schedule)
    assert [(h.step, h.move, h.voxel, h.part) for h in trace] == [
        (2, None, 1, part) for part in expected_parts
    ]
    if expected_parts:
        np.testing.assert_allclose([h.clearance for h in trace], [-0.02, -0.005])
    assert evaluation.hitbox_contacts(None, cell, log, schedule) == 0


@pytest.mark.parametrize("target, removed_at, expected_steps", [
    (0, -1, 1), (0, 3, 1), (0, 2, 0), (0, 1, 0), (1, -1, 0),
])
def test_joint_move_excludes_target_and_counts_each_step_once(quarter_turn, target, removed_at, expected_steps):
    cell, log, schedule = quarter_turn
    log = replace(log, target=np.full(4, target), removed_at=np.array([-1, removed_at]))
    move = Move(2, 3, log.q[2], None)
    schedule = replace(schedule, moves=[move], target=log.target)
    trace = evaluation.contact_trace(None, cell, log, schedule)
    assert [(h.step, h.move, h.sphere, h.voxel) for h in trace] == (
        [(2, 0, 0, 1), (2, 0, 1, 1)] if expected_steps else [])
    assert evaluation.hitbox_contacts(None, cell, log, schedule) == expected_steps


def test_cartesian_move_is_outside_the_trace(quarter_turn):
    cell, log, schedule = quarter_turn
    log = replace(log, target=np.zeros(4, dtype=int))
    schedule = replace(schedule, moves=[Move(1, 4, log.q[1], sm.SE3())], target=log.target)
    assert evaluation.contact_trace(None, cell, log, schedule) == []
