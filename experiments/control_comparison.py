"""Open against closed loop with noise on the joints: the 60 carvings of the pawn of notebook 06.

Run from the root of the repository:  python -m experiments.control_comparison --jobs 10
"""

import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import roboticstoolbox as rtb

from sculptor.carving import Schedule, Settings, make_plan, make_schedule, run, save_log
from sculptor.cell import Cell
from sculptor.evaluation import summarize
from sculptor.model import MODELS, STATUE_HEIGHT, Voxels, voxelize

RESULTS = Path(__file__).resolve().parents[1] / "results" / "06_control_comparison"

# Noise on every joint at every step of a move [rad], and the seeds of the noise
NOISE_LEVELS = [0.0, 0.001, 0.005]
SEEDS = range(5)

# The runs whose whole log is kept, for the figures and the animation of notebook 06
KEPT = [Settings(closed_loop=c, noise_std=n, seed=0) for c in (True, False) for n in (0.001, 0.005)]

warnings.filterwarnings("ignore", category=SyntaxWarning)

# Each worker process builds these once
_robot, _cell, _voxels, _schedule = None, None, None, None


def _start_worker(voxels: Voxels, schedule: Schedule) -> None:
    global _robot, _cell, _voxels, _schedule
    warnings.filterwarnings("ignore", category=SyntaxWarning)
    _robot, _cell, _voxels, _schedule = rtb.models.Panda(), Cell(), voxels, schedule


def _one_run(settings: Settings) -> dict:
    log = run(_robot, _cell, _voxels, _schedule, settings)
    if settings in KEPT:
        loop = "closed" if settings.closed_loop else "open"
        save_log(log, RESULTS / "logs" / f"{loop}_{settings.noise_std}.npz")
    return summarize(_robot, _cell, log)


def main(jobs: int = 10) -> pd.DataFrame:
    """Run the 60 carvings and save one row per run in runs.csv."""
    (RESULTS / "logs").mkdir(parents=True, exist_ok=True)
    robot, cell = rtb.models.Panda(), Cell()
    voxels = voxelize(MODELS / "Chess_Pawn.stl", STATUE_HEIGHT)
    schedule = make_schedule(robot, cell, voxels, [make_plan(robot, cell, voxels)])

    settings = [Settings(closed_loop=c, posture_task=p, noise_std=n, seed=s)
                for c in (True, False) for p in (True, False) for n in NOISE_LEVELS for s in SEEDS]
    with ProcessPoolExecutor(jobs, initializer=_start_worker, initargs=(voxels, schedule)) as pool:
        rows = list(pool.map(_one_run, settings))
    runs = pd.DataFrame(rows)
    runs.to_csv(RESULTS / "runs.csv", index=False)
    return runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=10)
    print(main(parser.parse_args().jobs))
