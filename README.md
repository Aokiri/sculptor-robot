# Sculptor Robot

<p align="center">
  <img src="docs/media/banner.png" alt="The Panda carving a pawn out of the marble block, in four stages" width="100%">
</p>

A Panda arm carves a statue out of a marble block that sits on a rotating table. Everything is simulated, with Python and the Robotics Toolbox for the control and Swift for the 3D view.

Midterm project of *Robot Control Applications* (SUPSI). The minimum is done: the scene, the frames, the voxelization of a 3D model, the reach and collision checks, the controller of the arm, the table following a motion profile with a PID, the full carving of the pawn (`carving.run`, saved as a log), the comparison of open and closed loop with noise on the joints, and the replay with the model on top. The extensions come next.

<table>
  <tr>
    <td width="33%"><img src="results/recordings/00_swift_prototype_removing.gif" alt="Cubes removed one by one"></td>
    <td width="33%"><img src="results/recordings/01_cell_frames_turn.gif" alt="The block turning with the table"></td>
    <td width="33%"><img src="results/recordings/02_voxelization_block.gif" alt="The pawn model filled with cubes"></td>
  </tr>
  <tr>
    <td>Cubes removed by their id (notebook 00)</td>
    <td>The block turns with the table (notebook 01)</td>
    <td>The 3D model of the pawn turned into cubes (notebook 02)</td>
  </tr>
  <tr>
    <td width="33%"><img src="results/recordings/03_reachability_poses.gif" alt="The arm at the poses of the carving order"></td>
    <td width="33%"><img src="results/recordings/04_arm_control_carving.gif" alt="The arm carving the first side of the top layer"></td>
    <td width="33%"><img src="results/recordings/05_table_control_carving.gif" alt="The PID turning the table between two sides"></td>
  </tr>
  <tr>
    <td>The arm at each cube of the carving order (notebook 03)</td>
    <td>The arm carving with the controller, and moving to the next side (notebook 04)</td>
    <td>The pawn model carved, with the PID turning the table to the next side (notebook 05)</td>
  </tr>
  <tr>
    <td width="33%"><img src="results/recordings/07_replay_carving.gif" alt="The whole carving played back from its log"></td>
    <td width="33%"><img src="results/recordings/07_replay_model.gif" alt="The carved pawn with the model on top"></td>
    <td width="33%"></td>
  </tr>
  <tr>
    <td>The whole carving played back from its log (notebook 07)</td>
    <td>The carved pawn with the 3D model on top (notebook 07)</td>
    <td></td>
  </tr>
</table>

## Carving loop

The block is made of small cubes (voxels). We take a 3D model of the statue, and every voxel that is not part of it has to go. The robot touches those voxels one by one and they disappear. The table turns, so the robot always works on the side in front of it.

```mermaid
flowchart TD
    A["3D model of the statue"] --> B["Voxelize the model"]
    B --> C["Turn the table to the next side (motion profile and PID)"]
    C --> D["Find the next cube in the world"]
    D --> E["Move the tool there (resolved-rate control)"]
    E --> F["Remove the touched cube and save the step"]
    F --> G{"Side done?"}
    G -- no --> D
    G -- yes --> H{"Statue done?"}
    H -- no --> C
    H -- yes --> I["Replay in Swift and make the plots"]
```

**1. Voxelize.** The model is scaled to the block and turned into cubes. Block minus statue = the cubes to remove.

**2. Turn the table.** The table follows a smooth motion profile to the angle of the next side, and a PID on its angle makes it follow the profile. The arm waits until the table stops.

**3. Find the cube.** Each cube is known in the block frame. With the table rotated by $\varphi$, in the world it is:

$$\tilde{\mathbf{p}}^W = \mathbf{T}^W_T\,\mathbf{T}_z(\varphi)\,\tilde{\mathbf{p}}^B, \qquad \tilde{\mathbf{p}} = \begin{bmatrix} \mathbf{p} \\ 1 \end{bmatrix}$$

The formula is in homogeneous coordinates: $\mathbf{T}^W_T$ and $\mathbf{T}_z(\varphi)$, the rotation about z, are 4 x 4 matrices, and the point carries a 1 as its fourth coordinate. The table frame is only shifted from the world, so it is the same as $\mathbf{p}^W = \mathbf{t}^W_T + \mathbf{R}_z(\varphi)\,\mathbf{p}^B$, with the 3 x 3 rotation $\mathbf{R}_z(\varphi)$ and the position $\mathbf{t}^W_T$ of the table top. In the code, `SE3.Rz(phi)` is the 4 x 4 rotation and `SE3 * p` adds the 1 by itself.

**4. Move the tool.** Closed-loop resolved-rate control drives the tip of the chisel to the cube. The error $\mathbf{e}$ holds the position of the tip, $\mathbf{x}^\ast - \mathbf{k}(\mathbf{q})$, and the axis of the chisel, $\mathbf{a} \times \mathbf{a}^\ast$. The Panda has more joints than the task needs, so a second task in the null space pulls the arm toward the IK pose of the target:

$$\dot{\mathbf{q}} = \lambda \mathbf{J}^+ \mathbf{e} + (\mathbf{I} - \mathbf{J}^+\mathbf{J})\, k_0 (\mathbf{q}_{IK} - \mathbf{q})$$

The arm only cuts from a cube to its neighbour; for any other move it backs out of the block, moves in joint space and comes back in.

**5. Remove and save.** When the point of the chisel is inside the cube, the cube is removed and the step is saved (joints, table angle, removed cubes).

**6. Replay and compare.** The simulation runs without Swift, then the saved steps are played back in Swift. Running it with different settings (open or closed loop, noise on the joints, posture task on or off) gives the comparisons for the report.

## Design choices

Each choice was measured in a notebook before fixing it in `src/sculptor/`.

| Choice | Measurement | Notebook |
|--------|-------------|----------|
| Cubes of 0.03 m | Slowest step 0.0186 s with 1500 cubes, under the 0.05 s each step stands for; 0.0584 s with the 4950 cubes of 0.02 m | 00 |
| A cube is statue when its center is inside the model (one vertical ray per column, odd crossings) | The pawn model gives 208 statue cubes against the 210 of the proxy pawn, in the same block of 11 x 11 x 15 | 02 |
| 3 cm cubes keep enough of the pawn | 87.3 % of the pawn kept with 12.1 % extra marble; 1.5 cm keep 94.7 % but need 10469 cubes in Swift instead of 1815 | 02 |
| Chisel tilted 30 degrees down | A horizontal chisel reaches 0.68 of the profile of the block, and from 20 degrees down it reaches 1.00 | 03 |
| Statue 0.42 m tall | The arm reaches every cube up to 0.54 m and Swift draws both blocks in time; 0.42 m has 1815 cubes against 3211, so every run is shorter | 03 |
| Top layer first, outside in | 8 of 1605 marble cubes blocked by the chisel, against 1589 in the reverse order | 03 |
| Table turns between 4 sides | The table turns 59 times instead of 1603, with the same 8 blocked cubes; 8 sides block 86 | 04 |
| Axis of the chisel in the task | The chisel stays within 0.87 degrees of its direction, against 35.24 with the position only | 04 |
| Cuts only between neighbours, backing out 0.09 m otherwise | The tip enters 48 statue cubes when every move is a cut, and none with the rule; backing out 0.09 m with the posture toward the IK pose leaves no hitbox contact | 04 |
| PID on the table, $k_p = 40$, $k_d = 20$, $k_i = 40$ | With a constant disturbance the PD stops 2.86 degrees past the goal; the PID stops on it from 5.4 s, the least past the goal of the gains that stop | 05 |
| The table follows a motion profile of 3 s, with the PID | The PID on the profile goes 2.71 degrees past the goal, against 25.40 on a step, with a largest torque of 4.74 N m against 65.97; the profile alone, without the PID, ends 2240.25 degrees past the goal | 05 |
| Joints stop at their limits | On the pawn model joint 7 went 0.575 rad past its limit; stopped there, nothing else in the carving changes | 05 |

## Folders

```
sculptor-robot/
├── src/sculptor/   # modules shared by the notebooks
├── notebooks/      # one notebook per step, run in order
├── html/           # the notebooks exported to HTML, to read them without Python
├── models/         # 3D models of the statues, and the tip of the chisel
├── results/        # results the next notebooks read, one folder per notebook, and the recordings
├── tests/          # tests of src/sculptor (uv run pytest)
├── experiments/    # evaluation of saved runs (see experiments/README.md)
└── docs/           # report, slides, images
```

Modules in `src/sculptor/` (they are added step by step):

| Module | Content |
|--------|---------|
| `scene.py` | Drawing the table, the block, the chisel and the 3D model in Swift, replaying a saved run (`replay`), recording scenes as GIFs, and `fix_mesh_paths` so Swift loads meshes on Windows |
| `cell.py` | Frames of the cell (table, block, chisel tip), the tilt and the sizes of the chisel, the angles of the sides and `wrap_angle` |
| `model.py` | The block as voxels, the voxelization of a 3D model (`voxelize`, `drop_interior`), the proxy pawn and the height of the statue |
| `collision.py` | Sphere hitboxes of the arm, the hand and the chisel, and which cube the point of the chisel is in |
| `controller.py` | Resolved-rate control of the chisel tip, the moves in joint space and the stop at the joint limits |
| `table.py` | The turning table (an inertia with a constant disturbance), its motion profile and the PID on its angle, with its gains |
| `carving.py` | The carving order, the cuts and repositions, the carving simulation (`Carver`, `make_carver`, `run`) and its saved steps (`Log`) |
| `evaluation.py` | Counts and plots from a saved run |

## How to reproduce

**Environment.** The project runs on Python 3.12 with the Robotics Toolbox, Swift and spatialmath (the versions of our `rca` environment), plus `trimesh` for the 3D models and `pandas` for the tables. With [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

This creates `.venv` and installs `sculptor`, so the notebooks can just `import sculptor`. The notebooks are saved with a kernel called `sculptor-robot`, which runs the Python of `.venv`. Register it once:

```bash
uv run python -m ipykernel install --sys-prefix --name sculptor-robot --display-name sculptor-robot
```

In VS Code it then shows up in **Select Kernel** → **Jupyter Kernel**.

If you prefer to keep working with the `rca` environment, install the project into it instead (the path is where your `rca` venv lives):

```bash
uv pip install --python path/to/rca -e .
```

This adds `sculptor`, `trimesh` and `pandas` and nothing else (`pillow`, used for the GIFs, already comes with matplotlib). With `-e`, changes in `src/` are picked up without installing again (restart the kernel after a change). With this route, pick `rca` as the kernel instead of `sculptor-robot`.

On Windows, Swift cannot load meshes out of the box. The notebooks fix this in their setup with `fix_mesh_paths()`, so there is nothing to patch by hand.

**Notebooks.** Run them in order. Swift opens a tab in the default browser. Each notebook is also exported to `html/` after running it from scratch.

| Notebook | What it does | Time |
|----------|--------------|------|
| `00_swift_prototype` | Measures how many cubes the Swift scene can hold, to choose the cube size | about 4 min |
| `01_cell_frames` | Checks the frames of the table and the block, and shows the cell in Swift with a pawn | under 1 min |
| `02_voxelization` | Turns the 3D model of the pawn into cubes and compares the cube sizes by the detail they keep | under 1 min |
| `03_reachability` | Finds the tilt of the chisel and the height of the statue the arm can reach, and checks the hitboxes against the cubes in the carving order | about 4 min |
| `04_arm_control` | Chooses the sides of the block and compares resolved-rate controllers for the chisel tip, and finds which moves are cuts and how the arm leaves the block | about 6 min |
| `05_table_control` | Tunes the PID of the table and its motion profile, adds them to the carving, carves the pawn model with the joints stopped at their limits and saves the log of the run | about 4 min |
| `06_control_comparison` | Compares statue damage, remaining marble and tip accuracy of open and closed loop with noise on the joints, from the two saved tables (`experiments/control_comparison.py` computes them) | under 1 min from the tables |
| `07_replay` | Reads the log of 05, compares what is left of the block with the model, and plays the carving back in Swift with the model on top (needs the log of 05) | under 1 min, about 1.5 min when it records the GIFs |

The timings in `00_swift_prototype` depend on the machine and the browser; they were measured on an Intel Core i7-14700HX with 16 GB of RAM, Windows 11 and Firefox.

**Saved results.** Results that the next notebooks read are saved in `results/<notebook>/`. `05_table_control` saves the log of the carving of the pawn model in `results/05_table_control/carving_pawn.npz` (about 4 MB; every step of the joints, the table angle, the target cube and the tip error, and when each cube was removed), and writes it again every time it runs. `06_control_comparison` reads two tables in `results/06_control_comparison/` (one row per run, and the arrival errors of one seed). `uv run python -m experiments.control_comparison --jobs 10` computes them again from the log of 05, with the 60 runs of open and closed loop (about 3 min with 10 jobs); the full log of each run stays local, in `results/06_control_comparison/logs/`.

**Recordings.** The Swift scenes are recorded as GIFs in `results/recordings/`, named after their notebook (`01_cell_frames_turn.gif`), and shown in the notebooks and in their HTML export. A notebook records a scene only when its GIF is missing or when `RECORD = True` in its setup; otherwise it shows the saved one.

## Recording the GIFs again

Only needed to record a scene again. Swift can only save a recording through a browser download, so recording needs the browser to save downloads to `~/Downloads` without asking (the default in Firefox), and the Swift tab has to stay on screen, since the browser stops drawing a tab it does not show. The same goes for the step times measured in Swift. `recording` in `scene.py` takes another folder if your downloads go elsewhere.

## License

MIT, see [LICENSE](LICENSE).
