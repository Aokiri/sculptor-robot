# Sculptor Robot

<p align="center">
  <img src="docs/media/banner.png" alt="The Panda carving a pawn out of the marble block, in four stages" width="100%">
</p>

A Panda arm carves a statue out of a marble block that sits on a rotating table. Everything is simulated, with Python and the Robotics Toolbox for the control and Swift for the 3D view.

Midterm project of *Robot Control Applications* (SUPSI). The minimum is done: the frames of the cell, the voxelization of a 3D model, the reach and collision checks, the controller of the arm, the table following a motion profile with a PID, the full carving of the pawn saved as a log, the comparison of open and closed loop with noise on the joints, and the replay with the model on top. On top of it, notebook 08 adds a rough tool, a finishing pass with other orientations of the chisel and an adaptive retreat, which carve the whole block without touching the pawn, and notebook 09 locates the hitbox contacts of the minimum, animates the terms of the table PID and compares two carving orders, and notebook 10 measures how close the arm gets to a singular pose (see Extensions below).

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
    <td width="33%"><img src="results/recordings/05_table_control_profile.gif" alt="A quarter turn on a step and on the motion profile"></td>
    <td width="33%"><img src="results/recordings/06_control_comparison_loops.gif" alt="Open and closed loop side by side with noise on the joints"></td>
    <td width="33%"><img src="results/recordings/07_replay_carving.gif" alt="The whole carving played back from its log"></td>
  </tr>
  <tr>
    <td>A quarter turn of the table on a step and on the motion profile (notebook 05)</td>
    <td>Open loop (left) and closed loop (right) with 0.001 rad of noise on the joints (notebook 06)</td>
    <td>The whole carving played back from its log (notebook 07)</td>
  </tr>
  <tr>
    <td width="33%"><img src="results/recordings/07_replay_model.gif" alt="The carved pawn with the model on top"></td>
    <td width="33%"><img src="results/recordings/08_extension_carving.gif" alt="The whole carving with the extensions"></td>
    <td width="33%"></td>
  </tr>
  <tr>
    <td>The carved pawn with the 3D model on top (notebook 07)</td>
    <td>Extension: the rough tool, the change to the chisel at the toolbox, and the finishing pass (notebook 08)</td>
    <td></td>
  </tr>
</table>

## Carving loop

The block is made of small cubes (voxels). We take a 3D model of the statue, and every cube that is not part of it has to go. The arm holds a chisel, and a cube is removed when the point of the chisel enters it. The table turns, so the arm always works on the side in front of it.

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

**2. Turn the table.** The table follows a smooth motion profile to the angle of the next side, and a PID on its angle makes it follow the profile. The arm waits out of the block until the table stops.

**3. Find the cube.** Each cube is known in the block frame. With the table rotated by $\varphi$, in the world it is:

$$\tilde{\mathbf{p}}^W = \mathbf{T}^W_T\,\mathbf{T}_z(\varphi)\,\tilde{\mathbf{p}}^B, \qquad \tilde{\mathbf{p}} = \begin{bmatrix} \mathbf{p} \\ 1 \end{bmatrix}$$

$\mathbf{T}^W_T$ is the pose of the table top in the world and $\mathbf{T}_z(\varphi)$ the rotation by $\varphi$ about z, both 4 x 4 homogeneous transformations, and the point carries a 1 as its fourth coordinate.

**4. Move the tool.** Closed-loop resolved-rate control drives the tip of the chisel to the cube. The error $\mathbf{e}$ holds the position of the tip, $\mathbf{x}^\ast - \mathbf{k}(\mathbf{q})$, and the axis of the chisel, $\mathbf{a} \times \mathbf{a}^\ast$. The Panda has 7 joints and the task 6 rows, so a second task, projected in the null space, pulls the arm toward the IK pose of the target without moving the tip:

$$\dot{\mathbf{q}}_0 = k_0 (\mathbf{q}_{IK} - \mathbf{q}), \qquad \dot{\mathbf{q}} = \lambda \mathbf{J}^+ \mathbf{e} + (\mathbf{I} - \mathbf{J}^+\mathbf{J})\, \dot{\mathbf{q}}_0$$

The arm only cuts from a cube to its neighbour; for any other move it backs out of the block, moves in joint space and comes back in. When that move would take the arm through the table, it folds at the ready pose, turns its base and unfolds instead. Every joint velocity, of the controller or of a joint-space move, is scaled down to the speed limits of the Panda.

**5. Remove and save.** A cube is removed the first time the point of the chisel is inside it, also a statue cube, and every step is saved (joints, table angle, target, removed cubes).

**6. Replay and compare.** The simulation runs without Swift, then the saved steps are played back in Swift. Running the same schedule with different settings (open or closed loop, noise on the joints, posture task on or off) gives the comparison of notebook 06.

## Design choices

Each choice was measured in a notebook before fixing it in `src/sculptor/`.

| Choice | Measurement | Notebook |
|--------|-------------|----------|
| Cubes of 0.03 m | Slowest step 0.0186 s with 1500 cubes, under the 0.05 s each step stands for; 0.0584 s with the 4950 cubes of 0.02 m | 00 |
| A cube is statue when its center is inside the model (one vertical ray per column, odd crossings, each part of the mesh on its own) | The pawn gives 208 statue cubes in a block of 1815 | 02 |
| 3 cm cubes keep enough of the pawn | 87.3 % of the pawn kept with 12.1 % extra marble; 1.5 cm keep 94.7 % but need 10469 cubes instead of 1815 | 02 |
| Chisel tilted 30 degrees down | A horizontal chisel reaches 0.69 of the points of the block, and from 20 degrees down it reaches 1.00 | 03 |
| Statue 0.42 m tall | The arm reaches every point up to 0.54 m; 0.42 m has 1815 cubes against 4275 | 03 |
| Top layer first, side by side, closest cubes first | 35 of 1607 marble cubes blocked, against 1567 in the reverse order | 03 |
| Axis of the chisel in the task, posture task toward the IK pose | The chisel stays within 0.21 degrees of its direction, against 2.58 with the position only; the joints end within 0.01 rad of the IK pose, against 0.22 without the posture task | 04 |
| Cuts only between neighbours, backing out 0.09 m otherwise | 58 of 1571 cuts cross the statue when every move is a cut, none with the rule; backing out 0.03 m removes 4 statue cubes and enters the table at 23 steps, 0.09 m neither | 04 |
| Joint speeds scaled down to the limits of the Panda; a joint-space move that would cross the table folds at the ready pose instead | No joint over its speed limit and no hitbox inside the table in the carving of the pawn, which takes 62.73 min | 04, 05 |
| PID on the table, $k_p = 40$, $k_d = 20$, $k_i = 40$ | With a constant disturbance the PD stops 2.86 degrees past the goal; the PID stops on it from 5.4 s, the least past the goal of the gains that stop | 05 |
| The table follows a motion profile of 3 s, with the PID | The PID on the profile goes 2.71 degrees past the goal, against 25.40 on a step, with a largest torque of 4.74 N m against 65.97; the profile alone, without the PID, ends 2240.25 degrees past the goal | 05 |

**Limitations.** In the minimum the 35 blocked marble cubes stay in the block (03, 07), and a hitbox touches marble at 15 steps, four short episodes of the chisel on side 0; a real chisel would graze the block there (04, 09). The extensions of notebook 08 remove both, and leave 1 step with a hitbox inside the table (08). The disturbance on the table, 2 N m, is an assumed value, and after each turn the cuts use the exact angle of the side, while the table stops within 1 mm at the corner of the block (05). With 0.005 rad of noise on the joints even the closed loop removes 15.6 statue cubes on average (06).

## Extensions

The first three are options of `make_plan` and `make_schedule`; with one plan and one retreat the carving is the minimum. Notebook 08 compares each one with the minimum, without noise. The other four, in notebooks 09 and 10, look closer at the minimum.

| Extension | What it does | Against the minimum | Owner |
|-----------|--------------|---------------------|-------|
| Toolbox and rough tool | A tool 5 cm wide removes groups of 2 x 2 x 2 marble cubes, cut short at the edges of the block, before the chisel; the arm changes tools at the toolbox | 28.61 min instead of 62.73, the same 35 marble cubes left | Alan |
| Finishing pass | The cubes the chisel cannot reach get another orientation of the chisel, and the arm keeps one configuration for the whole pass | 0 marble cubes left instead of 35, 33.63 min | Alan |
| Adaptive retreat | The tool backs out 12, 15 or 20 cm instead of 9 when 9 would make it touch the block or the table on its way | 0 hitbox contacts, against 15 in the minimum and 55 with the rough tool, and 1 step with a hitbox inside the table, against 19; 33.73 min in all | Alan |
| Contact trace | Every sphere-cube overlap of the minimum, during the table turns and the joint-space moves (`contact_trace`) | 0 contacts in the 59 turns; the 15 contact steps are four episodes of the chisel on side 0 | Giorgio |
| PID terms | An animation of the P, I and D torques on a 90-degree step | The integral still pushes at the goal and the table peaks at 115.40 degrees | Giorgio |
| Radial order | Each side starts with the cubes farthest from the axis instead of the closest to the robot | The same 35 blocked cubes, and an IK pose path of 710.88 rad against 365.50 | Giorgio |
| Distance to singularities | The smallest singular value of the Jacobian of the tip along the carving and at the poses of the finishing pass, against the singular pose qz and the ready pose qr | At least 0.0427 while the controller moves the tip, 0.21 of qr; the finishing pass at least 0.46 of qr | Emmanuel |

## Folders

```
sculptor-robot/
├── src/sculptor/   # modules shared by the notebooks
├── notebooks/      # one notebook per step, run in order
├── html/           # the notebooks exported to HTML, to read them without Python
├── models/         # 3D models of the statues, and the tip of the chisel
├── results/        # results the next notebooks read, one folder per notebook, and the recordings
├── tests/          # tests of src/sculptor (uv run pytest)
├── experiments/    # the 60 runs of the comparison of notebook 06
└── docs/           # report, slides, images
```

Modules in `src/sculptor/`:

| Module | Content |
|--------|---------|
| `scene.py` | Drawing the table, the block, the chisel and the 3D model in Swift, replaying a saved run (`replay`), recording scenes as GIFs, and `fix_mesh_paths` so Swift loads meshes on Windows |
| `cell.py` | Frames of the cell (table and its radius, block, chisel tip), the tilt and the sizes of the chisel, the tools (`Tool`, `CHISEL`, `ROUGH`), the angles of the sides and `wrap_angle` |
| `model.py` | The block as voxels, the voxelization of a 3D model (`voxelize`), the cube size and the height of the statue |
| `collision.py` | Sphere hitboxes of the last links, the hand and the tool, the targets they block, which cubes the point of a tool removes (`cubes_at`), the gap between a sphere and a cube (`sphere_cube_clearance`), and between a sphere and the table (`table_gap`) |
| `controller.py` | Resolved-rate control of the chisel tip with the posture task, and the moves in joint space; the joints stop at their limits and every command is scaled down to their speed limits (`limit_speed`) |
| `table.py` | The turning table (an inertia with a constant disturbance), its motion profile, the PID on its angle with its gains, and a whole turn (`turn`) |
| `carving.py` | The plan of one tool (`make_plan`: targets in the carving order, table angles, IK poses, blocked targets, and the finishing pass), the schedule of moves over one or more plans with the tool changes, the way around the table and the adaptive retreat (`make_schedule`), a run with or without feedback and noise (`run`) and its saved steps (`Log`) |
| `evaluation.py` | What a run did: cubes removed, arrival error of the tip, hitbox contacts with the block and the table (`table_contacts`), and every sphere-cube overlap (`contact_trace`) |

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

**Notebooks.** Run them in order. Swift opens a tab in the default browser. The times below include recording the GIFs. Each notebook is also exported to `html/` after running it from scratch.

| Notebook | What it does | Time |
|----------|--------------|------|
| `00_swift_prototype` | Measures how many cubes the Swift scene can hold, to choose the cube size | about 4 min |
| `01_cell_frames` | Writes the frames of the cell and checks the way from the block to the world and back | under 1 min |
| `02_voxelization` | Turns the 3D model of the pawn into cubes and compares the cube sizes by the detail they keep | under 1 min |
| `03_reachability` | Finds the tilt of the chisel and the height of the statue the arm can reach, and the cubes the hitboxes block | about 4 min |
| `04_arm_control` | Builds the resolved-rate controller with the posture task, and decides the cuts and how the arm leaves the block | about 4 min |
| `05_table_control` | Models the table, tunes its PID and motion profile, carves the pawn and saves the log | about 2 min |
| `06_control_comparison` | Compares open and closed loop with noise on the joints, from the saved runs | about 1.5 min from the saved runs, about 5 min with `RECOMPUTE = True` |
| `07_replay` | Shows the cubes removed and left, compares them with the model, and plays the carving back in Swift | about 1.5 min |
| `08_extension_toolbox` | Extension: the rough tool, the finishing pass and the adaptive retreat, each against the minimum | about 8 min |
| `09_extension_contacts` | Extension: where the hitbox contacts of the minimum are, the terms of the table PID and the radial carving order | about 3 min |
| `10_extension_singularities` | Extension: how close the arm gets to a singular pose during the carving and in the finishing pass | about 2 min |

The timings in `00_swift_prototype` depend on the machine and the browser; they were measured on an Intel Core i7-14700HX with 16 GB of RAM, Windows 11 and Firefox.

**Saved results.** Results that the next notebooks read are saved in `results/<notebook>/`. `05_table_control` saves the log of the carving of the pawn in `results/05_table_control/carving_pawn.npz` (about 4 MB; every step of the joints, the table angle and the target, and when each cube was removed), and writes it again every time it runs. `06_control_comparison` reads `results/06_control_comparison/runs.csv` (one row per run) and the logs of four runs in `results/06_control_comparison/logs/`. `uv run python -m experiments.control_comparison --jobs 12` computes them again (about 2 min with 12 processes), and so does `RECOMPUTE = True` in the setup of the notebook.

**Recordings.** The Swift scenes are recorded as GIFs in `results/recordings/`, named after their notebook (`01_cell_frames_turn.gif`), and shown in the notebooks and in their HTML export. A notebook records a scene only when its GIF is missing or when `RECORD = True` in its setup; otherwise it shows the saved one.

## Recording the GIFs again

Only needed to record a scene again. Swift can only save a recording through a browser download, so recording needs the browser to save downloads to `~/Downloads` without asking (the default in Firefox), and the Swift tab has to stay on screen, since the browser stops drawing a tab it does not show. The same goes for the step times measured in Swift. `recording` in `scene.py` takes another folder if your downloads go elsewhere. The animation of the motion profile in `05_table_control` is drawn with matplotlib and needs no browser.

## License

MIT, see [LICENSE](LICENSE).
