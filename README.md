# Instance optimality paper: source and reproduction files

This directory can be copied independently of its parent repository. It contains
the complete LaTeX source, the figures used by the paper, their numerical data,
and all local Python modules needed to regenerate the data and figures.

## Build the paper

With a LaTeX distribution and `latexmk` installed, run from this directory:

```sh
make paper
```

The result is `out/heat_tree_optimality.pdf`. Python is not needed to build the
paper using the supplied figures.

## Python environment

Use Python 3.9–3.12 with the versions pinned in `requirements.txt`. For example:

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

The scripts were checked with Python 3.9.6, NumPy 1.26.4, and Matplotlib 3.8.3.
NumPy provides the numerical routines; Matplotlib is needed only for plotting.
No SciPy, external mesh files, or downloaded reference solution is required.
Use `PYTHON=/path/to/python` in the commands below to select another environment.

## Redraw the figures from the supplied data

```sh
make plots PYTHON=.venv/bin/python
```

This reads `output/planar/constant_mixed.csv` and
`output/planar/constant_final_slabs.csv` and writes the two-panel figure
`output/planar/constant_mixed_rates.pdf`. It also prints the uniform comparison,
cost ratio, and fitted rates discussed in the paper. The same target also reads
the connectivity snapshots in `output/planar/meshes/` and produces:

- `constant_spacetime_meshes.pdf`: exterior views of accepted levels 2 and 4
  (632 and 5764 prisms), with a common stretched time coordinate and physical
  time labels.
- `constant_mesh_slices.pdf`: all triangles on four selected slabs of level 4,
  extruded to a common display thickness. The labels give the true time intervals.

Both mesh figures also have PNG previews. Their colors encode spatial bisection
level, and no spatial triangles are simplified. The full-mesh views hide interior
faces. To redraw only these figures, run `make mesh-plots PYTHON=.venv/bin/python`.

To print the fit restricted
to the five largest reported adaptive budgets:

```sh
.venv/bin/python implementation/plot_planar_constant.py \
  output/planar/constant_mixed.csv out/constant_tail_fit.pdf \
  --profile output/planar/constant_final_slabs.csv --fit-min 5764
```

Create `out/` first if the paper has not yet been built.

## Recompute the numerical experiment

```sh
make reproduce PYTHON=.venv/bin/python
make paper
```

The reproduction target runs both sequences with `--max-prisms 98304`. For the
adaptive sequence this is a stopping threshold: the first accepted mesh at or
above it has 228398 prisms and 25 slabs. The driver then rounds the uniform budget
up to 393216 prisms and enumerates 58 admissible uniform products. The supplied
CSV contains nine adaptive levels, including the initial mesh; the paper's table
reports the seven levels with changing spatial meshes and nonuniform time steps.

The full computation includes an intermediate fine mesh with 2686136 prisms and
can require substantial time and memory. The supplied CSV files and mesh snapshots
allow all figures to be reproduced without repeating those solves. Floating-point differences
between environments may affect adaptive decisions and the last reported digits.

`make data` performs only the numerical computation. It writes temporary results
under `out/regenerated/` and replaces the supplied CSV files and mesh snapshots
after the computation succeeds. `make reproduce` then redraws all figures. The numerical parameters
(degrees, initial mesh, grading, reverse CFL, marking, reduction, and acceptance)
are set in `implementation/example_planar_constant.py` and its solver modules.

For the companion run with zero initial data and the same unit load, use
`make zero-initial PYTHON=.venv/bin/python`. It writes the data and the
three figures to `output/planar_zero_initial/`. The rate panel uses an
$N^{-1/2}$ reference guide, and the detailed mesh figure samples four
distinct slabs of accepted level 4.

To recompute only the smaller accepted meshes used in the 3D figures:

```sh
make mesh-data PYTHON=.venv/bin/python
make mesh-plots PYTHON=.venv/bin/python
```

This stops at level 4 (5764 prisms), exporting levels 2 and 4 without rerunning
the larger adaptive levels or the uniform comparison. Intermediate results are
staged under `out/mesh_run/`. The driver options `--mesh-dir` and `--mesh-levels`
can export other accepted levels. Snapshots contain geometry and connectivity,
not a reconstructed approximation based on the slab-count CSV.

## Checks and small end-to-end run

```sh
make check PYTHON=.venv/bin/python
make smoke PYTHON=.venv/bin/python
```

The tests check the adaptive driver, conforming refinements, coarsening scores,
Radau solve, residual indicators, initial projection, and moment diagnostic.
The smoke run computes adaptive and uniform sequences through a small budget,
then plots the result under `out/smoke/`. It leaves the paper's data and figures
unchanged.

## Included files

- `heat_tree_optimality.tex` and the other root-level `.tex` files: paper source.
- `implementation/example_planar_constant.py`: numerical experiment driver.
- `implementation/plot_planar_constant.py`: convergence figure and comparison statistics.
- `implementation/planar_mesh_snapshot.py`: portable mesh connectivity export/import.
- `implementation/plot_planar_meshes.py`: both 3D mesh figures.
- `implementation/optimal.py`: refinement and coarsening algorithm cited in the paper.
- Remaining Python modules: the complete local import dependencies and relevant tests.
- `output/planar/constant_mixed.csv`: estimator components, moment errors, mesh
  counts, and refinement/coarsening diagnostics for both sequences.
- `output/planar/constant_final_slabs.csv`: the final adaptive mesh's slab profile.
- `output/planar/constant_mixed_rates.pdf`: the figure included by the paper.
- `output/planar/meshes/constant_mesh_level_*.npz`: accepted mesh snapshots,
  including vertices, triangles, slab offsets and times, accepted level, and estimator.
- `output/planar/constant_spacetime_meshes.pdf` and `constant_mesh_slices.pdf`:
  vector mesh figures included by the paper, with PNG previews alongside them.
