PYTHON ?= python3
LATEXMK ?= latexmk
export MPLCONFIGDIR := $(CURDIR)/.cache/matplotlib
export PYTHONDONTWRITEBYTECODE := 1

.DEFAULT_GOAL := paper
.PHONY: paper plots mesh-plots mesh-data data reproduce zero-initial check smoke

# Build from the supplied figure without rerunning the experiment.
paper:
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error -outdir=out heat_tree_optimality.tex

plots:
	mkdir -p output/planar "$(MPLCONFIGDIR)"
	$(PYTHON) implementation/plot_planar_constant.py output/planar/constant_mixed.csv output/planar/constant_mixed_rates.pdf --profile output/planar/constant_final_slabs.csv
	$(MAKE) mesh-plots PYTHON="$(PYTHON)"

mesh-plots:
	mkdir -p output/planar "$(MPLCONFIGDIR)"
	$(PYTHON) implementation/plot_planar_meshes.py output/planar/meshes/constant_mesh_level_02.npz output/planar/meshes/constant_mesh_level_04.npz --output-dir output/planar

# Recompute only the accepted levels used by the 3D mesh figures.
mesh-data:
	mkdir -p out/mesh_run/meshes output/planar/meshes
	$(PYTHON) implementation/example_planar_constant.py --sequence adaptive --max-prisms 5764 --csv out/mesh_run/accepted.csv --mesh-dir out/mesh_run/meshes
	cp out/mesh_run/meshes/constant_mesh_level_02.npz out/mesh_run/meshes/constant_mesh_level_04.npz output/planar/meshes/

# Stage results so an interrupted computation preserves the supplied data.
# 98304 stops at the accepted adaptive mesh with 228398 prisms; the driver
# then enumerates admissible uniform products through 393216 prisms.
data:
	mkdir -p out/regenerated output/planar/meshes
	$(PYTHON) implementation/example_planar_constant.py --sequence both --max-prisms 98304 --csv out/regenerated/constant_mixed.csv --profile out/regenerated/constant_final_slabs.csv --mesh-dir out/regenerated/meshes
	cp out/regenerated/constant_mixed.csv output/planar/constant_mixed.csv
	cp out/regenerated/constant_final_slabs.csv output/planar/constant_final_slabs.csv
	cp out/regenerated/meshes/constant_mesh_level_02.npz out/regenerated/meshes/constant_mesh_level_04.npz output/planar/meshes/

reproduce: data
	$(MAKE) plots PYTHON="$(PYTHON)"

# Repeat with u_0=0, keeping the paper's unit-initial-data results intact.
zero-initial:
	mkdir -p output/planar_zero_initial "$(MPLCONFIGDIR)"
	$(PYTHON) implementation/example_planar_constant.py --initial-value 0 --sequence both --max-prisms 98304 --csv output/planar_zero_initial/constant_mixed.csv --profile output/planar_zero_initial/constant_final_slabs.csv --mesh-dir output/planar_zero_initial/meshes
	$(PYTHON) implementation/plot_planar_constant.py output/planar_zero_initial/constant_mixed.csv output/planar_zero_initial/constant_mixed_rates.pdf --profile output/planar_zero_initial/constant_final_slabs.csv --reference-rate 1/2
	$(PYTHON) implementation/plot_planar_meshes.py output/planar_zero_initial/meshes/constant_mesh_level_02.npz output/planar_zero_initial/meshes/constant_mesh_level_04.npz --output-dir output/planar_zero_initial --slice-times 0 1/16 1/4 3/4

check:
	$(PYTHON) -m unittest discover -s implementation -p 'test_*.py' -v

# Exercise both numerical sequences and plotting without changing paper data.
smoke:
	mkdir -p out/smoke "$(MPLCONFIGDIR)"
	$(PYTHON) implementation/example_planar_constant.py --sequence both --max-prisms 110 --csv out/smoke/constant_mixed.csv --profile out/smoke/constant_final_slabs.csv
	$(PYTHON) implementation/plot_planar_constant.py out/smoke/constant_mixed.csv out/smoke/constant_mixed_rates.pdf --profile out/smoke/constant_final_slabs.csv
