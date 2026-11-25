"""Mixed planar Radau experiment with unit load and constant initial data on an L shape."""

import argparse
import csv
from fractions import Fraction
from functools import partial
from math import sqrt
from pathlib import Path

from optimal import RadauOperations, optimal
from planar_constant_coarsen import MixedCoarsening
from planar_constant_mesh import floor_generation, indicators, refine_with_marks, uniform_cells
from planar_constant_radau import solve
from planar_constant_reference import modal_error


INITIAL_GENERATION = 2
GRADING = 4
REVERSE_CFL = 128
FIELDS = ('method', 'phase', 'prisms', 'slabs', 'min_dt', 'max_dt', 'first_triangles',
          'min_triangles', 'max_triangles', 'spatial_meshes', 'eta', 'residual_eta',
          'initial_error', 'space_eta', 'time_eta', 'nested_steps', 'fine_prisms',
          'time_marks', 'space_marks', 'price_tests', 'coarse_solves', 'algebraic_residual',
          'moment_error')


def uniform_path(generation, time_level):
    count = 4**time_level
    mesh = uniform_cells(generation)
    return [((Fraction(i,count), Fraction(i+1,count)), mesh) for i in range(count)]


def prism_count(path):
    return sum(len(cells) for _, cells in path)


def record(method, phase, path, solution, steps=0, fine_count=0, time_marks=0,
           space_marks=0, price_tests=0, coarse_solves=0):
    sizes = [len(mesh) for _, mesh in path]
    partitions = {frozenset(mesh.keys()) for _,mesh in path}
    dt = [float(b-a) for (a,b),_ in path]
    values = (method,phase,sum(sizes),len(path),min(dt),max(dt),sizes[0],min(sizes),
              max(sizes),len(partitions),solution.eta,solution.residual_eta,
              sqrt(solution.initial_error2),sqrt(sum(s.space_eta2.sum() for s in solution.slabs)),
              sqrt(sum(s.time_eta2.sum() for s in solution.slabs)),steps,fine_count,
              time_marks,space_marks,price_tests,coarse_solves,
              max(s.relative_residual for s in solution.slabs), modal_error(path,solution))
    return dict(zip(FIELDS,values))


def uniform_results(cap, *, initial_value=1.):
    """All independently chosen admissible uniform spatial and temporal levels up to cap."""
    level = 0
    while len(uniform_cells(INITIAL_GENERATION))*4**level <= cap:
        dt = Fraction(1,4**level)
        generation = max(INITIAL_GENERATION,floor_generation(dt,REVERSE_CFL))
        while (6*2**generation)*4**level <= cap:
            path = uniform_path(generation,level)
            yield record('uniform',0,path,solve(path,initial_value=initial_value))
            generation += 1
        level += 1


def planar_operations(initial_value=1.):
    """Instantiate the Section 2 algorithm with the Section 4 augmented estimator."""
    return RadauOperations(
        solve=solve if initial_value == 1 else partial(solve, initial_value=initial_value),
        estimator_squared=lambda solution: solution.eta**2,
        indicators=indicators,
        refine=lambda path, marks: refine_with_marks(path, marks, GRADING, REVERSE_CFL),
        prepare_coarsening=lambda path, solution: MixedCoarsening(
            path, solution, GRADING, REVERSE_CFL, INITIAL_GENERATION),
        prism_count=prism_count,
    )


def adaptive_results(cap, theta=.5, reduction=.65, acceptance=.82, final_profile=None,
                     accepted_mesh=None, *, initial_value=1.):
    initial = uniform_path(INITIAL_GENERATION, 0)
    levels = optimal(initial, planar_operations(initial_value), theta=theta,
                     reduction=reduction, acceptance=acceptance)
    for state in levels:
        if accepted_mesh:
            accepted_mesh(state.level, state.mesh, state.solution)
        finished = prism_count(state.mesh) >= cap or state.eta_squared == 0
        if finished and final_profile:
            final_profile(state.mesh, state.solution)
        yield record('adaptive', state.level, state.mesh, state.solution,
                     state.nested_steps, state.fine_prisms, state.time_marks,
                     state.space_marks, state.price_tests, state.coarse_solves)
        if finished:
            return


def write_profile(filename, path, solution):
    with filename.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('a','b','triangles','shallowest_generation','deepest_generation',
                         'space_eta','time_eta','initial_error'))
        for ((a,b),mesh),slab in zip(path,solution.slabs):
            depths = [name.count('.') for name in mesh]
            writer.writerow((float(a),float(b),len(mesh),min(depths),max(depths),
                             sqrt(slab.space_eta2.sum()),sqrt(slab.time_eta2.sum()),
                             sqrt(slab.initial_eta2.sum())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-prisms',type=int,default=98304,
                        help='Stop at the first accepted adaptive size at or above this number. '
                             'With --sequence uniform, enumerate through this budget.')
    parser.add_argument('--sequence',choices=('uniform','adaptive','both'),default='both')
    parser.add_argument('--initial-value', type=float, default=1.,
                        help='Constant initial value u_0 (default: 1). The load is always 1.')
    parser.add_argument('--csv',type=Path,required=True)
    parser.add_argument('--profile',type=Path,help='Write the last accepted adaptive slab profile.')
    parser.add_argument('--mesh-dir', type=Path,
                        help='Export accepted mesh connectivity for the 3D figures.')
    parser.add_argument('--mesh-levels', type=int, nargs='+', default=[2, 4],
                        help='Accepted levels to export (default: 2 4).')
    args = parser.parse_args()
    if args.max_prisms < len(uniform_cells(INITIAL_GENERATION)):
        parser.error('The initial mesh already has 24 prisms.')
    if args.mesh_dir:
        from planar_mesh_snapshot import write_snapshot
        args.mesh_dir.mkdir(parents=True, exist_ok=True)

    def save_mesh(level, path, solution):
        if args.mesh_dir and level in args.mesh_levels:
            write_snapshot(args.mesh_dir / f'constant_mesh_level_{level:02d}.npz',
                           path, level, solution.eta)

    with args.csv.open('w', newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=FIELDS)
        writer.writeheader()
        cap = args.max_prisms
        profile = (lambda path, sol: write_profile(args.profile,path,sol)) if args.profile else None
        for method in ('adaptive','uniform'):
            if args.sequence not in ('both',method):
                continue
            rows = adaptive_results(cap, final_profile=profile, accepted_mesh=save_mesh,
                                    initial_value=args.initial_value) \
                if method=='adaptive' else uniform_results(cap, initial_value=args.initial_value)
            for row in rows:
                writer.writerow(row)
                stream.flush()
                print('{method:8s} N={prisms:7d} slabs={slabs:3d} triangles={min_triangles}:{max_triangles}'
                      ' eta={eta:.7f} initial={initial_error:.5f} time={time_eta:.5f}'.format(**row),
                      flush=True)
                if method=='adaptive' and args.sequence=='both':
                    # The uniform hierarchy covers the final adaptive mesh and
                    # includes the next uniform cardinality if it lies between levels.
                    roots = len(uniform_cells(INITIAL_GENERATION))
                    cap = roots << ((row['prisms']-1)//roots).bit_length()


if __name__ == '__main__':
    main()
