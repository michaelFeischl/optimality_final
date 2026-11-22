"""Space--time mesh operations for the constant-data planar Radau experiment."""
from functools import lru_cache
from math import ceil, log2

from example_conforming_triangles import ConformingTriangles
from optimal import doerfler_marks, refine_marked
from planar_radau import lshape_roots


@lru_cache(maxsize=None)
def uniform_cells(generation):
    """Named leaves of a uniform spatial NVB tree. Treat returned maps as read-only."""
    if generation == 0:
        return {str(i): t for i, t in enumerate(lshape_roots())}
    return {f'{name}.{k}': t for name, parent in uniform_cells(generation-1).items()
            for k, t in enumerate(parent.children())}


def internal_nodes(cells):
    parents = set()
    for name in cells:
        while '.' in name:
            name = name.rsplit('.', 1)[0]
            if name in parents:
                break
            parents.add(name)
    return parents


def overlay(*meshes):
    if all(m is meshes[0] for m in meshes):
        return meshes[0]
    leaves = {}
    for mesh in meshes:
        leaves.update(mesh)
    for name in internal_nodes(leaves):
        leaves.pop(name, None)
    return leaves


def meet(first, second):
    if first is second:
        return first
    union = {**first, **second}
    internal = internal_nodes(first).intersection(internal_nodes(second))
    # Traverse the common internal set to avoid including descendants of a leaf.
    frontier = list(uniform_cells(0))
    leaves = {}
    while frontier:
        name = frontier.pop()
        if name in internal:
            frontier.extend((name+'.0', name+'.1'))
        else:
            leaves[name] = union[name]
    return leaves


def floor_generation(dt, reverse_cfl, grading=1):
    # All triangles are right isosceles; diameter squared is exactly 2^(1-g).
    return max(0, ceil(log2(2*grading/(reverse_cfl*float(dt)))))


def quarter(interval):
    a, b = interval
    step = (b-a)/4
    return tuple((a+j*step, a+(j+1)*step) for j in range(4))


def indicators(solution):
    """Squared bulk indicators for the L-shaped constant-data experiment."""
    values = []
    for slab in solution.slabs:
        spatial = slab.space_eta2 + slab.initial_eta2
        cells = dict(zip(slab.names, map(float, spatial)))
        values.append((float(slab.time_eta2.sum()), cells))
    return values


def _containing_cell(name, mesh):
    while name not in mesh:
        if '.' not in name:
            raise ValueError("The reduced mesh must contain an ancestor of each marked cell.")
        name = name.rsplit('.', 1)[0]
    return name


def _bisect_cells(mesh, requested):
    forest = ConformingTriangles(lshape_roots(), lambda cell: 0., current_leaves=mesh)
    forest.refine_marked(sorted(requested))
    return forest.cells


def refine_with_marks(path, marks, grading, reverse_cfl):
    """Realize the generic nested refinement on the matching planar NVB forest."""
    def enforce_floor(mesh, dt):
        generation = floor_generation(dt, reverse_cfl)
        if generation and any(name.count('.') < generation for name in mesh):
            return overlay(mesh, uniform_cells(generation))
        return mesh

    return refine_marked(path, marks, split_time=quarter, meet=meet,
                         containing_cell=_containing_cell, refine_cells=_bisect_cells,
                         enforce_floor=enforce_floor, grading=grading)


def refine(path, solution, theta, grading, reverse_cfl):
    """Take one marked refinement step and return the raw temporal/spatial mark counts."""
    marks = doerfler_marks(indicators(solution), theta)
    counts = len(marks[0]), sum(len(cells) for cells in marks[1])
    return refine_with_marks(path, marks, grading, reverse_cfl), counts
