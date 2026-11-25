"""Measured Binev coarsening in space and time for the L-shaped constant-data test.

Spatial errors use the gradients of the fine Radau field. On time intervals
starting at 0 we add an L2 approximation indicator for the incompatible trace.
The time score uses the fine discrete initial trace in its gradient jump.
The final stopping test uses a new Galerkin solve and its initial L2 error.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss

from example_conforming_triangles import TrianglePartition
from example_general_heat_search import RADAU, legendre
from optimal import ConformingCoarsening, PricedBinevForest
from planar_constant_mesh import floor_generation, uniform_cells
from planar_radau import lshape_roots


def _area(name):
    # Each of the six right-triangle roots has area one half.
    return 2.**(-1-name.count('.'))


@lru_cache(maxsize=None)
def _triangle(name):
    if '.' not in name:
        return lshape_roots()[int(name)]
    parent, child = name.rsplit('.', 1)
    return _triangle(parent).children()[int(child)]


def _boundary(vertex):
    x, y = vertex
    return abs(x) == 1 or abs(y) == 1 or (x == 0 and y <= 0) or (y == 0 and x >= 0)


def _initial_weight(name):
    """Squared local L2 distance of one from P1 with physical boundary nodes zero."""
    triangle = _triangle(name)
    m = sum(_boundary(v) for v in (triangle.a, triangle.newest, triangle.b))
    return _area(name)*m/(3*(4-m))


def _parent(name):
    return name.rsplit('.', 1)[0]


def _ancestors(names):
    result = set()
    for leaf in names:
        name = leaf
        while '.' in name:
            name = _parent(name)
            if name in result:
                break
            result.add(name)
    return result


def _overlay_names(*partitions):
    # The leaves of the union of binary trees are the maximal-depth names.
    leaves = sorted(set().union(*partitions))
    return tuple(name for j,name in enumerate(leaves) if
                 j+1 == len(leaves) or not leaves[j+1].startswith(name+'.'))


def _indices_on(overlay, partition):
    lookup = {name:j for j,name in enumerate(partition)}
    indices = []
    for cell in overlay:
        while cell not in lookup:
            if '.' not in cell:
                raise ValueError('Spatial partitions do not share the six domain roots.')
            cell = _parent(cell)
        indices.append(lookup[cell])
    return np.array(indices, dtype=int)


def _projection_weights():
    q, weight = leggauss(3)
    q, weight = (1+q)/2, weight/2
    # P_j on the parent restricted to a child; normalized parent moments.
    return tuple(((legendre((j+q)/4).T * ((2*np.arange(3)+1)[:,None]*weight/4))
                  @ legendre(q)) for j in range(4))


_CHILD_TO_PARENT = _projection_weights()
_STAGE_TO_LEGENDRE = np.linalg.inv(legendre(RADAU))
_LEGENDRE_WEIGHTS = 1./np.array([1.,3.,5.])


@dataclass
class _IntervalData:
    names: tuple
    coefficients: np.ndarray      # spatial leaf, shifted Legendre degree, spatial gradient component
    total_norm2: float            # exact squared integral over the interval and domain
    temporal_error2: float        # squared distance from temporal P1
    spatial_weights: dict         # truncated spatial weights on internal nodes
    left: np.ndarray
    right: np.ndarray


def _fine_weights(names, field, duration, initial_value2):
    """Merge gradient means/variances on the forest; constant forcing has zero oscillation."""
    internal = sorted(_ancestors(names), key=lambda n:n.count('.'), reverse=True)
    all_names = list(names)+internal
    index = {name:i for i,name in enumerate(all_names)}
    count = len(names)
    mean = np.empty((len(all_names),3,2))
    mean[:count] = field
    variance = np.zeros(len(all_names))
    init_sum = np.zeros(len(all_names))
    if initial_value2:
        init_sum[:count] = [initial_value2*_initial_weight(name) for name in names]
    initial_base = init_sum[:count].sum()
    levels = {}
    for name in internal:
        levels.setdefault(name.count('.'), []).append(name)
    for generation,nodes in levels.items():
        p = [index[name] for name in nodes]
        a = [index[name+'.0'] for name in nodes]
        b = [index[name+'.1'] for name in nodes]
        mean[p] = (mean[a]+mean[b])/2
        diff = mean[a]-mean[b]
        extra = np.einsum('icd,c,icd->i',diff,_LEGENDRE_WEIGHTS,diff)
        variance[p] = variance[a]+variance[b]+duration*(2.**(-1-generation)/4)*extra
        if initial_value2:
            init_sum[p] = init_sum[a]+init_sum[b]
    weights = {name:float(variance[i]) for i,name in enumerate(internal,count)}
    if initial_value2:
        for name in internal:
            weights[name] += max(0.,initial_value2*_initial_weight(name)-init_sum[index[name]])
    return weights, float(initial_base)


def _summarize(names, coefficients, duration, total, weights):
    areas = np.array([_area(name) for name in names])
    low = np.einsum('i,icd,c,icd->',areas,coefficients[:,:2],_LEGENDRE_WEIGHTS[:2],coefficients[:,:2])
    error = max(0.,total-duration*low)
    return _IntervalData(names,coefficients,total,error,weights,
                         coefficients[:,0]-coefficients[:,1]+coefficients[:,2],
                         coefficients.sum(axis=1))


class MixedCoarsening(ConformingCoarsening):
    """L-shape Radau weights and planar NVB geometry for the measured search."""

    def __init__(self, fine, sol, grading=4., reverse_cfl=128., initial_generation=2):
        self.grading = grading
        self.reverse_cfl = reverse_cfl
        self.initial_generation = initial_generation
        self.tables = {}
        self.pairs = {}
        self.fine = fine
        slab_data = {interval:slab for (interval,_),slab in zip(fine,sol.slabs)}
        self.start = fine[0][0][0]
        self.end = fine[-1][0][1]
        first = sol.slabs[0]
        self.trace_names = tuple(first.names)
        self.trace_gradient = first.gradients[:,0]
        self.initial_base = 0.

        def visit(interval):
            left, right = interval
            s = float(right-left)
            if interval in slab_data:
                slab = slab_data[interval]
                names = tuple(slab.names)
                coef = _STAGE_TO_LEGENDRE @ slab.gradients
                total = s*np.einsum('i,icd,c,icd->',slab.areas,coef,_LEGENDRE_WEIGHTS,coef)
                initial_value2 = sol.initial_value**2 if left == self.start else 0.
                weights, base = _fine_weights(names,coef,s,initial_value2)
                self.initial_base += base
            else:
                stride = (right-left)/4
                children = [visit((left+i*stride,left+(i+1)*stride)) for i in range(4)]
                names = _overlay_names(*(child.names for child in children))
                coef = np.zeros((len(names),3,2))
                weights = {}
                total = 0.
                for restriction, child in zip(_CHILD_TO_PARENT,children):
                    indices = _indices_on(names,child.names)
                    coef += restriction @ child.coefficients[indices]
                    total += child.total_norm2
                    for name,w in child.spatial_weights.items():
                        weights[name] = weights.get(name,0.)+w
            data = _summarize(names,coef,s,total,weights)
            self.tables[interval] = data
            return data

        visit((self.start,self.end))
        super().__init__(
            self.tables, start=self.start, end=self.end, grading=grading,
            root_count=lambda interval: 6 * 2**self._floor_depth(interval),
            make_forest=self._make_forest,
            temporal_error=lambda interval: self.tables[interval].temporal_error2,
            initial_cost=lambda first: self.jump(None, first),
            interface_cost=self.jump, overlay=self._overlay_mesh,
        )

    def _floor_depth(self, interval):
        dt = interval[1] - interval[0]
        return max(self.initial_generation, floor_generation(dt, self.reverse_cfl, self.grading))

    def _make_forest(self, interval):
        floor = uniform_cells(self._floor_depth(interval))
        geometry = TrianglePartition(floor)
        weights = self.tables[interval].spatial_weights
        # The children callback runs once for each executed patch member. Advance
        # the geometry index there so the next necessity query sees the new leaves.
        return PricedBinevForest(
            floor, local_error=lambda name: weights.get(name, 0.),
            children=geometry.bisect,
            necessary_patch=lambda marked, leaves: geometry.necessary_patch(marked),
            tie_key=lambda name: name,
        )

    @staticmethod
    def _overlay_mesh(*cores):
        return {name: _triangle(name) for name in _overlay_names(*cores)}

    def jump(self, before, after):
        key = (before,after)
        if key in self.pairs:
            return self.pairs[key]
        right = self.tables[after]
        s = float(after[1]-after[0])
        if before is None:
            names, field = self.trace_names, self.trace_gradient
        else:
            left = self.tables[before]
            names, field = left.names, left.right
            s = min(s,float(before[1]-before[0]))
        overlay = _overlay_names(names,right.names)
        delta = field[_indices_on(overlay,names)] - right.left[_indices_on(overlay,right.names)]
        area = np.array([_area(name) for name in overlay])
        result = s*float(np.einsum('i,id,id->',area,delta,delta))
        if before is None:
            result += self.initial_base
        self.pairs[key] = result
        return result

