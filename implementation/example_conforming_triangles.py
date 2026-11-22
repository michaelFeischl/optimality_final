"""Conforming Binev--Fierro--Veeser search on a planar NVB forest.

The spatial errors are evaluated on the manufactured heat solution itself.
Run ``python3 implementation/example_conforming_triangles.py``.
"""
from dataclasses import dataclass
from fractions import Fraction
from heapq import heappop, heappush

import numpy as np
from numpy.polynomial.legendre import leggauss

from optimal import nvb_patch


def edge(a, b):
    return tuple(sorted((a, b)))


@dataclass(frozen=True)
class Triangle:
    # The middle vertex is the newest one. The other two define the split edge.
    a: tuple
    newest: tuple
    b: tuple

    @property
    def tag(self):
        return edge(self.a, self.b)

    @property
    def edges(self):
        return self.tag, edge(self.a, self.newest), edge(self.newest, self.b)

    def children(self):
        midpoint = tuple((a+b)/2 for a, b in zip(self.a, self.b))
        return Triangle(self.a, midpoint, self.newest), Triangle(self.b, midpoint, self.newest)


def square_roots():
    zero, one = Fraction(0), Fraction(1)
    sw, se = (zero, zero), (one, zero)
    nw, ne = (zero, one), (one, one)
    return Triangle(sw, se, ne), Triangle(ne, nw, sw)


class SpatialHeatError:
    """P1 weight from u=t*(x-x^3)*y*(1-y)*(x-y)_+^2 and f=u_t-Delta u."""

    def __init__(self):
        nodes, weights = leggauss(8)
        nodes, weights = (nodes+1)/2, weights/2
        r, s = np.meshgrid(nodes, nodes, indexing='ij')
        self.r = r.ravel()
        self.s = ((1-r)*s).ravel()
        self.weights = (np.outer(weights, weights)*(1-r)).ravel()
        self.basis = np.column_stack((np.ones_like(self.r), self.r, self.s))
        self.gram = self.basis.T @ (self.weights[:, None]*self.basis)

    def __call__(self, tri):
        a, b, c = np.array((tri.a, tri.newest, tri.b), dtype=float)
        jac = abs((b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0]))
        x, y = a[:, None] + (b-a)[:, None]*self.r + (c-a)[:, None]*self.s
        if not np.any(x > y):
            return 0.0
        X, Y = x*(1-x*x), y*(1-y)
        base, gap = X*Y, x-y
        bx, by = (1-3*x*x)*Y, X*(1-2*y)
        profile = base*gap**2
        gradient = np.column_stack((bx*gap**2+2*base*gap, by*gap**2-2*base*gap))
        laplacian = (-6*x*Y-2*X)*gap**2 + 4*(bx-by)*gap + 4*base
        grad_defect = gradient - np.average(gradient, axis=0, weights=self.weights)
        gradient_term = jac * (self.weights @ (grad_defect**2).sum(axis=1))/3

        # f(t)=z-t*Delta z. Project its two coefficient functions onto P1.
        load = np.column_stack((profile, -laplacian))
        moments = self.basis.T @ (self.weights[:, None]*load)
        residual = load - self.basis @ np.linalg.solve(self.gram, moments)
        d0, d1 = residual.T
        data_term = jac * (self.weights @ (d0*d0 + d0*d1 + d1*d1/3))
        return float(gradient_term + jac/2*data_term)


@dataclass(frozen=True)
class Step:
    marked: str
    split: tuple


class TrianglePartition:
    """Named NVB leaves with an edge-incidence index for executable patches."""

    def __init__(self, leaves):
        self.cells = {}
        self.incident = {}
        for name, triangle in leaves.items():
            self._add_cell(name, triangle)

    def _add_cell(self, name, triangle):
        self.cells[name] = triangle
        for side in triangle.edges:
            self.incident.setdefault(side, set()).add(name)

    def necessary_patch(self, marked):
        return nvb_patch(marked, refinement_edge=lambda name: self.cells[name].tag,
                         incident_cells=self.incident.__getitem__)

    def bisect(self, name):
        """Replace one member of an executable patch and return its child names."""
        parent = self.cells.pop(name)
        for side in parent.edges:
            self.incident[side].remove(name)
            if not self.incident[side]:
                del self.incident[side]
        names = (name + '.0', name + '.1')
        for child_name, triangle in zip(names, parent.children()):
            self._add_cell(child_name, triangle)
        return names


class ConformingTriangles(TrianglePartition):
    def __init__(self, roots, error, *, current_leaves=None):
        if current_leaves is None:
            current_leaves = {str(i): triangle for i, triangle in enumerate(roots)}
        super().__init__(current_leaves)
        self.error = error
        self.weights = {name: error(triangle) for name, triangle in self.cells.items()}
        self.penalties = dict.fromkeys(self.cells, 0.0)
        self.heap = []
        for name in self.cells:
            self._enqueue(name)

    def _enqueue(self, name):
        weight = self.weights[name]
        if weight > 0:
            heappush(self.heap, (self.penalties[name]+1/weight, name))

    def advance(self):
        while self.heap:
            _, marked = heappop(self.heap)
            if marked in self.cells:
                break
        else:
            raise StopIteration

        patch = self.necessary_patch(marked)
        self.penalties[marked] += 1/self.weights[marked]
        if marked not in patch:
            self._enqueue(marked)
        self._split_patch(patch)
        return Step(marked, patch)

    def refine_marked(self, marks):
        """Bisect each named leaf, following its conforming prerequisites."""
        for name in marks:
            while name in self.cells:
                self._split_patch(self.necessary_patch(name))

    def _split_patch(self, patch):
        for name in patch:
            penalty = self.penalties.pop(name)
            del self.weights[name]
            for child in self.bisect(name):
                self.weights[child] = self.error(self.cells[child])
                self.penalties[child] = penalty
                self._enqueue(child)


def main():
    search = ConformingTriangles(square_roots(), SpatialHeatError())
    print('step   leaves   marked       bisected             sqrt(sum e)')
    for i in range(1, 17):
        step = search.advance()
        print(f'{i:4}   {len(search.cells):6}   {step.marked:12} '
              f'{", ".join(step.split):20} {sum(search.weights.values())**0.5:.7g}')


if __name__ == '__main__':
    main()
