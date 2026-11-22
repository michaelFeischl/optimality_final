"""Executable reference for the measured adaptive Radau algorithm in Section 2.

The entry point optimal() yields the initial Galerkin mesh and then one
mesh per accepted phase. Its control flow, bulk marking, mesh refinement
rules, conforming Binev priority, time-path minimization and three-neighbor
overlay are defined here. The PDE solver, evaluated projection errors and
spatial bisection geometry are supplied by the discretization.

All estimator and score comparisons in the adaptive loop use squared
quantities. For an exact discrete model pass Fraction parameters, weights
and endpoints. The planar experiment supplies floating-point Galerkin data.
This module uses only the Python standard library.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from heapq import heappop, heappush
from itertools import count
from math import inf
from numbers import Integral
from typing import Callable, Generic, Iterable, Iterator, Mapping, Protocol, TypeVar, Union

Scalar = Union[int, float, Fraction]
Mesh = TypeVar("Mesh")
Solution = TypeVar("Solution")
Cell = TypeVar("Cell")
Selection = TypeVar("Selection")



def priced_path(catalog, grading, *, start, end, interface_cost, initial_cost):
    """Return (least cost, tuple of intervals), or (inf, ()) if infeasible.

    Catalog keys are (left, right) interval endpoints and values include the
    entire local price. The initial callback takes the first interval and the
    interface callback takes consecutive intervals. Arithmetic preserves the
    supplied cost type. Use exact endpoints when an endpoint can be reached
    by different floating-point expressions. Ties use sorted interval order.
    """
    if not start < end or not grading > 0:
        raise ValueError('The time horizon and the forward grading must be positive.')
    reached = defaultdict(list)
    costs, previous = {}, {}
    for interval in sorted(catalog, key=lambda pair: (pair[1], pair[0])):
        left, right = interval
        if not left < right or not catalog[interval] >= 0:
            raise ValueError('Intervals must have positive length and nonnegative cost.')
        if left < start or right > end:
            continue
        local = catalog[interval]
        best, predecessor = inf, None
        if left == start:
            initial = initial_cost(interval)
            if not initial >= 0:
                raise ValueError('Initial costs must be nonnegative.')
            best = initial + local
        else:
            for before in reached.get(left, ()):
                if right - left > grading * (left - before[0]):
                    continue
                interface = interface_cost(before, interval)
                if not interface >= 0:
                    raise ValueError('Interface costs must be nonnegative.')
                candidate = costs[before] + interface + local
                if candidate < best:
                    best, predecessor = candidate, before
        if best < inf:
            reached[right].append(interval)
            costs[interval], previous[interval] = best, predecessor

    if not reached[end]:
        return inf, ()
    last = min(reached[end], key=costs.__getitem__)
    score, path = costs[last], []
    while last is not None:
        path.append(last)
        last = previous[last]
    return score, tuple(reversed(path))


@dataclass(frozen=True)
class PricedForest(Generic[Cell]):
    leaves: tuple[Cell, ...]
    error: Scalar
    cost: int
    stopped_at_price: bool


def graded_interval_patch(marked, leaves):
    """Find the graded singleton prerequisite using the current 2:1 grading."""
    left, right = marked
    while True:
        double_width = 2 * (right - left)
        before = left - double_width, left
        after = right, right + double_width
        if before in leaves:
            left, right = before
        elif after in leaves:
            left, right = after
        else:
            return ((left, right),)


def nvb_patch(marked, *, refinement_edge, incident_cells):
    """Find one executable necessary patch in a compatible simplicial forest.

    incident_cells(edge) lists the current leaves incident to the whole
    refinement edge, in a fixed order. At a mismatching simplex the
    generation strictly decreases by the matching-label hypothesis.
    The returned edge star is bisected simultaneously and may omit marked.
    """
    current = marked
    while True:
        edge = refinement_edge(current)
        neighbors = [node for node in incident_cells(edge) if node != current]
        for neighbor in neighbors:
            if refinement_edge(neighbor) != edge:
                current = neighbor
                break
        else:
            return (current, *neighbors)


class PricedBinevForest:
    """Grow one deterministic conforming forest through successively lower prices.

    Costs count roots plus executed unit-cost patches. ``necessary_patch``
    receives the mark and a view of current leaves; the mark may survive.
    Nodes are distinct hashable identifiers with deterministic child and patch
    order. Local errors are finite, nonnegative and subadditive, and vanish
    on the terminal cells of the finite comparison forest. The default tie
    order is insertion order; tie_key selects an alternative fixed order.
    """

    def __init__(self, roots, *, local_error, children, necessary_patch, tie_key=None):
        self.local_error = local_error
        self.children = children
        self.necessary_patch = necessary_patch
        self.errors = {}
        self.penalties = {}
        self.heap = []
        self.serial = count()
        self.tie_key = tie_key
        self.last_price = None
        for root in roots:
            self._insert(root, 0)
        self.cost = len(self.errors)

    def _enqueue(self, node):
        error = self.errors[node]
        if error > 0:
            reciprocal = Fraction(1, int(error)) if isinstance(error, Integral) else 1 / error
            serial = next(self.serial)
            order = self.tie_key(node) if self.tie_key is not None else serial
            heappush(self.heap, (self.penalties[node] + reciprocal, order, serial, node))

    def _insert(self, node, penalty):
        if node in self.errors:
            raise ValueError('The forest contains duplicate nodes.')
        error = self.local_error(node)
        if not 0 <= error < inf:
            raise ValueError('Leaf errors must be finite and nonnegative.')
        self.errors[node], self.penalties[node] = error, penalty
        self._enqueue(node)

    def advance_to(self, price, *, max_cost=None):
        """Extend to the first prefix with maximum priority at most ``price``.

        A cap stops before executing the first patch that would exceed it.
        Its pending mark and every modified priority survive a later call.
        A higher price or a cap below the current cost would require going
        backwards and raises ValueError. The returned leaves are a snapshot.
        """
        if not 0 < price < inf:
            raise ValueError('The prism price must be positive and finite.')
        if self.last_price is not None and price > self.last_price:
            raise ValueError('A resumed search requires a nonincreasing price.')
        if max_cost is not None and max_cost < self.cost:
            raise ValueError('The current forest already exceeds the requested cost.')
        self.last_price = price
        stopped_at_price = True
        while self.heap:
            inverse_priority, _, _, marked = self.heap[0]
            if marked not in self.errors:
                heappop(self.heap)
                continue
            if inverse_priority * price >= 1:
                break
            if max_cost is not None and self.cost >= max_cost:
                stopped_at_price = False
                break
            patch = tuple(self.necessary_patch(marked, self.errors.keys()))
            if (not patch or len(set(patch)) != len(patch)
                    or not all(node in self.errors for node in patch)):
                raise ValueError('An executable patch must contain distinct current leaves.')
            heappop(self.heap)
            self.penalties[marked] = inverse_priority
            if marked not in patch:
                self._enqueue(marked)
            for node in patch:
                inherited = self.penalties.pop(node)
                del self.errors[node]
                for child in self.children(node):
                    self._insert(child, inherited)
            self.cost += 1
        return PricedForest(tuple(self.errors), sum(self.errors.values()), self.cost, stopped_at_price)


def priced_forest(roots, price, *, local_error, children, necessary_patch, max_cost=None):
    """Run a fresh unit-cost conforming Binev search to a prescribed price."""
    search = PricedBinevForest(roots, local_error=local_error, children=children,
                               necessary_patch=necessary_patch)
    return search.advance_to(price, max_cost=max_cost)
def doerfler_marks(indicators, theta):
    """Return the shortest descending prefix carrying θ of the total squared error.

    Each ordered slab supplies (time error², mapping from spatial leaves to
    their error²). At equal weights we preserve slab order, putting its time
    indicator before its spatial leaves in mapping iteration order. For θ=1
    every positive contribution is marked, also in floating-point arithmetic.
    """
    if not 0 < theta <= 1:
        raise ValueError("The bulk fraction must belong to (0, 1].")
    time_mark = object()
    entries = []
    space_marks = []
    for i, (time_error2, space_error2) in enumerate(indicators):
        space_marks.append(set())
        entries.append((time_error2, i, time_mark))
        entries.extend((value, i, cell) for cell, value in space_error2.items())
    if any(not 0 <= value < float("inf") for value, _, _ in entries):
        raise ValueError("Squared local indicators must be finite and nonnegative.")
    entries.sort(key=lambda entry: entry[0], reverse=True)
    total = sum(value for value, _, _ in entries)
    if not total < float("inf"):
        raise ValueError("The total squared indicator must be finite.")
    target = theta * total
    mass = 0
    time_marks = set()
    for value, i, cell in entries:
        if value == 0:
            break
        if cell is time_mark:
            time_marks.add(i)
        else:
            space_marks[i].add(cell)
        mass += value
        if theta < 1 and mass >= target:
            break
    return time_marks, space_marks


def refine_marked(path, marks, *, split_time, meet, containing_cell,
                  refine_cells, enforce_floor, grading):
    """Perform one nested refinement of an admissible space–time path.

    The path consists of ((a,b), spatial mesh) pairs, with exact endpoints.
    split_time(I) returns its m equal, ordered children. Spatial meshes
    support membership of leaf identifiers. meet(M,N) is their largest
    common coarsening; containing_cell(T,M) finds the leaf containing T.
    refine_cells(M, requested) returns a conforming refinement bisecting
    every requested leaf. enforce_floor(M, dt) overlays M with the first
    uniform mesh satisfying diam² ≤ C_rCFL dt. Both return new meshes or
    reuse unchanged input meshes. These geometry operations preserve the
    common refinement forest. Finer uniform floors contain coarser ones.
    """
    time_marks, space_marks = marks
    if not 1 <= grading < float("inf"):
        raise ValueError("Forward grading must be finite and at least one.")
    if not path or len(space_marks) != len(path):
        raise ValueError("Each slab needs a set of spatial marks.")
    if any(i not in range(len(path)) for i in time_marks):
        raise ValueError("Temporal marks must refer to existing slabs.")
    for i, ((a, b), mesh) in enumerate(path):
        if a >= b or (i and a != path[i-1][0][1]):
            raise ValueError("The input slabs must form an ordered partition.")
        if i and b-a > grading * (a-path[i-1][0][0]):
            raise ValueError("The input time partition must satisfy forward grading.")
        if any(cell not in mesh for cell in space_marks[i]):
            raise ValueError("Spatial marks must refer to current leaves.")

    # Split T wherever marked and make its old reduced endpoint cell internal
    # on both sides. On the marked side that ancestor is already internal or T.
    required = [set(marked) for marked in space_marks]
    for i in range(len(path)-1):
        if space_marks[i]:
            current, successor = path[i][1], path[i+1][1]
            reduced = meet(current, successor)
            for cell in space_marks[i]:
                endpoint_cell = containing_cell(cell, reduced)
                if endpoint_cell in successor:
                    required[i+1].add(endpoint_cell)

    # Left-to-right propagation: splitting an old slab reduces the length
    # of its last child by m. Thus each old successor needs at most one split.
    refined = []
    previous_dt = None
    for i, (interval, mesh) in enumerate(path):
        if required[i]:
            mesh = refine_cells(mesh, required[i])
        a, b = interval
        needs_split = i in time_marks or (previous_dt is not None
                                           and b-a > grading * previous_dt)
        pieces = (interval,)
        if needs_split:
            pieces = tuple(split_time(interval))
            if len(pieces) < 2 or pieces[0][0] != a or pieces[-1][1] != b:
                raise ValueError("A temporal subdivision must cover its parent.")
            end = a
            for left, right in pieces:
                if left != end or (right-left)*len(pieces) != b-a:
                    raise ValueError("A temporal subdivision needs consecutive equal children.")
                end = right
        for left, right in pieces:
            dt = right-left
            if previous_dt is not None and dt > grading * previous_dt:
                raise ValueError("The temporal subdivision must use a fixed arity.")
            floor_dt = dt if previous_dt is None else min(previous_dt, dt)
            refined.append(((left, right), enforce_floor(mesh, floor_dt)))
            previous_dt = dt
    return refined


def fine_forest_weights(time_roots, fine_weights, split_time):
    """Tabulate the truncated spatial errors on the finite time forest.

    fine_weights[J] contains e_J(T) on the internal spatial nodes of fine
    slab J only. Each root must be tiled by the fine leaves generated by
    split_time. A missing spatial key denotes zero.
    """
    roots = tuple(time_roots)
    leaves = sorted(fine_weights)
    if not roots or not leaves:
        raise ValueError("The time forest needs roots and fine slabs.")

    def endpoints(intervals):
        points = [intervals[0][0]]
        for left, right in intervals:
            if left != points[-1] or left >= right:
                raise ValueError("Time intervals must be consecutive and have positive length.")
            points.append(right)
        return points

    root_points = endpoints(roots)
    fine_points = endpoints(leaves)
    fine_endpoints = set(fine_points)
    if (root_points[0] != fine_points[0] or root_points[-1] != fine_points[-1]
            or not fine_endpoints.issuperset(root_points)):
        raise ValueError("The fine slabs must tile all original time roots.")
    tables = {}

    def visit(interval):
        if interval in fine_weights:
            weights = fine_weights[interval]
        else:
            weights = {}
            children = tuple(split_time(interval))
            if len(children) < 2:
                raise ValueError("An internal time node needs children.")
            points = endpoints(children)
            if (points[0], points[-1]) != interval or not fine_endpoints.issuperset(points):
                raise ValueError("The fine slabs must descend from the prescribed time subdivision.")
            for child in children:
                for cell, error in visit(child).items():
                    weights[cell] = weights.get(cell, 0) + error
        tables[interval] = weights
        return weights

    for root in roots:
        visit(root)
    return tables


class ConformingCoarsening:
    """One fine solve's finite time forest and its spatial Binev searches.

    intervals lists all nodes, including the original time roots. The
    discretization supplies the root count of each uniform floor G_I,
    a fresh PricedBinevForest rooted there with the truncated leaf errors,
    and the manuscript's L_F(I), K_F(0,I), K_F(I,J). The spatial overlay
    takes neighboring cores as positional arguments and returns their
    least common refinement. The same object serves all budgets in a phase.
    """

    def __init__(self, intervals, *, start, end, grading, root_count, make_forest,
                 temporal_error, initial_cost, interface_cost, overlay):
        self.intervals = tuple(intervals)
        self.start, self.end = start, end
        self.grading = grading
        self.root_count = root_count
        self.make_forest = make_forest
        self.temporal_error = temporal_error
        self.initial_cost = initial_cost
        self.interface_cost = interface_cost
        self.overlay = overlay
        self.forests = {}

    def select(self, price, cap):
        """Return (minimum squared score, selected cores); infeasible gives (inf, ())."""
        if not 0 < price < inf:
            raise ValueError("The price must be positive and finite.")
        costs, cores = {}, {}
        for interval in self.intervals:
            roots = self.root_count(interval)
            if cap is not None and roots > cap:
                continue
            if interval not in self.forests:
                forest = self.make_forest(interval)
                if forest.cost != roots:
                    raise ValueError("The initial patch cost must equal the floor's root count.")
                self.forests[interval] = forest
            prefix = self.forests[interval].advance_to(price, max_cost=cap)
            if prefix.stopped_at_price:
                costs[interval] = self.temporal_error(interval) + (prefix.error + price * prefix.cost)
                cores[interval] = prefix.leaves

        score, path = priced_path(costs, self.grading, start=self.start, end=self.end,
                                  initial_cost=self.initial_cost, interface_cost=self.interface_cost)
        return score, tuple((interval, cores[interval]) for interval in path)

    def realize(self, selection):
        """On each selected slab overlay its core with the adjacent cores."""
        cores = [leaves for _, leaves in selection]
        return [(interval, self.overlay(*cores[max(0, i-1):i+2]))
                for i, (interval, _) in enumerate(selection)]

    def at_price(self, price, cap=None):
        """Return the least score and its realized mesh for a single price query."""
        score, selection = self.select(price, cap)
        return score, self.realize(selection)


class PhaseSearch(Protocol[Mesh, Selection]):
    def select(self, price: Scalar, cap: int) -> tuple[Scalar, Selection]: ...
    def realize(self, selection: Selection) -> Mesh: ...


@dataclass(frozen=True)
class RadauOperations(Generic[Mesh, Solution, Cell, Selection]):
    """Numerical and geometric inputs to the algorithm.

    solve returns the Radau solution on its argument mesh. estimator_squared
    returns its squared estimator. indicators returns its decomposition in
    slab order as (temporal error², spatial errors² by cell); the sum must
    equal estimator_squared. refine executes refine_marked with the mesh's
    subdivision and conformity rules. prepare_coarsening constructs a fresh
    ConformingCoarsening from the fine Galerkin solution and original roots.
    prism_count counts all space–time prisms, summing over slabs.
    """
    solve: Callable[[Mesh], Solution]
    estimator_squared: Callable[[Solution], Scalar]
    indicators: Callable[[Solution], Iterable[tuple[Scalar, Mapping[Cell, Scalar]]]]
    refine: Callable[[Mesh, tuple[set[int], list[set[Cell]]]], Mesh]
    prepare_coarsening: Callable[[Mesh, Solution], PhaseSearch[Mesh, Selection]]
    prism_count: Callable[[Mesh], int]


@dataclass(frozen=True)
class AcceptedMesh(Generic[Mesh, Solution]):
    """An accepted state and the counts for the phase that produced it."""
    level: int
    mesh: Mesh
    solution: Solution
    eta_squared: Scalar
    nested_steps: int = 0
    fine_prisms: int = 0
    time_marks: int = 0
    space_marks: int = 0
    price_tests: int = 0
    coarse_solves: int = 0


def _solve_and_estimate(mesh, operations):
    solution = operations.solve(mesh)
    eta_squared = operations.estimator_squared(solution)
    if not 0 <= eta_squared < inf:
        raise ValueError("The squared estimator must be finite and nonnegative.")
    return solution, eta_squared


def _advance(accepted, operations, initial_budget, theta, reduction, acceptance):
    fine, solution, eta_squared = accepted.mesh, accepted.solution, accepted.eta_squared
    fine_target = reduction**2 * accepted.eta_squared
    target = acceptance**2 * accepted.eta_squared
    nested_steps = time_marks = space_marks = 0
    while eta_squared > fine_target:
        marks = doerfler_marks(operations.indicators(solution), theta)
        time_marks += len(marks[0])
        space_marks += sum(len(cells) for cells in marks[1])
        fine = operations.refine(fine, marks)
        solution, eta_squared = _solve_and_estimate(fine, operations)
        nested_steps += 1

    search = operations.prepare_coarsening(fine, solution)
    budget = initial_budget
    price_tests = coarse_solves = 0
    while True:
        price = target / budget
        score, selected = search.select(price, budget)
        price_tests += 1
        if score <= target:
            candidate = search.realize(selected)
            measured, measured_squared = _solve_and_estimate(candidate, operations)
            coarse_solves += 1
            if measured_squared <= target:
                return AcceptedMesh(accepted.level + 1, candidate, measured, measured_squared,
                                    nested_steps, operations.prism_count(fine), time_marks,
                                    space_marks, price_tests, coarse_solves)
        budget *= 2


def optimal(initial_mesh: Mesh, operations: RadauOperations[Mesh, Solution, Cell, Selection],
            *, theta: Scalar, reduction: Scalar, acceptance: Scalar
            ) -> Iterator[AcceptedMesh[Mesh, Solution]]:
    """Yield Q₀ and successive accepted meshes; a zero estimator ends the sequence.

    reduction is λ and acceptance is μ. The manuscript proves termination
    of each positive phase for its admissible inputs and sufficiently small
    λ/μ. Both thresholds use the last accepted estimator. The first budget
    of every phase is the prism count of Q₀. A caller can stop at any
    accepted mesh or take a finite prefix of a positive infinite sequence.
    """
    if not 0 < theta <= 1 or not 0 < reduction < acceptance < 1:
        raise ValueError("Require 0 < theta <= 1 and 0 < reduction < acceptance < 1.")
    initial_budget = operations.prism_count(initial_mesh)
    if not isinstance(initial_budget, Integral) or initial_budget <= 0:
        raise ValueError("The initial prism count must be a positive integer.")
    solution, eta_squared = _solve_and_estimate(initial_mesh, operations)
    accepted = AcceptedMesh(0, initial_mesh, solution, eta_squared)
    yield accepted
    while accepted.eta_squared > 0:
        accepted = _advance(accepted, operations, initial_budget, theta, reduction, acceptance)
        yield accepted
