"""Exact decision tests for the manuscript algorithm, independent of a PDE solver."""

from fractions import Fraction
from math import inf
import unittest

from optimal import RadauOperations, doerfler_marks, fine_forest_weights, optimal


class OptimalTests(unittest.TestCase):
    def test_truncated_weights_on_two_time_roots(self):
        roots = ((0, 4), (4, 8))
        half = Fraction(1, 2)
        fine = {(0, 2): {"a": half}, (2, 4): {"a": half, "b": half},
                (4, 8): {"c": half}}

        def split(interval):
            a, b = interval
            mid = Fraction(a+b, 2)
            return ((a, mid), (mid, b))

        tables = fine_forest_weights(roots, fine, split)
        self.assertEqual(tables, {**fine, (0, 4): {"a": 1, "b": half}})
        with self.assertRaises(ValueError):
            fine_forest_weights(roots, {(0, 1): {}, (1, 4): {}, (4, 8): {}}, split)

    def test_bulk_prefix_on_squared_indicators(self):
        indicators = [(3, {"a": 4}), (0, {"b": 3, "c": 0})]
        # 4 + 3 is exactly the threshold. Slab order breaks the tie at 3.
        self.assertEqual(doerfler_marks(indicators, Fraction(7, 10)),
                         ({0}, [{"a"}, set()]))
        self.assertEqual(doerfler_marks(indicators, 1), ({0}, [{"a"}, {"b"}]))
        self.assertEqual(doerfler_marks([(0, {"c": 0})], 1), (set(), [set()]))

    def test_zero_initial_estimator(self):
        def unexpected(*args):
            self.fail("A zero initial estimator must terminate before refinement or coarsening.")

        solves = []

        def solve(mesh):
            solves.append(mesh)
            return 0

        ops = RadauOperations(solve=solve, estimator_squared=lambda value: value,
                              indicators=unexpected, refine=unexpected,
                              prepare_coarsening=unexpected, prism_count=lambda mesh: 2)
        levels = list(optimal("initial", ops, theta=1, reduction=Fraction(1, 2),
                              acceptance=Fraction(3, 4)))
        self.assertEqual(solves, ["initial"])
        self.assertEqual([(r.level, r.mesh, r.eta_squared) for r in levels],
                         [(0, "initial", 0)])

    def test_measured_phases_and_original_budget(self):
        # Each mesh has a prescribed squared estimator. All comparisons are exact.
        errors = {"initial": 16, "intermediate": 5, "fine1": 4, "rejected": 10,
                  "accepted": 9, "fine2": Fraction(9, 4), "zero": 0}
        counts = {"initial": 2, "intermediate": 4, "fine1": 6, "rejected": 5,
                  "accepted": 7, "fine2": 9, "zero": 4}
        refine_to = {"initial": "intermediate", "intermediate": "fine1",
                     "accepted": "fine2"}
        solved, prepared, prices, realized = [], [], [], []

        def solve(mesh):
            solved.append(mesh)
            return (mesh, errors[mesh])

        class Search:
            def __init__(self, fine):
                self.fine = fine

            def select(self, price, cap):
                prices.append((self.fine, cap, price))
                if self.fine == "fine2":
                    return Fraction(81, 16), ("zero",)
                return {
                    2: (inf, ()),                 # Infeasible tiling.
                    4: (10, ("above_score",)),    # Feasible and over the score limit.
                    8: (9, ("rejected",)),        # Score passes, measured estimate fails.
                    16: (9, ("accepted",)),       # Equality in both tests.
                }[cap]

            def realize(self, selection):
                mesh, = selection
                realized.append(mesh)
                return mesh

        def prepare(fine, solution):
            self.assertEqual(solution, (fine, errors[fine]))
            prepared.append(fine)
            return Search(fine)

        ops = RadauOperations(solve=solve, estimator_squared=lambda solution: solution[1],
                              indicators=lambda solution: [(solution[1], {})],
                              refine=lambda mesh, marks: refine_to[mesh],
                              prepare_coarsening=prepare, prism_count=counts.__getitem__)
        levels = list(optimal("initial", ops, theta=1, reduction=Fraction(1, 2),
                              acceptance=Fraction(3, 4)))
        self.assertEqual([(r.level, r.mesh, r.eta_squared) for r in levels],
                         [(0, "initial", 16), (1, "accepted", 9), (2, "zero", 0)])
        self.assertEqual([(r.nested_steps, r.fine_prisms, r.time_marks, r.space_marks,
                           r.price_tests, r.coarse_solves) for r in levels[1:]],
                         [(2, 6, 2, 0, 4, 2), (1, 9, 1, 0, 1, 1)])
        self.assertEqual(prepared, ["fine1", "fine2"])
        self.assertEqual(realized, ["rejected", "accepted", "zero"])
        self.assertEqual(solved, ["initial", "intermediate", "fine1", "rejected",
                                  "accepted", "fine2", "zero"])
        self.assertEqual(prices, [("fine1", cap, Fraction(9, cap)) for cap in (2, 4, 8, 16)]
                         + [("fine2", 2, Fraction(81, 32))])
        self.assertTrue(all(isinstance(price, Fraction) for _, _, price in prices))


if __name__ == "__main__":
    unittest.main()
