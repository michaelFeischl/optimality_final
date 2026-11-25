"""End-to-end checks on two full refinement and coarsening cycles."""

from collections import Counter
import unittest
from unittest.mock import patch

import example_planar_constant as experiment
from planar_constant_mesh import meet
from planar_constant_radau import solve


def physical_boundary(side):
    (x, y), (u, v) = side
    if x == u:
        return abs(x) == 1 or (x == 0 and max(y,v) <= 0)
    if y == v:
        return abs(y) == 1 or (y == 0 and min(x,u) >= 0)
    return False


class PlanarConstantExperimentTests(unittest.TestCase):
    def test_zero_initial_data_measured_cycles(self):
        adaptive = list(experiment.adaptive_results(110, initial_value=0.))
        uniform = list(experiment.uniform_results(110, initial_value=0.))
        self.assertGreaterEqual(len(adaptive), 3)
        self.assertGreaterEqual(adaptive[-1]['prisms'], 110)
        self.assertEqual(adaptive[0]['eta'], uniform[0]['eta'])
        for row in adaptive + uniform:
            self.assertEqual(row['initial_error'], 0.)
            self.assertEqual(row['eta'], row['residual_eta'])

    def check_admissibility(self, path):
        self.assertEqual(path[0][0][0], 0)
        self.assertEqual(path[-1][0][1], 1)
        for i, ((a,b), mesh) in enumerate(path):
            self.assertLess(a, b)
            if i:
                c,d = path[i-1][0]
                self.assertEqual(a, d)
                self.assertLessEqual(b-a, 4*(d-c))
            next_mesh = path[min(i+1,len(path)-1)][1]
            for triangle in meet(mesh,next_mesh).values():
                diam2 = max((x-u)**2+(y-v)**2 for (x,y),(u,v) in triangle.edges)
                self.assertLessEqual(diam2, 128*(b-a))
            edges = Counter(side for triangle in mesh.values() for side in triangle.edges)
            for side,count in edges.items():
                self.assertEqual(count, 1 if physical_boundary(side) else 2)

    def test_measured_cycles_and_uniform_competition(self):
        measured = []
        coarsen_starts = []
        make_search = experiment.MixedCoarsening

        def measure(path):
            solution = solve(path)
            measured.append((path,solution.eta))
            return solution

        def begin_coarsening(fine, solution, *args):
            coarsen_starts.append(len(measured))
            self.assertIs(fine, measured[-1][0])
            self.assertEqual(solution.eta, measured[-1][1])
            return make_search(fine,solution,*args)

        with patch.object(experiment,'solve',side_effect=measure), \
             patch.object(experiment,'MixedCoarsening',side_effect=begin_coarsening):
            adaptive = experiment.adaptive_results(110, reduction=.65, acceptance=.82)
            row = next(adaptive)
            self.assertEqual((row['prisms'],row['slabs']), (24,1))
            initial = row
            phases = 0
            while row['prisms'] < 110:
                phases += 1
                start = len(measured)
                previous = row
                row = next(adaptive)
                self.assertEqual(len(coarsen_starts), phases)
                split = coarsen_starts[-1]
                self.assertEqual(row['nested_steps'], split-start)
                for _,eta in measured[start:split-1]:
                    self.assertGreater(eta, .65*previous['eta'])
                fine,fine_eta = measured[split-1]
                self.assertLessEqual(fine_eta, .65*previous['eta'])
                self.assertEqual(row['fine_prisms'], experiment.prism_count(fine))
                self.assertEqual(row['coarse_solves'], len(measured)-split)
                self.assertGreater(row['coarse_solves'], 0)
                for _,eta in measured[split:-1]:
                    self.assertGreater(eta, .82*previous['eta'])
                accepted,eta = measured[-1]
                self.assertLessEqual(eta, .82*previous['eta'])
                self.assertEqual(row['eta'], eta)
                self.assertEqual(row['prisms'], experiment.prism_count(accepted))
                self.assertAlmostEqual(eta**2,row['space_eta']**2+row['time_eta']**2+
                                       row['initial_error']**2,places=12)
                self.check_admissibility(fine)
                self.check_admissibility(accepted)
            with self.assertRaises(StopIteration):
                next(adaptive)

        self.assertGreaterEqual(phases, 2)
        self.assertGreater(row['time_marks'], 0)
        self.assertGreater(row['space_marks'], 0)
        self.assertGreater(row['spatial_meshes'], 1)
        self.assertLess(row['min_dt'], row['max_dt'])
        self.assertLess(row['prisms'], row['fine_prisms'])

        # Enumerate independently affordable (triangles,slabs) products on the
        # common forest. At generation g, diam(T)^2=2^(1-g) on every triangle.
        budget = row['prisms']
        uniform = list(experiment.uniform_results(budget))
        expected = {(6*2**g,4**j)
                    for g in range(2,budget.bit_length())
                    for j in range(budget.bit_length())
                    if 6*2**g * 4**j <= budget and 2*4**j <= 128*2**g}
        actual = [(r['first_triangles'],r['slabs']) for r in uniform]
        self.assertCountEqual(actual,expected)
        common = next(r for r in uniform if r['prisms'] == initial['prisms'])
        self.assertEqual(common['eta'], initial['eta'])
        self.assertLess(row['eta'], min(r['eta'] for r in uniform))


if __name__ == '__main__':
    unittest.main()
