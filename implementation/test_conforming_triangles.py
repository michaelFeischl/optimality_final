"""Check the planar example against exact integrals and geometric conformity."""
from collections import Counter
from fractions import Fraction
import unittest

from example_conforming_triangles import ConformingTriangles, SpatialHeatError, square_roots


class ConformingTriangleTests(unittest.TestCase):
    def test_manufactured_weights(self):
        error = SpatialHeatError()
        active, inactive = square_roots()
        # Over 0<y<x<1, integral x^i*y^j = 1/((j+1)*(i+j+2)).
        reference = Fraction(398874919, 83825280000)
        self.assertAlmostEqual(error(active), float(reference), places=15)
        self.assertEqual(error(inactive), 0)

    def test_conformity_and_penalties_at_every_prefix(self):
        search = ConformingTriangles(square_roots(), SpatialHeatError())
        prepared = []
        for i in range(1, 33):
            previous = dict(search.penalties)
            weights = dict(search.weights)
            step = search.advance()
            if i == 1:
                self.assertEqual(set(step.split), {'0', '1'})
            charge = 1/weights[step.marked]
            if step.marked not in step.split:
                prepared.append(i)
                self.assertEqual(search.penalties[step.marked], previous[step.marked]+charge)
            for parent in step.split:
                expected = previous[parent] + (charge if parent == step.marked else 0)
                for index in (0, 1):
                    self.assertEqual(search.penalties[f'{parent}.{index}'], expected)
            self.assertLessEqual(sum(search.weights.values()), sum(weights.values())+1e-14)
            edges = Counter(side for tri in search.cells.values() for side in tri.edges)
            for ((x1, y1), (x2, y2)), count in edges.items():
                boundary = (x1 == x2 and x1 in (0, 1)) or (y1 == y2 and y1 in (0, 1))
                self.assertEqual(count, 1 if boundary else 2)
        self.assertEqual(prepared[:2], [7, 9])


if __name__ == '__main__':
    unittest.main()
