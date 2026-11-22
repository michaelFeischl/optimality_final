"""Independent integral and mixed mesh checks for the planar Binev search."""

import unittest
from fractions import Fraction

import numpy as np
from numpy.polynomial.legendre import leggauss

from example_general_heat_search import basis, legendre
from planar_constant_coarsen import MixedCoarsening, _initial_weight
from planar_constant_mesh import meet, quarter, uniform_cells
from planar_constant_radau import solve


class PlanarConstantCoarsenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = (Fraction(0),Fraction(1))
        time = quarter(root)
        cls.path = [(i,uniform_cells(level)) for i,level in zip(time,(4,2,3,2))]
        cls.sol = solve(cls.path)
        cls.search = MixedCoarsening(cls.path,cls.sol)
        cls.root = root

    def test_time_projection_and_spatial_variance_against_direct_quadrature(self):
        table = self.search.tables[self.root]
        q, wt = leggauss(4)
        q, wt = (1+q)/2,wt/2
        projected = np.zeros_like(table.coefficients)
        energy = 0.
        score_on_root = 0.
        for ((a,b),_),slab in zip(self.path,self.sol.slabs):
            inds = {name:i for i,name in enumerate(slab.names)}
            fine_indices = []
            for name in table.names:
                while name not in inds:
                    name = name.rsplit('.', 1)[0]
                fine_indices.append(inds[name])
            area = slab.areas
            root_ids = [i for i,n in enumerate(slab.names) if n.startswith('0.')]
            time_samples = basis(q) @ slab.gradients
            for k, (p, w) in enumerate(zip(q,wt)):
                time = float(a)+float(b-a)*p
                quadrature = float(b-a)*w
                g = time_samples[:,k]
                energy += quadrature*np.sum(area[:,None]*g*g)
                coeff = np.array([1,3,5])*legendre(np.array([time]))[0]
                projected += quadrature*coeff[None,:,None]*g[fine_indices,None,:]
                grad = g[root_ids]
                diff = grad-np.average(grad,axis=0,weights=area[root_ids])
                score_on_root += quadrature*np.sum(area[root_ids,None]*diff*diff)
        np.testing.assert_allclose(table.coefficients,projected,rtol=1e-13,atol=1e-13)
        size = np.array([2**(-1-name.count('.')) for name in table.names])
        low = np.sum(size[:,None]*(projected[:,0]**2+projected[:,1]**2/3))
        self.assertAlmostEqual(table.temporal_error2,energy-low,places=12)
        fine0 = sum(_initial_weight(name) for name in self.path[0][1] if name.startswith('0.'))
        expected = score_on_root + _initial_weight('0') - fine0
        self.assertAlmostEqual(table.spatial_weights['0'],expected,places=12)

    def test_initial_projection_and_interface_scores(self):
        initial = self.path[0][0]
        self.assertAlmostEqual(self.search.jump(None,initial),self.search.initial_base,places=12)
        self.assertLessEqual(self.search.initial_base,self.sol.initial_error2)
        self.assertLessEqual(self.sol.initial_error2,1.5*self.search.initial_base+1e-12)
        for (i,_),(j,_) in zip(self.path,self.path[1:]):
            self.assertLess(self.search.jump(i,j),1e-22)

    def test_regrowth_and_conforming_mixed_output(self):
        path = [(self.root,uniform_cells(2))]
        sol = solve(path)
        from planar_constant_mesh import refine
        for _ in range(3):
            path,_ = refine(path,sol,.5,4,128.)
            sol = solve(path)
        search = MixedCoarsening(path,sol)
        scores = []
        for price in (1e-3,1e-5,1e-7):
            score,candidate = search.at_price(price)
            scores.append(score)
            self.assertEqual(candidate[0][0][0],0)
            self.assertEqual(candidate[-1][0][1],1)
            for i,((a,b),cells) in enumerate(candidate):
                reduced = meet(cells,candidate[min(i+1,len(candidate)-1)][1])
                self.assertLessEqual(max(2**(1-name.count('.')) for name in reduced),128*(b-a))
                if i:
                    left,_=candidate[i-1]
                    self.assertEqual(a,left[1])
                    self.assertLessEqual(b-a,4*(left[1]-left[0]))
        self.assertLessEqual(scores[-1],scores[0])
        self.assertGreater(len(candidate),1)
        self.assertGreater(len({frozenset(m) for _,m in candidate}),1)


if __name__ == '__main__':
    unittest.main()
