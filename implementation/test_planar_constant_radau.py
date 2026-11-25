"""Independent small-mesh Galerkin and residual checks for the L-shaped constant data."""

import unittest

import numpy as np
from numpy.polynomial.legendre import leggauss

from planar_constant_radau import ROOTS, solve
from planar_constant_reference import modal_error


def uniform(generation):
    cells = {str(i): t for i,t in enumerate(ROOTS)}
    for _ in range(generation):
        cells = {name+'.'+str(i):child for name,tri in cells.items()
                 for i,child in enumerate(tri.children())}
    return cells


class DenseMesh:
    def __init__(self, cells):
        triangles = list(cells.values())
        pts = np.array([(t.a,t.newest,t.b) for t in triangles])
        self.xyz, self.nodes = np.unique(pts.reshape(-1,2),axis=0,return_inverse=True)
        self.nodes = self.nodes.reshape(-1,3)
        self.mass = np.zeros((len(self.xyz),len(self.xyz)))
        self.stiff = np.zeros_like(self.mass)
        self.areas, self.grads = [],[]
        self.edges = {}
        for i,ids in enumerate(self.nodes):
            points = self.xyz[ids]
            coeff = np.linalg.inv(np.column_stack((np.ones(3),points)))
            area = abs(np.linalg.det(points[1:]-points[0]))/2
            self.areas.append(area)
            self.grads.append(coeff[1:,:].T)
            self.mass[np.ix_(ids,ids)] += area*(np.eye(3)+1)/12
            self.stiff[np.ix_(ids,ids)] += area*coeff[1:].T@coeff[1:]
            for a,b in zip(ids,np.roll(ids,1)):
                self.edges.setdefault(tuple(sorted((a,b))),[]).append(i)
        boundary = {j for edge, owners in self.edges.items() if len(owners)==1 for j in edge}
        self.free = [i for i in range(len(self.xyz)) if i not in boundary]
        self.areas = np.array(self.areas)

    def eval_matrix(self, points):
        mat = np.zeros((len(points),len(self.xyz)))
        for row,p in enumerate(points):
            for ids in self.nodes:
                bary = np.linalg.solve(np.vstack((np.ones(3),self.xyz[ids].T)),
                                       np.r_[1.,p])
                if np.min(bary)>=-1.e-11:
                    mat[row,ids] = bary
                    break
            else:
                raise ValueError("No containing simplex")
        return mat


def dense_solve(meshes, outgoing, durations):
    """Directly impose both collocation equations on P1 test functions."""
    previous = None
    stages = []
    for mesh,coarse,dt in zip(meshes,outgoing,durations):
        x = np.eye(len(mesh.xyz))[:,mesh.free]
        p = coarse.eval_matrix(mesh.xyz)[:,coarse.free]
        m,k = mesh.mass,mesh.stiff
        load = m@np.ones(len(m))
        if previous is None:
            incoming = x@np.linalg.solve(x.T@m@x,x.T@load)
        else:
            incoming = previous.eval_matrix(mesh.xyz)@trace
        # Right Radau at 1/3 and 1 in the (incoming, middle, outgoing) nodal basis.
        block = np.block([[x.T@(dt*k+1.5*m)@x, .5*x.T@m@p],
                          [-4.5*p.T@m@x, p.T@(dt*k+2.5*m)@p]])
        rhs = np.r_[x.T@(dt*load+2*m@incoming),p.T@(dt*load-2*m@incoming)]
        mid,end = np.split(np.linalg.solve(block,rhs),[len(mesh.free)])
        poly = np.stack((incoming,x@mid,p@end))
        previous = coarse
        trace = np.zeros(len(coarse.xyz))
        trace[coarse.free] = end
        stages.append(poly)
    return stages


def independent_indicators(mesh,coarse,poly,dt):
    """Direct space quadrature, corner fluxes, and time projection onto endpoint mode."""
    bary = np.full((3,3),1/6)+np.eye(3)/2
    q,w = leggauss(4)
    q,w = (q+1)/2,w/2
    # Invert the Vandermonde once to recover monomial coefficients of the trial.
    vand = np.vander([0.,1/3,1.],3,increasing=True)
    coeff = np.linalg.solve(vand,poly)
    grad = np.einsum('seb,ebd->sed',coeff[:,mesh.nodes],mesh.grads)
    centroids = np.mean(mesh.xyz[mesh.nodes],axis=1)
    parents = []
    for point in centroids:
        for i,ids in enumerate(coarse.nodes):
            ref = np.linalg.solve(np.vstack((np.ones(3),coarse.xyz[ids].T)),np.r_[1.,point])
            if min(ref)>=-1e-12:
                parents.append(i)
                break
    h = np.sqrt(mesh.areas)
    H = np.sqrt(coarse.areas[parents])
    temporal,space = np.zeros(len(h)),np.zeros(len(h))
    # Degree-2 endpoint Riesz representer normalized so integral psi²=1, psi(1)=3.
    endpoint_poly = lambda t:(1 + 3*(2*t-1) + 5*(6*t*t-6*t+1))/3
    volume_e = np.zeros((len(h),3))
    flux_e = {edge:0. for edge,ids in mesh.edges.items() if len(ids)==2}
    for t,weight in zip(q,w):
        g = grad[0]+t*(grad[1]+t*grad[2])
        defect = (t-1/3)*(t-1)*grad[2]
        temporal += dt*weight*mesh.areas*np.einsum('ed,ed->e',defect,defect)
        nodal_deriv = (coeff[1]+2*t*coeff[2])/dt
        residual = 1 - nodal_deriv[mesh.nodes] @ bary.T
        space += dt*weight*mesh.areas**2*np.mean(residual**2,axis=1)
        volume_e += weight*endpoint_poly(t)*residual
        for edge in flux_e:
            l,r = mesh.edges[edge]
            tangent = mesh.xyz[edge[1]]-mesh.xyz[edge[0]]
            length = np.linalg.norm(tangent)
            flux = (g[l]-g[r]) @ np.array([-tangent[1],tangent[0]])/length
            flux_e[edge] += weight*endpoint_poly(t)*flux
            space[[l,r]] += dt*weight*h[[l,r]]*length*flux**2
    space += dt*(H**2-h**2)*mesh.areas*np.mean(volume_e**2,axis=1)
    for edge,flux in flux_e.items():
        ids = mesh.edges[edge]
        length = np.linalg.norm(mesh.xyz[edge[1]]-mesh.xyz[edge[0]])
        space[ids] += dt*(H[ids]-h[ids])*length*flux**2
    return space,temporal


class ConstantDataTests(unittest.TestCase):
    def test_modal_error_against_space_time_quadrature(self):
        for initial_value in (0., 1.):
            with self.subTest(initial_value=initial_value):
                self.check_modal_error(initial_value)

    def check_modal_error(self, initial_value):
        cells = uniform(3)
        path = [((0.,.25),cells),((.25,1.),uniform(2))]
        result = solve(path, initial_value=initial_value)
        if initial_value == 0:
            np.testing.assert_array_equal(result.slabs[0].nodal[:, 0], 0.)
            self.assertEqual(result.initial_error2, 0.)
        # Independently integrate the exact ODE moment minus the computed
        # polynomial in physical time, using a Duffy rule anchored at vertex b.
        q,w = leggauss(24)
        q,w = (q+1)/2,w/2
        r,s = np.meshgrid(q,q,indexing='ij')
        bary = np.stack((r*(1-s),r*s,1-r),axis=-1).reshape(-1,3)
        weight = (2*r*w[:,None]*w).ravel()
        total = 0.
        for ((a,b),cells),slab in zip(path,result.slabs):
            vertices = np.array([(t.a,t.newest,t.b) for t in cells.values()])
            xy = bary @ vertices
            x,y = np.moveaxis(xy,2,0)
            psi = np.sin(np.pi*x)*np.sin(np.pi*y)
            mode = np.einsum('esv,ev->s',slab.nodal,
                             slab.areas[:,None]*((weight*psi)@bary))
            lagrange = np.array([3*(q-1/3)*(q-1),-4.5*q*(q-1),1.5*q*(q-1/3)])
            t = a+(b-a)*q
            decay = np.exp(-2*np.pi**2*t)
            exact = (4/np.pi**2)*(initial_value*decay+(1-decay)/(2*np.pi**2))
            total += (b-a)*np.dot(w,(exact-mode@lagrange)**2)
        self.assertAlmostEqual(modal_error(path,result),np.sqrt(total),places=13)

    def test_mixed_radau_and_initial_projection(self):
        coarse,fine = uniform(2),uniform(3)
        path = [((0.,.125),fine),((.125,.5),coarse),((.5,1.),fine)]
        result = solve(path)
        a,b = DenseMesh(fine),DenseMesh(coarse)
        meshes,out = [a,b,a],[b,b,a]
        durations = [.125,.375,.5]
        stages = dense_solve(meshes,out,durations)
        initial = 1-stages[0][0]
        self.assertAlmostEqual(result.initial_error2,initial@a.mass@initial,places=12)
        for slab,mesh,end,stage,dt in zip(result.slabs,meshes,out,stages,durations):
            np.testing.assert_allclose(slab.nodal,stage[:,mesh.nodes].transpose(1,0,2),
                                       rtol=1e-9,atol=5e-12)
            expected = independent_indicators(mesh,end,stage,dt)
            np.testing.assert_allclose(slab.space_eta2,expected[0],atol=1e-12,rtol=2e-9)
            np.testing.assert_allclose(slab.time_eta2,expected[1],atol=1e-12,rtol=2e-9)
        self.assertAlmostEqual(result.eta**2,result.residual_eta**2+result.initial_error2)

    def test_empty_root_space(self):
        result = solve([((0.,1.),uniform(0))])
        self.assertAlmostEqual(result.initial_error2,3.)
        self.assertAlmostEqual(result.residual_eta**2,1.5)


if __name__ == '__main__':
    unittest.main()
