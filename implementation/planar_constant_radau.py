"""Mixed-mesh P1-space, quadratic-time Radau solver for constant data on the L-shape.

A path is an ordered list [(physical_time_interval, {NVB_leaf_name: Triangle})].
The six binary root identifiers refer to planar_radau.lshape_roots().
The initial condition is its consistent-mass L2 projection on the first slab.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss

from example_general_heat_search import RADAU, basis
from planar_radau import lshape_roots


ROOTS = lshape_roots()
D = basis(RADAU[1:], True)
Q, W = leggauss(3)
Q, W = (Q+1)/2, W/2


@lru_cache(maxsize=60000)
def _triangle(name):
    if '.' not in name:
        return ROOTS[int(name)]
    parent, child = name.rsplit('.', 1)
    return _triangle(parent).children()[int(child)]


def _mass_norm(values):
    return (np.sum(values*values, axis=-1) + np.sum(values, axis=-1)**2)/12


class _Geometry:
    """Conforming mesh, exact local P1 matrices and interior CSR assembly."""

    def __init__(self, names):
        self.names = names
        self.index = {name: i for i, name in enumerate(names)}
        points = np.array([(t.a, t.newest, t.b) for t in map(_triangle, names)])
        coords, vertices = np.unique(points.reshape(-1,2), axis=0, return_inverse=True)
        self.points, self.coords = points, coords
        self.vertices = vertices.reshape(-1,3)
        v = self.vertices
        signed = ((points[:,1,0]-points[:,0,0])*(points[:,2,1]-points[:,0,1])
                  -(points[:,2,0]-points[:,0,0])*(points[:,1,1]-points[:,0,1]))
        self.areas = abs(signed)/2
        tangent = np.roll(points,-2,axis=1)-np.roll(points,-1,axis=1)
        self.grad_phi = np.stack((-tangent[...,1],tangent[...,0]),axis=-1)/signed[:,None,None]
        edges = np.stack((np.roll(v,-1,axis=1), np.roll(v,-2,axis=1)),axis=-1)
        edges.sort(axis=2)
        keys = (edges[...,0]*len(coords)+edges[...,1]).ravel()
        order = np.argsort(keys)
        starts = np.r_[0, np.flatnonzero(np.diff(keys[order]))+1]
        counts = np.diff(np.r_[starts,len(order)])
        if max(counts) > 2:
            raise ValueError("Nonmanifold spatial mesh")
        interior = np.ones(len(coords), dtype=bool)
        interior[edges.reshape(-1,2)[order[starts[counts==1]]].ravel()] = False
        self.free = np.flatnonzero(interior)
        self.size = len(self.free)
        inside = starts[counts==2]
        self.left, self.right = order[inside]//3, order[inside+1]//3
        side = tangent.reshape(-1,2)[order[inside]]
        self.length = np.linalg.norm(side,axis=1)
        self.normal = np.stack((side[:,1],-side[:,0]),axis=1)/self.length[:,None]
        ids = np.cumsum(interior)-1
        self.load = np.bincount(v.ravel(),np.repeat(self.areas/3,3),
                                minlength=len(coords))[self.free]
        if self.size:
            row = np.broadcast_to(ids[v][:,:,None], (len(v),3,3))
            col = np.broadcast_to(ids[v][:,None,:], row.shape)
            use = interior[v][:,:,None] & interior[v][:,None,:]
            keys = row[use]*self.size+col[use]
            order = np.argsort(keys)
            keys = keys[order]
            starts = np.r_[0, np.flatnonzero(np.diff(keys))+1]
            row, self.col = keys[starts]//self.size, keys[starts]%self.size
            self.offset = np.r_[0, np.flatnonzero(np.diff(row))+1]
            k = self.areas[:,None,None]*(self.grad_phi @ self.grad_phi.transpose(0,2,1))
            m = self.areas[:,None,None]*((np.eye(3)+1)/12)
            self.k = np.add.reduceat(k[use][order],starts)
            self.m = np.add.reduceat(m[use][order],starts)
            self.diag = row==self.col
        else:
            self.col = self.offset = np.array([], dtype=int)
            self.k = self.m = np.array([])
            self.diag = np.array([],dtype=bool)

    def apply(self, coeff, vec):
        return np.add.reduceat(coeff*vec[self.col],self.offset)

    def full(self, vec):
        out = np.zeros(len(self.coords))
        out[self.free] = vec
        return out


@lru_cache(maxsize=80)
def _geometry(names):
    return _Geometry(names)


@lru_cache(maxsize=80)
def _joint(first, second):
    """Names of leaves of the largest common coarsening of two binary meshes."""
    if first == second:
        return first
    a,b = set(first),set(second)
    leaves = []
    stack = [str(i) for i in reversed(range(len(ROOTS)))]
    while stack:
        node = stack.pop()
        if node in a or node in b:
            leaves.append(node)
        else:
            stack.extend((node+'.1',node+'.0'))
    return tuple(leaves)


class _Inclusion:
    """Coordinate transfer for nested P1 spaces, including its transpose."""

    def __init__(self, coarse, fine):
        self.identity = coarse is fine
        self.coarse_size = coarse.size
        if self.identity:
            self.owner = np.arange(len(fine.names))
            return
        owner = []
        for name in fine.names:
            while name not in coarse.index:
                name = name.rsplit('.',1)[0]
            owner.append(coarse.index[name])
        self.owner = np.array(owner)
        # Choose one incident fine triangle per fine interior vertex.
        _, pos = np.unique(fine.vertices.ravel(),return_index=True)
        local_parent = self.owner[pos[fine.free]//3]
        delta = fine.coords[fine.free] - coarse.points[local_parent,0]
        weights = np.einsum('nd,njd->nj',delta,coarse.grad_phi[local_parent])
        weights[:,0] += 1.
        ids = np.full(len(coarse.coords),coarse.size,dtype=int)
        ids[coarse.free] = np.arange(coarse.size)
        self.cols = ids[coarse.vertices[local_parent]]
        self.weights = weights

    def up(self, values):
        if self.identity:
            return values
        return np.sum(self.weights*np.r_[values,0.][self.cols],axis=1)

    def down(self, values):
        if self.identity:
            return values
        return np.bincount(self.cols.ravel(), (self.weights*values[:,None]).ravel(),
                           minlength=self.coarse_size+1)[:self.coarse_size]


@lru_cache(maxsize=100)
def _inclusion(coarse, fine):
    return _Inclusion(coarse,fine)


def _bicgstab(product, rhs, diagonal):
    """Diagonal-preconditioned BiCGSTAB. Verify the original system after the solve."""
    norm = np.linalg.norm(rhs)
    x = np.zeros_like(rhs)
    if norm == 0:
        return x
    r = rhs.copy()
    shadow = r.copy()
    direction = r.copy()
    rho = np.dot(shadow,r)
    for _ in range(5*len(rhs)+40):
        phat = direction/diagonal
        v = product(phat)
        alpha = rho/np.dot(shadow,v)
        s = r-alpha*v
        x += alpha*phat
        if np.linalg.norm(s) <= 2e-12*norm:
            return x
        shat = s/diagonal
        t = product(shat)
        omega = np.dot(t,s)/np.dot(t,t)
        x += omega*shat
        r = s-omega*t
        if np.linalg.norm(r) <= 2e-12*norm:
            return x
        new_rho = np.dot(shadow,r)
        if not np.isfinite(new_rho):
            break
        direction = r+(new_rho/rho)*(alpha/omega)*(direction-omega*v)
        rho = new_rho
    raise RuntimeError("The iterative Radau solver failed to converge")


class _StageSystem:
    def __init__(self, fine, coarse, dt):
        self.fine, self.coarse = fine,coarse
        self.p = _inclusion(coarse,fine)
        self.dt = dt
        self.a = dt*fine.k+D[0,1]*fine.m
        self.d = dt*coarse.k+D[1,2]*coarse.m
        self.diagonal = np.r_[self.a[fine.diag],self.d[coarse.diag]]
        n = len(self.diagonal)
        # Repeated small mesh/time pairs share the same stage equations.
        self.inverse = None
        if 0<n<=100:
            self.inverse = np.linalg.inv(np.stack([self.product(v) for v in np.eye(n)],axis=1))

    def product(self, vec):
        f,c,p = self.fine,self.coarse,self.p
        x,y = vec[:f.size], vec[f.size:]
        first = f.apply(self.a,x) + D[0,2]*f.apply(f.m,p.up(y))
        last = D[1,1]*p.down(f.apply(f.m,x)) + c.apply(self.d,y)
        return np.r_[first,last]

    def solve(self, incoming):
        f,c = self.fine,self.coarse
        mw = f.apply(f.m,incoming)
        rhs = np.r_[self.dt*f.load-D[0,0]*mw,self.dt*c.load-D[1,0]*self.p.down(mw)]
        vec = self.inverse@rhs if self.inverse is not None else _bicgstab(self.product,rhs,self.diagonal)
        residual = np.linalg.norm(self.product(vec)-rhs)/max(1e-30,np.linalg.norm(rhs))
        if not np.isfinite(residual) or residual>1e-8:
            raise RuntimeError(f"Radau relative residual exceeds tolerance: {residual:g}")
        return vec[:f.size],vec[f.size:],float(residual)


@lru_cache(maxsize=80)
def _system(g,c,dt):
    return _StageSystem(g,c,dt)


def _initial_projection(g):
    values = _bicgstab(lambda v:g.apply(g.m,v),g.load,g.m[g.diag])
    if np.linalg.norm(g.apply(g.m,values)-g.load)>1e-10*np.linalg.norm(g.load):
        raise RuntimeError("Initial projection failed its residual check")
    defect = 1-g.full(values)[g.vertices]
    return values, g.areas*_mass_norm(defect)


@dataclass
class Slab:
    names: tuple
    areas: np.ndarray
    nodal: np.ndarray
    gradients: np.ndarray
    space_eta2: np.ndarray
    time_eta2: np.ndarray
    initial_eta2: np.ndarray
    relative_residual: float


@dataclass
class Solution:
    slabs: list
    initial_error2: float
    residual_eta: float
    eta: float
    initial_value: float = 1.


def _indicators(g,c,dt,nodal,gradients):
    h = np.sqrt(g.areas)
    large = np.sqrt(c.areas[_inclusion(c,g).owner])
    flux = np.einsum('esd,ed->es',gradients[g.left]-gradients[g.right],g.normal)
    space = np.zeros(len(h))
    temporal = np.zeros(len(h))
    for t,w in zip(Q,W):
        pol = basis(t)
        diff = pol - np.array([0.,1.5*(1-t),1.5*t-.5])
        grad_diff = np.einsum('s,nsd->nd',diff,gradients)
        temporal += (dt*w)*g.areas*np.sum(grad_diff*grad_diff,axis=1)
        deriv = np.einsum('s,nsv->nv',basis(t,True)/dt,nodal)
        space += (dt*w)*g.areas**2*_mass_norm(1-deriv)
        jump = (dt*w)*g.length*(flux@pol)**2
        space += h*(np.bincount(g.left,jump,minlength=len(h))
                    +np.bincount(g.right,jump,minlength=len(h)))
    if c is not g:
        # Residual and jump are degree <=2 in time; their orthogonal endpoint
        # component has squared norm dt/9 times the squared value at the right.
        deriv = np.einsum('s,nsv->nv',basis(1.,True)/dt,nodal)
        space += dt/9*(large**2-h**2)*g.areas*_mass_norm(1-deriv)
        jump = dt/9*g.length*flux[:,-1]**2
        space += (large-h)*(np.bincount(g.left,jump,minlength=len(h))
                            +np.bincount(g.right,jump,minlength=len(h)))
    return space,temporal


def solve(path, *, initial_value=1.):
    """Return the full residual estimator, unresolved initial datum, and stages.

    Slab arrays follow names in the input mesh dictionary. nodal[T,j,i] is
    the value at vertex i (a,newest,b) at stage j (0,1/3,1). Gradients are
    physical. eta² = residual_eta² + ||u_0 - u_h(0)||²_{L²(Omega)}.
    """
    if not path or path[0][0][0] != 0:
        raise ValueError("The time partition must start at zero")
    meshes = [tuple(cells) for interval,cells in path]
    previous = None
    slabs = []
    for i,((a,b),_) in enumerate(path):
        if b<=a or (i and path[i-1][0][1]!=a):
            raise ValueError("Time intervals must form a consecutive partition")
        dt = float(b-a)
        g = _geometry(meshes[i])
        c = _geometry(_joint(meshes[i],meshes[min(i+1,len(path)-1)]))
        if previous is None:
            if initial_value == 0:
                incoming = np.zeros(g.size)
                initial = np.zeros(len(g.names))
            else:
                incoming,initial = _initial_projection(g)
                incoming = initial_value*incoming
                initial = initial_value**2*initial
        else:
            incoming = _inclusion(previous,g).up(outgoing)
            initial = np.zeros(len(g.names))
        system = _system(g,c,dt)
        middle,outgoing,residual = system.solve(incoming)
        values = np.stack([g.full(v) for v in (incoming,middle,system.p.up(outgoing))])
        nodal = values[:,g.vertices].transpose(1,0,2)
        gradients = nodal@g.grad_phi
        space,temporal = _indicators(g,c,dt,nodal,gradients)
        slabs.append(Slab(g.names,g.areas,nodal,gradients,space,temporal,initial,residual))
        previous = c
    error2 = float(slabs[0].initial_eta2.sum())
    eta2 = float(sum(s.space_eta2.sum()+s.time_eta2.sum() for s in slabs))
    return Solution(slabs,error2,np.sqrt(eta2),np.sqrt(eta2+error2),initial_value)
