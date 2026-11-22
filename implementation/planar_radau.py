"""One-slab P1-space, P2-time Radau solver for an L-shaped heat benchmark."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss

from example_conforming_triangles import Triangle
from example_general_heat_search import RADAU, basis


def lshape_roots():
    """Three unit squares with matched diagonal bisection edges; omit the SE square."""
    roots = []
    for x, y in [(-1., -1.), (-1., 0.), (0., 0.)]:
        sw, se = (x, y), (x+1, y)
        nw, ne = (x, y+1), (x+1, y+1)
        roots.extend((Triangle(sw, se, ne), Triangle(ne, nw, sw)))
    return tuple(roots)


def corner_data(x, y):
    """Return z, -Delta z and grad z for u(t,x,y)=t*z on the L-shaped domain."""
    theta = np.mod(np.arctan2(y, x), 2*np.pi)
    r = np.hypot(x, y)
    alpha = 2/3
    harmonic = r**alpha * np.sin(alpha*theta)
    derivative = alpha*r**(alpha-1)
    hx = derivative * np.sin((alpha-1)*theta)
    hy = derivative * np.cos((alpha-1)*theta)
    cutoff = (1-x*x)*(1-y*y)
    cx, cy = -2*x*(1-y*y), -2*y*(1-x*x)
    lap_cutoff = -2*(2-x*x-y*y)
    lap = lap_cutoff*harmonic + 2*(cx*hx + cy*hy)
    grad = np.stack((cutoff*hx + cx*harmonic, cutoff*hy + cy*harmonic), axis=-1)
    return cutoff*harmonic, -lap, grad


@lru_cache(maxsize=None)
def quadrature(order, corner):
    q, w = leggauss(order)
    q, w = (1+q)/2, w/2
    v = q[None, :]
    radius = (q**3 if corner else q)[:, None]
    radial_jac = (3*q**5 if corner else q)[:, None]
    shape = (order, order)
    bary = np.column_stack((np.broadcast_to(1-radius, shape).ravel(),
                            (radius*(1-v)).ravel(), (radius*v).ravel()))
    weights = (2*radial_jac*w[:, None]*w[None, :]).ravel()
    return bary, weights


def _local_data(points, areas, order):
    """Barycentric moments of z and -Delta z, integrated load oscillation and grad variance."""
    count = len(areas)
    moments = np.empty((count, 3, 2))
    load_norm2 = np.empty(count)
    load_osc2 = np.empty(count)
    mean_grad = np.empty((count, 2))
    variance_grad = np.empty(count)
    at_origin = np.all(points == 0., axis=-1)
    corner_vertex = np.where(at_origin.any(axis=1), np.argmax(at_origin, axis=1), -1)
    for anchor in (-1, 0, 1, 2):
        group = np.flatnonzero(corner_vertex == anchor)
        bary, weights = quadrature(max(18, order) if anchor >= 0 else order, anchor >= 0)
        if anchor >= 0:
            bary = np.roll(bary, anchor, axis=1)
        for start in range(0, len(group), 512):
            batch = group[start:start+512]
            xy = bary @ points[batch]
            z, g, grad = corner_data(xy[..., 0], xy[..., 1])
            load = np.stack((z, g), axis=-1)
            normalized = (bary.T * weights) @ load
            moments[batch] = areas[batch, None, None]*normalized
            affine = 12*(normalized - normalized.sum(axis=1, keepdims=True)/4)
            defect = load - bary @ affine
            e0, e1 = defect[..., 0], defect[..., 1]
            load_osc2[batch] = areas[batch]*((e0*e0+e0*e1+e1*e1/3) @ weights)
            load_norm2[batch] = areas[batch]*((z*z+z*g+g*g/3) @ weights)
            mean_grad[batch] = np.einsum('q,bqd->bd', weights, grad)
            variance_grad[batch] = np.einsum('q,bqd,bqd->b', weights,
                grad-mean_grad[batch, None, :], grad-mean_grad[batch, None, :])
    return moments, load_norm2, load_osc2, mean_grad, variance_grad


def _stage_solve(vertices, interior, stiffness, mass, moments):
    """Diagonalize the two Radau stages and solve one complex shifted stiffness system."""
    nvertices = len(interior)
    free = np.flatnonzero(interior)
    stages = np.zeros((3, nvertices))
    if len(free) == 0:
        return stages, 0.
    ident = np.cumsum(interior)-1
    local = ident[vertices]
    rows = np.broadcast_to(local[:, :, None], stiffness.shape)
    cols = np.broadcast_to(local[:, None, :], stiffness.shape)
    use = interior[vertices][:, :, None] & interior[vertices][:, None, :]
    n = len(free)
    nodekeys = rows[use]*n + cols[use]
    sorter = np.argsort(nodekeys)
    nodekeys = nodekeys[sorter]
    first = np.flatnonzero(np.r_[True, np.diff(nodekeys) != 0])
    keys = nodekeys[first]
    kvals = np.add.reduceat(stiffness[use][sorter], first)
    mvals = np.add.reduceat(mass[use][sorter], first)
    irow, column = keys // n, keys % n
    offsets = np.r_[0, np.flatnonzero(np.diff(irow))+1]
    load = np.array([np.bincount(vertices.ravel(), field.ravel(), minlength=nvertices)[free]
                     for field in (moments[..., 0], moments[..., 1])])
    rhs = load[0] + RADAU[1:, None]*load[1]
    values, vectors = np.linalg.eig(basis(RADAU[1:], True)[:, 1:])
    shift = values[0]
    b = (np.linalg.inv(vectors) @ rhs)[0]
    matrix = kvals + shift*mvals
    def product(v):
        return np.add.reduceat(matrix*v[column], offsets)
    # Complex symmetric CG with diagonal preconditioning. The imaginary mass
    # shift is small relative to Dirichlet stiffness on this domain.
    diagonal = matrix[irow == column]
    v = np.zeros(n, complex)
    r = b.copy()
    direction = r/diagonal
    rho = np.dot(r, direction)
    bnorm = np.linalg.norm(b)
    if bnorm == 0:
        return stages, 0.
    for _ in range(6*n+20):
        av = product(direction)
        step = rho/np.dot(direction, av)
        v += step*direction
        r -= step*av
        if np.linalg.norm(r) <= 5e-12*bnorm:
            break
        z = r/diagonal
        new_rho = np.dot(r, z)
        direction = z + (new_rho/rho)*direction
        rho = new_rho
    stages[1:, free] = 2*(vectors[:, 0, None]*v).real
    # Check the two original real variational equations after transforming back.
    u = stages[1:, free]
    du = basis(RADAU[1:], True)[:, 1:] @ u
    residual = np.stack([np.add.reduceat(kvals*ui[column]+mvals*di[column], offsets)
                         for ui, di in zip(u, du)]) - rhs
    relative = np.linalg.norm(residual)/np.linalg.norm(rhs)
    if not np.isfinite(relative) or relative > 1.e-8:
        raise RuntimeError(f"Radau linear solve failed residual test: {relative:g}")
    return stages, float(relative)


@dataclass
class PlanarSolution:
    """Elementwise squared contributions on the unit slab.

    energy_error2[T] is the integral of |grad_x(u-u_h)|² over (0,1)×T.
    gradients[T,j] is the spatial gradient at time j in (0,1/3,1).
    load_moments[T,i] = integral_T lambda_i*(z,-Delta z), in vertex order
    (triangle.a, triangle.newest, triangle.b).
    """

    areas: np.ndarray
    gradients: np.ndarray
    eta2: np.ndarray
    space_eta2: np.ndarray
    time_eta2: np.ndarray
    energy_error2: np.ndarray
    load_moments: np.ndarray
    load_norm2: np.ndarray
    load_osc2: np.ndarray
    relative_residual: float


def solve(triangles, order=6):
    """Solve the two right Radau equations with zero initial value, in input triangle order.

    The estimator uses h_T=area(T)**0.5 and each incident triangle's own
    weight for an interior jump. The source is z+t*(-Delta z). All time
    integrations of estimator and energy error are exact Gauss integrations.
    """
    points = np.array([(t.a, t.newest, t.b) for t in triangles], dtype=float)
    coords, vertices = np.unique(points.reshape(-1, 2), axis=0, return_inverse=True)
    vertices = vertices.reshape(-1, 3)
    signed2 = ((points[:, 1, 0]-points[:, 0, 0])*(points[:, 2, 1]-points[:, 0, 1]) -
               (points[:, 2, 0]-points[:, 0, 0])*(points[:, 1, 1]-points[:, 0, 1]))
    areas = np.abs(signed2)/2
    sides = np.roll(points, -2, axis=1) - np.roll(points, -1, axis=1)
    grad_phi = np.stack((-sides[..., 1], sides[..., 0]), axis=-1)/signed2[:, None, None]
    stiff = areas[:, None, None]*(grad_phi @ grad_phi.transpose(0, 2, 1))
    mass = areas[:, None, None]*(np.eye(3)+1)/12
    moments, load_norm2, osc, mean_grad, variance_grad = _local_data(points, areas, order)

    pairs = np.stack((np.roll(vertices, -1, axis=1), np.roll(vertices, -2, axis=1)), axis=-1)
    pairs.sort(axis=-1)
    edge_keys = (pairs[..., 0]*len(coords)+pairs[..., 1]).ravel()
    sorter = np.argsort(edge_keys)
    keys = edge_keys[sorter]
    first = np.flatnonzero(np.r_[True, np.diff(keys) != 0])
    counts = np.diff(np.r_[first, len(keys)])
    if np.any(counts > 2):
        raise ValueError("An edge belongs to more than two triangles.")
    boundary = sorter[first[counts == 1]]
    interior = np.ones(len(coords), bool)
    interior[pairs.reshape(-1, 2)[boundary].ravel()] = False
    stages, relative = _stage_solve(vertices, interior, stiff, mass, moments)
    nodal = stages[:, vertices].transpose(1, 0, 2)
    gradients = nodal @ grad_phi
    edge = first[counts == 2]
    left, right = sorter[edge]//3, sorter[edge+1]//3
    tangents = sides.reshape(-1, 2)[sorter[edge]]
    length = np.linalg.norm(tangents, axis=1)
    normal = np.column_stack((tangents[:, 1], -tangents[:, 0]))/length[:, None]
    flux = np.einsum('etd,ed->et', gradients[left]-gradients[right], normal)
    affine = 12*(moments-moments.sum(axis=1, keepdims=True)/4)/areas[:, None, None]
    h = np.sqrt(areas)
    space_eta2 = areas*osc
    time_eta2 = np.zeros(len(areas))
    energy_error2 = np.zeros(len(areas))
    tq, tw = leggauss(3)
    for t, weight in zip((1+tq)/2, tw/2):
        val = basis(t)
        grad = np.einsum('s,nsd->nd', val, gradients)
        diff = grad - ((1.5*(1-t))*gradients[:, 1] + (1.5*t-.5)*gradients[:, 2])
        time_eta2 += weight*areas*(diff*diff).sum(axis=1)
        err = t*mean_grad-grad
        energy_error2 += weight*areas*(t*t*variance_grad+(err*err).sum(axis=1))
        load_error = affine[..., 0]+t*affine[..., 1]-np.einsum('s,nsv->nv', basis(t, True), nodal)
        norm2 = ((load_error**2).sum(axis=1)+load_error.sum(axis=1)**2)/12
        space_eta2 += weight*areas**2*norm2
        jump = weight*length*(flux@val)**2
        space_eta2 += h*(np.bincount(left, jump, minlength=len(areas))+
                         np.bincount(right, jump, minlength=len(areas)))
    return PlanarSolution(areas, gradients, space_eta2+time_eta2, space_eta2, time_eta2,
                          energy_error2, moments, load_norm2, osc, relative)
