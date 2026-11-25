"""Exact heat eigenmode used to check the L-shaped constant-data experiment."""

from functools import lru_cache
from math import exp, pi, sqrt

import numpy as np

from example_general_heat_search import RADAU, legendre
from planar_constant_radau import _triangle
from planar_radau import quadrature


EIGENVALUE = 2*pi*pi
INITIAL_MOMENT = 4/pi**2
STATIONARY = INITIAL_MOMENT/EIGENVALUE
_TO_LEGENDRE = np.linalg.inv(legendre(RADAU))


def exact_moment(t, *, initial_value=1.):
    """Integral of u(t,x,y)*sin(pi*x)*sin(pi*y) over the three-square L."""
    return STATIONARY+(initial_value*INITIAL_MOMENT-STATIONARY)*np.exp(-EIGENVALUE*t)


@lru_cache(maxsize=128)
def _weights(names, order):
    """Spatial integrals of the P1 nodal functions times the smooth eigenmode."""
    bary, quad_weights = quadrature(order,False)
    values = np.empty((len(names),3))
    for start in range(0,len(names),256):
        batch = names[start:start+256]
        points = np.array([(t.a,t.newest,t.b) for t in map(_triangle,batch)])
        xy = bary @ points
        psi = np.sin(pi*xy[...,0])*np.sin(pi*xy[...,1])
        areas = np.array([2.**(-name.count('.')-1) for name in batch])
        values[start:start+len(batch)] = areas[:,None]*((quad_weights*psi) @ bary)
    return values


@lru_cache(maxsize=128)
def _exp_coefficients(dt):
    """Shifted Legendre coefficients of exp(-lambda*dt*tau), to roundoff.

    The exact coefficient of P_l(2*tau-1) is
    (2l+1)*exp(-v)*(-1)^l*i_l(v), v=lambda*dt/2. Evaluate the modified
    spherical Bessel function i_l from the positive power series.
    """
    v = EIGENVALUE*dt/2
    prefactor = exp(-v)
    coeff = []
    first_term = 1.
    for ell in range(100):
        term = first_term
        total = term
        for k in range(1,100):
            term *= v*v/(2*k*(2*ell+2*k+1))
            total += term
            if term <= 1e-17*total:
                break
        value = (-1)**ell*(2*ell+1)*prefactor*total
        coeff.append(value)
        if ell>max(2,v) and abs(value)<1e-20:
            break
        first_term *= v/(2*ell+3)
    else:
        raise ArithmeticError("Exponential moment series failed to converge")
    return np.array(coeff)


def modal_error(path, solution, order=14):
    """L2 time norm of (u-U,sin(pi*x)sin(pi*y)), without normalization.

    The result measures a single observable. The transient is integrated via
    orthogonality of its exact shifted Legendre series on each physical slab.
    """
    if order < 2 or len(path)!=len(solution.slabs):
        raise ValueError("Invalid quadrature order or different path and solution sizes")
    transient = solution.initial_value*INITIAL_MOMENT-STATIONARY
    total = 0.
    for ((a,b),_), slab in zip(path,solution.slabs):
        dt = float(b-a)
        weights = _weights(slab.names,order)
        discrete = _TO_LEGENDRE @ np.einsum('esv,ev->s',slab.nodal,weights)
        difference = transient*exp(-EIGENVALUE*float(a))*_exp_coefficients(dt)
        difference[0] += STATIONARY
        difference[:3] -= discrete
        total += dt*np.sum(difference**2/(2*np.arange(len(difference))+1))
    return sqrt(total)
