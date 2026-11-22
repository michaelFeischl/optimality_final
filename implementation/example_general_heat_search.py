"""Mixed space-time conforming coarsening for the heat equation on (0,1).

Run with python3 -B implementation/example_general_heat_search.py.
The comparator uses every uniform product grid in the same finite hierarchy
whose prism count does not exceed the realized adaptive count. Both estimators
are recomputed at their own continuous P2-in-time, P1-in-space Radau solutions.
Input loads are continuous piecewise bilinear arrays on a uniform reference
grid. All integrals for these inputs use polynomial-exact quadrature.
Spatial choices are charged their actual number of core elements at dyadic
checkpoints (and terminal meshes). The program implements the budget search
with recomputed acceptance, using the gradient-only slab and interface costs.
"""

from functools import lru_cache
from math import sqrt

import numpy as np
from numpy.polynomial.legendre import leggauss

from heat_general_search import best_path


RADAU = np.array([0.0, 1/3, 1.0])


def basis(x, derivative=False):
    """Quadratic Lagrange basis on the incoming and two right Radau nodes."""
    x = np.asarray(x)
    if derivative:
        return np.stack((6*x-4, 4.5-9*x, 3*x-0.5), axis=-1)
    return np.stack((3*x*x-4*x+1, 4.5*x*(1-x), 1.5*x*x-0.5*x), axis=-1)


def legendre(x):
    y = 2*x-1
    return np.column_stack((np.ones_like(y), y, (3*y*y-1)/2))


def fine_cells(count, n):
    return tuple(range(0, n+1, n//count))


class HeatProblem:
    """Nodal load samples and initial value on the unit space-time square."""

    def __init__(self, load, initial, root_cells=1):
        self.load = np.asarray(load, dtype=float)
        self.nt, self.nx = np.array(self.load.shape)-1
        self.initial = np.asarray(initial, dtype=float)
        if (len(self.initial) != self.nx+1 or self.initial[0] or self.initial[-1]
                or self.nx < 2 or self.nx & (self.nx-1) or self.nt < 1):
            raise ValueError("Use a dyadic spatial grid and zero Dirichlet values.")
        count = self.nt
        while count > 1 and count % 4 == 0:
            count //= 4
        if count != 1:
            raise ValueError("The number of fine time steps must be a power of four.")
        n = self.nx
        h = 1/n
        self.mass = h/6 * (np.diag([2]+[4]*(n-1)+[2])
                            + np.diag(np.ones(n), 1) + np.diag(np.ones(n), -1))
        self.stiff = (np.diag([1]+[2]*(n-1)+[1])
                      - np.diag(np.ones(n), 1) - np.diag(np.ones(n), -1))/h
        points, weights = leggauss(3)
        self.points = (points+1)/2
        self.weights = weights/2
        # Exact continuous H^-1 Gram on nodal loads via the centered primitive.
        eyes = np.eye(n+1)
        at_left = np.vstack((np.zeros(n+1), np.cumsum(h*(eyes[:-1]+eyes[1:])/2, axis=0)))[:-1]
        prim = np.vstack([at_left+h*(x*eyes[:-1]+x*x*(eyes[1:]-eyes[:-1])/2)
                          for x in self.points])
        measure = np.repeat(h*self.weights, n)
        prim -= measure @ prim
        self.dual = prim.T @ (measure[:, None]*prim)
        if (not isinstance(root_cells,int) or root_cells < 1 or
                root_cells > n or root_cells & (root_cells-1)):
            raise ValueError("Initial spatial cell count must be a power of two within the fine grid.")
        self.root_cells = root_cells
        while self.root_cells < n:
            nodes = fine_cells(self.root_cells,n)
            if np.array_equal(self.initial,np.interp(range(n+1),nodes,self.initial[list(nodes)])):
                break
            self.root_cells *= 2

    @lru_cache(maxsize=None)
    def injection(self, nodes):
        coarse = np.eye(len(nodes))[:, 1:-1]
        return np.column_stack([np.interp(np.arange(self.nx+1), nodes, col)
                                for col in coarse.T]) if coarse.shape[1] else np.empty((self.nx+1,0))

    @lru_cache(maxsize=None)
    def samples(self, interval):
        a, b = interval
        nt = self.nt
        s = (b-a)/nt
        local = ((np.arange(a,b)[:,None]-a+self.points)/(b-a)).ravel()
        wt = np.tile(self.weights/nt, b-a)
        f = ((1-self.points[None,:,None])*self.load[a:b,None,:]
             + self.points[None,:,None]*self.load[a+1:b+1,None,:]).reshape(-1,self.nx+1)
        poly = (legendre(local).T @ (wt[:,None]*f)) * (np.array([1,3,5])/s)[:,None]
        slopes = nt*np.diff(self.load[a:b+1], axis=0)
        slopes -= slopes.mean(axis=0)
        osc = s*s*np.sum((slopes @ self.dual)*slopes)/nt
        return local, wt, f, poly, max(0.,osc)

    @lru_cache(maxsize=None)
    def slab_matrix(self, length, nodes, reduced):
        spaces = [self.injection(nodes), self.injection(reduced)]
        deriv = basis(RADAU[1:], derivative=True)
        blocks = [[deriv[j,k+1]*(test.T @ self.mass @ trial)
                   + (length/self.nt)*(test.T @ self.stiff @ trial) * (j == k)
                   for k,trial in enumerate(spaces)] for j,test in enumerate(spaces)]
        return np.block(blocks), spaces

    def solve(self, path):
        incoming = self.initial
        values = []
        for i,(interval, nodes) in enumerate(path):
            a,b = interval
            following = path[min(i+1,len(path)-1)][1]
            reduced = tuple(sorted(set(nodes).intersection(following)))
            matrix, spaces = self.slab_matrix(b-a, nodes, reduced)
            s = (b-a)/self.nt
            load_nodes = legendre(RADAU[1:]) @ self.samples(interval)[3]
            deriv = basis(RADAU[1:], derivative=True)
            rhs = np.concatenate([space.T @ self.mass @ (s*load_nodes[j]-deriv[j,0]*incoming)
                                  for j,space in enumerate(spaces)])
            coeff = np.linalg.solve(matrix,rhs) if rhs.size else rhs
            middle, outgoing = np.split(coeff,[spaces[0].shape[1]])
            stage = np.array([incoming,spaces[0] @ middle, spaces[1] @ outgoing])
            values.append(stage)
            incoming = stage[-1]
        return values

    def estimator(self, path):
        """The residual estimator including the reduced-endpoint excess weights."""
        return sqrt(sum(self.indicators(path).values()))

    def indicators(self, path, stages=None):
        parts = {}
        if stages is None:
            stages = self.solve(path)
        for i,((interval,nodes),stage) in enumerate(zip(path,stages)):
            t, wt, f, fpoly, osc = self.samples(interval)
            s = (interval[1]-interval[0])/self.nt
            reduced = tuple(sorted(set(nodes).intersection(path[min(i+1,len(path)-1)][1])))
            val = basis(t) @ stage
            dt = basis(t,True) @ stage/s
            right_dt = basis(1.,True) @ stage/s
            residual = f-dt
            high_f = f-legendre(t) @ fpoly
            end_r = fpoly.sum(axis=0)-right_dt
            radau = (1.5*(1-t))[:,None]*stage[1]+(1.5*t-0.5)[:,None]*stage[2]
            parts[i,None] = osc + self.nx*np.sum(wt[:,None]*np.diff(val-radau,axis=1)**2)
            sizes = np.diff(nodes)/self.nx
            large = np.diff(reduced)[np.searchsorted(reduced,nodes[:-1],side='right')-1]/self.nx
            slope = np.diff(val[:,nodes],axis=1)/sizes
            end_slope = np.diff(stage[-1,list(nodes)])/sizes
            for j,(a,b) in enumerate(zip(nodes,nodes[1:])):
                h, H = sizes[j],large[j]
                low = np.dot(wt,self.cell_mass(residual,a,b))
                high = np.dot(wt,self.cell_mass(high_f,a,b))+s/9*self.cell_mass(end_r,a,b)
                value = h*h*low+(H*H-h*h)*high
                for neighbor in (j-1,j+1):
                    if 0 <= neighbor < len(sizes):
                        jump = slope[:,j]-slope[:,neighbor]
                        value += h*np.dot(wt,jump*jump)+(H-h)*s/9*(end_slope[j]-end_slope[neighbor])**2
                parts[i,j] = value
        return parts

    def fine_samples(self, path, stages=None):
        fine_values = []
        if stages is None:
            stages = self.solve(path)
        for ((a,b),_), values in zip(path,stages):
            for j in range(a,b):
                fine_values.append(basis((j-a+RADAU)/(b-a)) @ values)
        return fine_values

    def cell_mass(self, values, a, b):
        left = values[...,a:b]
        right = values[...,a+1:b+1]
        return np.sum(left*left+left*right+right*right,axis=-1)/(3*self.nx)


class CoarseningSearch:
    def __init__(self, problem, fine_values, grading=4, reverse_cfl=1):
        self.p = problem
        self.grading = grading
        self.reverse_cfl = reverse_cfl
        fine_values = np.array(fine_values)
        expected = (problem.nt,3,problem.nx+1)
        if fine_values.shape != expected:
            raise ValueError(f"Expected fine Radau values with shape {expected}")
        self.val = np.einsum('qs,tsn->tqn',basis(problem.points),fine_values)
        self.meshes = {}
        # These moments and local errors belong to one fine Galerkin solution.
        self.interval_data = lru_cache(maxsize=None)(self.interval_data)
        self.weight = lru_cache(maxsize=None)(self.weight)

    def interval_data(self, interval):
        a,b = interval
        p = self.p
        t, wt, _, _, osc = p.samples(interval)
        s = (b-a)/p.nt
        fine = self.val[a:b].reshape(-1,p.nx+1)
        moments = legendre(t)
        coefficients = (moments.T @ (wt[:,None]*fine))*(np.array([1,3,5])/s)[:,None]
        projected = moments[:,:2] @ coefficients[:2]
        gradient_defect = np.diff(fine-projected,axis=1)
        error = p.nx*np.sum(wt[:,None]*gradient_defect**2)
        endpoints = legendre(np.array([0.,1.])) @ coefficients
        return float(error+osc), endpoints

    def penalty(self, left, right):
        p = self.p
        s = (right[1]-right[0])/p.nt
        if left is None:
            incoming = p.initial
        else:
            s = min(s,(left[1]-left[0])/p.nt)
            incoming = self.interval_data(left)[1][1]
        delta = incoming-self.interval_data(right)[1][0]
        return float(s*p.nx*np.sum(np.diff(delta)**2))

    def weight(self, interval, a, b):
        p = self.p
        if b-a == 1:
            return 0.
        left,right = interval
        s = self.val[left:right].reshape(-1,p.nx+1)
        _, wt, f, _, _ = p.samples(interval)
        gradients = p.nx*np.diff(s[:,a:b+1],axis=1)
        err = np.sum((gradients-gradients.mean(axis=1,keepdims=True))**2,axis=1)/p.nx
        # L2 projection onto affine polynomials by their first two Legendre moments.
        x = np.arange(b-a+1)/(b-a)
        z = 2*x-1
        nodal = f[:,a:b+1]
        mean = (nodal[:,:-1]+nodal[:,1:]).sum(axis=1)/(2*(b-a))
        moment = ((2*z[:-1]+z[1:])*nodal[:,:-1]+(z[:-1]+2*z[1:])*nodal[:,1:]).sum(axis=1)/(6*(b-a))
        osc = nodal-mean[:,None]-3*moment[:,None]*z
        return float(wt @ (err+((b-a)/p.nx)**2*p.cell_mass(osc,0,b-a)))

    def spatial_menu(self, interval, budget):
        p = self.p
        s = (interval[1]-interval[0])/p.nt
        count = p.root_cells
        while self.grading/count**2 > self.reverse_cfl*s:
            count *= 2
        if count > min(p.nx,budget):
            return []
        nodes = list(fine_cells(count,p.nx))
        nu = {a:0. for a in nodes[:-1]}
        menu = []
        while True:
            errors = np.array([self.weight(interval,a,b) for a,b in zip(nodes,nodes[1:])])
            total = float(errors.sum())
            cells = len(nodes)-1
            if not cells & (cells-1) or cells == budget or total == 0:
                self.meshes[interval,cells] = tuple(nodes)
                menu.append((cells,self.interval_data(interval)[0]+total))
            if cells >= budget or total == 0:
                break
            # A marked leaf may first require a coarser neighbor to split.
            priority = [(1/(nu[a]+1/e) if e > 0 else 0.) for a,e in zip(nodes,errors)]
            j = int(np.argmax(priority))
            nu[nodes[j]] += 1/errors[j]
            while True:
                length = nodes[j+1]-nodes[j]
                if j and nodes[j]-nodes[j-1] > length:
                    j -= 1
                elif j+2 < len(nodes) and nodes[j+2]-nodes[j+1] > length:
                    j += 1
                else:
                    break
            mid = (nodes[j]+nodes[j+1])//2
            nu[mid] = nu[nodes[j]]
            nodes.insert(j+1,mid)
        return menu

    def search(self, budget):
        p = self.p
        catalog = {}
        length = p.nt
        while length:
            for a in range(0,p.nt,length):
                interval = (a,a+length)
                menu = self.spatial_menu(interval,budget)
                if menu:
                    catalog[interval] = menu
            length //= 4
        result = best_path(catalog,budget,self.grading,start=0,end=p.nt,
                           interface_cost=self.penalty,initial_cost=lambda i:self.penalty(None,i))
        if result is None:
            raise ValueError("Budget is too small for any candidate.")
        raw = [self.meshes[i,b] for i,b in result.choices]
        path = []
        for j,(interval,b) in enumerate(result.choices):
            nodes = sorted(set().union(*raw[max(0,j-1):j+2]))
            path.append((interval,tuple(nodes)))
        for j,(interval,nodes) in enumerate(path):
            reduced = sorted(set(nodes).intersection(path[min(len(path)-1,j+1)][1]))
            s = (interval[1]-interval[0])/p.nt
            assert (max(np.diff(reduced))/p.nx)**2 <= self.reverse_cfl*s
        return path,sqrt(result.score)


def graded_space(points):
    nodes = sorted(set(points))
    while True:
        sizes = np.diff(nodes)
        violations = np.flatnonzero((sizes[1:] > 2*sizes[:-1]) | (sizes[:-1] > 2*sizes[1:]))
        if not violations.size:
            return tuple(nodes)
        j = int(violations[0])
        if sizes[j+1] > sizes[j]:
            j += 1
        nodes.insert(j+1,(nodes[j]+nodes[j+1])//2)


def doerfler_refinement(problem, path, parts, theta, grading, reverse_cfl):
    """Bulk marking in the sum of the squared temporal and spatial indicators."""
    marked, mass = [], 0.
    target = theta*sum(parts.values())
    for key in sorted(parts,key=parts.get,reverse=True):
        marked.append(key)
        mass += parts[key]
        if mass >= target:
            break
    spaces = [set(nodes) for _,nodes in path]
    times = set()
    for i,j in marked:
        interval, nodes = path[i]
        if j is None:
            if interval[1]-interval[0] < 4:
                raise ValueError("Fine input time grid exhausted before block reduction")
            times.add(i)
            continue
        a,b = nodes[j:j+2]
        if b-a < 2:
            raise ValueError("Fine input spatial grid exhausted before block reduction")
        spaces[i].add((a+b)//2)
        successor = min(i+1,len(path)-1)
        reduced = sorted(set(nodes).intersection(path[successor][1]))
        cut = np.searchsorted(reduced,a,side='right')-1
        midpoint = (reduced[cut]+reduced[cut+1])//2
        spaces[i].add(midpoint)
        spaces[successor].add(midpoint)
    # Closure for one-sided time grading, replicated spatial cells, and reverse CFL.
    proposed = []
    for i,((a,b),_) in enumerate(path):
        count = 4 if i in times else 1
        stride = (b-a)//count
        proposed.extend([((j,j+stride),spaces[i].copy()) for j in range(a,b,stride)])
    i = 1
    while i < len(proposed):
        left,_ = proposed[i-1]
        (a,b),nodes = proposed[i]
        if b-a > grading*(left[1]-left[0]):
            stride = (b-a)//4
            proposed[i:i+1] = [((j,j+stride),nodes.copy()) for j in range(a,b,stride)]
        else:
            i += 1
    for i,((a,b),nodes) in enumerate(proposed):
        count = 1
        while 1/count**2 > reverse_cfl*(b-a)/problem.nt:
            count *= 2
        if count > problem.nx:
            raise ValueError("The reference spatial grid cannot realize reverse CFL")
        floor = fine_cells(count,problem.nx)
        nodes.update(floor)
        proposed[min(i+1,len(proposed)-1)][1].update(floor)
    return [(interval,graded_space(nodes)) for interval,nodes in proposed]


def adaptive_phase(problem, path, *, theta=0.5, reduction=0.02, acceptance=0.2):
    """One reduction and coarsening phase, with genuine residual acceptance."""
    grading, reverse_cfl = 4., 1.
    fine = path
    history = []
    while True:
        stages = problem.solve(fine)
        parts = problem.indicators(fine,stages=stages)
        eta = sqrt(sum(parts.values()))
        history.append((sum(len(nodes)-1 for _,nodes in fine),eta))
        old_eta = history[0][1]
        if not old_eta:
            return path,history,[],path
        if eta <= reduction*old_eta:
            break
        fine = doerfler_refinement(problem,fine,parts,theta,grading,reverse_cfl)
    search = CoarseningSearch(problem,problem.fine_samples(fine,stages=stages),grading,reverse_cfl)
    budget = max(2,problem.root_cells)
    trials = []
    while True:
        candidate, _ = search.search(budget)
        eta = problem.estimator(candidate)
        trials.append((budget,sum(len(n)-1 for _,n in candidate),eta))
        if eta <= acceptance*old_eta:
            return candidate,history,trials,fine
        if budget >= problem.nt*problem.nx:
            raise ValueError("The finite search family missed the requested tolerance")
        budget = min(2*budget,problem.nt*problem.nx)


def uniform_paths(p, budget, reverse_cfl):
    steps = 1
    while steps <= p.nt:
        nx = 1
        while nx <= p.nx and steps*nx <= budget:
            nodes = fine_cells(nx,p.nx)
            if nx >= p.root_cells and 1/nx**2 <= reverse_cfl/steps:
                yield [((a,a+p.nt//steps),nodes) for a in range(0,p.nt,p.nt//steps)]
            nx *= 2
        steps *= 4


def example_problem(nx=64, nt=64):
    t,x = np.arange(nt+1)[:,None]/nt,np.arange(nx+1)[None,:]/nx
    # Two localized pulses with different onset times and spatial locations.
    load = (35*np.maximum(1-8*np.abs(t-1/8),0)*np.maximum(1-8*np.abs(x-1/4),0)
            + 12*np.maximum(1-16*np.abs(t-5/8),0)*np.maximum(1-8*np.abs(x-3/4),0))
    return HeatProblem(load,np.zeros(nx+1),root_cells=2)


def main():
    p = example_problem()
    nx, nt = p.nx, p.nt
    fine = [((j,j+1),fine_cells(nx,nx)) for j in range(nt)]
    search = CoarseningSearch(p,p.solve(fine))
    print("budget  slabs  adaptive_prisms  uniform_prisms  path_score^1/2  adaptive_eta  uniform_eta")
    for budget in (24,48,96,160):
        path, score = search.search(budget)
        prisms = sum(len(nodes)-1 for _,nodes in path)
        uniform_eta, uniform_prisms = min((p.estimator(grid),len(grid)*(len(grid[0][1])-1))
                                         for grid in uniform_paths(p,prisms,search.reverse_cfl))
        print(f"{budget:6d} {len(path):6d} {prisms:16d} {uniform_prisms:15d}"
              f" {score:15.6g} {p.estimator(path):13.6g} {uniform_eta:12.6g}")

    initial = [((0,nt),fine_cells(2,nx))]
    accepted, history, trials, _ = adaptive_phase(p,initial)
    print("Nested Dörfler steps (prisms, estimator):",
          [(n,round(eta,6)) for n,eta in history])
    print("Binev search trials (budget, realized prisms, estimator):",
          [(b,n,round(eta,6)) for b,n,eta in trials])
    print("Accepted spatial element counts by slab:",[len(nodes)-1 for _,nodes in accepted])


if __name__ == "__main__":
    main()
