"""Compare accepted adaptive meshes with attainable uniform products on the L-shape."""

import argparse
import csv
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np


@dataclass
class Run:
    prisms: int
    slabs: int
    triangles: int
    spatial_meshes: int
    min_dt: float
    max_dt: float
    eta: float
    space_eta: float
    time_eta: float
    initial_error: float


def read_results(filename):
    by_method = {'adaptive': [], 'uniform': []}
    with filename.open(newline='') as stream:
        for row in csv.DictReader(stream):
            run = Run(int(row['prisms']), int(row['slabs']), int(row['first_triangles']),
                      int(row['spatial_meshes']), float(row['min_dt']), float(row['max_dt']),
                      float(row['eta']), float(row['space_eta']), float(row['time_eta']),
                      float(row['initial_error']))
            components = (run.space_eta, run.time_eta, run.initial_error)
            if run.eta <= 0 or not np.isclose(run.eta, np.linalg.norm(components), rtol=1e-10):
                raise ValueError(f'Inconsistent estimator at {run.prisms} prisms')
            by_method[row['method']].append(run)
    if not all(by_method.values()):
        raise ValueError('The results must include both adaptive and uniform meshes.')
    return by_method['adaptive'], by_method['uniform']


def uniform_envelope(uniform):
    """Return all attained budgets and the best product affordable at each one."""
    best_at_size = {}
    for run in uniform:
        previous = best_at_size.get(run.prisms)
        if previous is None or run.eta < previous.eta:
            best_at_size[run.prisms] = run
    best = None
    winners = []
    sizes = np.array(sorted(best_at_size))
    for n in sizes:
        candidate = best_at_size[n]
        if best is None or candidate.eta < best.eta:
            best = candidate
        winners.append(best)
    return sizes, winners


def compare(adaptive, uniform, fit_min, tolerance):
    sizes, winners = uniform_envelope(uniform)
    eta_uniform = np.array([run.eta for run in winners])
    print('Uniform envelope E(N) = min of augmented eta over all recorded uniform products with #Q <= N.')
    print('N adaptive    eta adaptive    E(N)    winning #Q   next budget   E(next)   first uniform #Q meeting adaptive eta')
    fits = []
    for run in adaptive:
        n = run.prisms
        if n < sizes[0] or n > sizes[-1]:
            continue
        lower = np.searchsorted(sizes, n, side='right') - 1
        upper = np.searchsorted(sizes, n)
        win = winners[lower]
        # The ceiling budget equals N when the adaptive size is itself a uniform size.
        attaining = np.flatnonzero(eta_uniform <= run.eta * (1 + 1e-12))
        first = str(winners[attaining[0]].prisms) if attaining.size else 'outside run'
        print(f'{n:10d}    {run.eta:12.6f} {win.eta:8.5f} {win.prisms:10d}'
              f'   {sizes[upper]:11d} {eta_uniform[upper]:9.5f}   {first}')
        if n >= fit_min and run.spatial_meshes > 1 and run.min_dt < run.max_dt:
            fits.append((n, run.eta, win.eta))
    costs = [min((r.prisms for r in records if r.eta <= tolerance), default=None)
             for records in (adaptive, uniform)]
    if all(c is not None for c in costs):
        print(f'At eta <= {tolerance:g}, the minimum recorded counts are {costs[0]} adaptive '
              f'and {costs[1]} uniform prisms (ratio {costs[1]/costs[0]:.3f}).')
    uniform_fit = None
    if len(fits) >= 2:
        n, adaptive_eta, uniform_eta = np.array(fits).T
        print('Least-squares fits log eta = a - s log N at identical accepted adaptive budgets')
        print('with a nonuniform time grid and changing spatial meshes at N = ' + ', '.join(str(int(x)) for x in n))
        for method, values in [('adaptive', adaptive_eta), ('uniform envelope', uniform_eta)]:
            slope, intercept = np.polyfit(np.log(n), np.log(values), 1)
            total = np.sum((np.log(values) - np.log(values).mean())**2)
            defect = np.sum((np.log(values) - intercept - slope*np.log(n))**2)
            r2 = 1 - defect/total if total else float('nan')
            print(f'  {method:17s} s = {-slope:.5f}, R² = {r2:.5f}')
            if method == 'uniform envelope':
                uniform_fit = (np.array([n.min(), n.max()]), slope, intercept)
    return sizes, eta_uniform, uniform_fit


def read_profile(filename, final):
    with filename.open(newline='') as stream:
        slabs = [(Fraction(row['a']), Fraction(row['b']), int(row['triangles']))
                 for row in csv.DictReader(stream)]
    if (len(slabs) != final.slabs or sum(n for _, _, n in slabs) != final.prisms
            or slabs[0][0] != 0 or slabs[-1][1] != 1):
        raise ValueError('The slab profile does not match the final accepted mesh.')
    if any(a >= b or n <= 0 for a,b,n in slabs) or any(x[1] != y[0] for x,y in zip(slabs,slabs[1:])):
        raise ValueError('The slab profile must cover (0,1] consecutively.')
    return slabs


def plot(adaptive, sizes, envelope, uniform_fit, profile, destination, reference_rate=Fraction(1, 4)):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    blue, ochre, slate = '#195983', '#af5323', '#56666e'
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.7, 3.5), constrained_layout=True)
    left.step(sizes, envelope, where='post', label='Best uniform product', color=ochre, lw=1.6)
    if uniform_fit is not None:
        budgets, slope, intercept = uniform_fit
        left.plot(budgets, np.exp(intercept + slope*np.log(budgets)), '--',
                  color=slate, lw=1.2, label=fr'Uniform fit, $N^{{{slope:.3f}}}$')
    counts = [r.prisms for r in adaptive]
    errors = [r.eta for r in adaptive]
    left.plot(counts, errors, 'o-', color=blue, mfc='white', ms=4,
              lw=1.4, label='Adaptive')
    if min(counts) < max(counts):
        # Anchor the guide just below the adaptive point nearest its start.
        guide_counts = min(counts) * (max(counts) / min(counts))**np.array([.34, .92])
        anchor = np.argmin(np.abs(np.log(counts / guide_counts[0])))
        guide_errors = .93 * errors[anchor] * (guide_counts / counts[anchor])**(-float(reference_rate))
        left.plot(guide_counts, guide_errors, ':', color='#42474b', lw=1.3)
        left.annotate(fr'$N^{{-{reference_rate}}}$',
                      xy=(np.sqrt(np.prod(guide_counts)), np.sqrt(np.prod(guide_errors))),
                      xytext=(0, -16), textcoords='offset points', ha='center', va='top',
                      color='#42474b', fontsize=9)
    left.set(xscale='log', yscale='log', xlabel=r'Space–time prisms $N$',
             ylabel=r'Augmented estimator $\eta_{\mathrm{aug}}$')
    left.legend(frameon=False, fontsize=8)
    if profile:
        edges = [float(profile[0][0])] + [float(b) for _,b,_ in profile]
        triangles = np.array([n for _,_,n in profile])
        right.stairs(triangles, edges, baseline=None, color=blue, linewidth=1.7)
        right.plot(edges, np.zeros(len(edges)), '|', color=slate, ms=6,
                   transform=right.get_xaxis_transform(), clip_on=False)
        # Linear on the first step, logarithmic beyond it, retaining t=0.
        first_width = min(np.diff(edges))
        right.set_xscale('symlog', linthresh=first_width, linscale=.4)
        # Keep the origin legible beside the first logarithmic tick.
        first_decade = int(np.ceil(np.log10(4*first_width)))
        right.set_xticks([0., *(10.**power for power in range(first_decade, 1))])
        right.set(xlim=(0,1), xlabel=r'Time $t$', ylabel=r'Spatial triangles on slab $I$')
        right.set_title(f'Final adaptive mesh · {len(profile)} slabs', loc='left', fontsize=10)
        if max(triangles) >= 10*min(triangles):
            right.set_yscale('log')
    else:
        for field, label, marker, color in [('space_eta', 'Spatial residual', 'o', blue),
                                            ('time_eta', 'Temporal defect', 's', ochre),
                                            ('initial_error', 'Initial mismatch', '^', slate)]:
            right.plot(counts, [getattr(r,field) for r in adaptive], marker+'-', color=color,
                       mfc='white', lw=1.2, ms=4, label=label)
        right.set(xscale='log', yscale='log', xlabel=r'Space–time prisms $N$',
                  ylabel='Adaptive estimator components')
        right.legend(frameon=False, fontsize=8)
    for axis in (left, right):
        axis.grid(which='major', color='#d9dde0', linewidth=.6)
        axis.set_axisbelow(True)
    fig.savefig(destination, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    parser.add_argument('figure', type=Path)
    parser.add_argument('--profile', type=Path, help='Final accepted slab profile with a,b,triangles')
    parser.add_argument('--fit-min', type=int, default=600, help='Minimum matched budget for slope estimates')
    parser.add_argument('--tolerance', type=float, default=1., help='Common estimator target for the cost comparison')
    parser.add_argument('--reference-rate', type=Fraction, default=Fraction(1, 4),
                        help='Positive exponent s for the N^(-s) guide (default: 1/4).')
    args = parser.parse_args()
    if args.reference_rate <= 0:
        parser.error('The reference rate must be positive.')
    adaptive, uniform = read_results(args.csv)
    sizes, envelope, uniform_fit = compare(adaptive, uniform, args.fit_min, args.tolerance)
    profile = read_profile(args.profile, adaptive[-1]) if args.profile else None
    plot(adaptive, sizes, envelope, uniform_fit, profile, args.figure, args.reference_rate)


if __name__ == '__main__':
    main()
