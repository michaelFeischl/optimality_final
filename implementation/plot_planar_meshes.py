"""Draw actual 2+1 dimensional prism meshes exported by the Radau experiment.

Only exterior prism faces and end caps are drawn; no interior mesh lines are
invented or decimated. The whole-mesh views use an explicitly labeled monotone
time transformation. Detail views give all triangles on four selected slabs.
"""

import argparse
from fractions import Fraction
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from planar_mesh_snapshot import read_snapshot


COLORS = LinearSegmentedColormap.from_list(
    'mesh_blue', ['#edf4f5', '#b3d6dc', '#65a7ba', '#287c9c', '#124465'])
INK = '#243e50'


def slab_geometry(data, i):
    triangles = data['triangles'][data['offsets'][i]:data['offsets'][i+1]]
    points = data['vertices'][triangles]
    twice_area = np.abs(np.cross(points[:, 1]-points[:, 0], points[:, 2]-points[:, 0]))
    levels = np.rint(-np.log2(twice_area)).astype(int)
    edges = np.sort(triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    unique, first, counts = np.unique(edges, axis=0, return_index=True, return_counts=True)
    boundary = counts == 1
    return points, levels, data['vertices'][unique[boundary]], levels[first[boundary]//3]


def at_height(points, height):
    return np.concatenate((points, np.full((*points.shape[:-1], 1), height)), axis=-1)


def draw_prisms(ax, data, slabs, heights, norm, cap_first=True):
    faces, values = [], []
    for k, i in enumerate(slabs):
        points, levels, edges, edge_levels = slab_geometry(data, i)
        lo, hi = heights[k:k+2]
        for edge, level in zip(edges, edge_levels):
            quad = np.array([edge[0], edge[1], edge[1], edge[0]])
            face = np.column_stack((quad, [lo, lo, hi, hi]))
            faces.append(face)
            values.append(level)
        if k == 0 and cap_first:
            faces.extend(at_height(points, lo))
            values.extend(levels)
        if k == len(slabs)-1:
            faces.extend(at_height(points, hi))
            values.extend(levels)
    collection = Poly3DCollection(
        faces, facecolors=COLORS(norm(values)), edgecolors=INK,
        linewidths=.32, antialiased=True, zsort='average')
    ax.add_collection3d(collection)


def style_axes(ax, *, detail=False):
    ax.set_proj_type('ortho')
    ax.view_init(elev=25 if not detail else 53, azim=-55)
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-1.08, 1.08)
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1])
    ax.set_xlabel('$x$', labelpad=-2)
    ax.set_ylabel('$y$', labelpad=-2)
    ax.tick_params(axis='both', labelsize=9, pad=0)
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor((1, 1, 1, 0))
        axis.line.set_color('#a0adb5')
        axis.line.set_linewidth(.6)
    if detail:
        ax.set_zlim(0, .26)
        ax.set_zticks([])
        ax.zaxis.line.set_color((1, 1, 1, 0))
        ax.set_box_aspect((1, 1, .16), zoom=1.13)
    else:
        ax.set_zlim(0, 1)
        ax.set_box_aspect((1, 1, 1.35), zoom=.99)


def time_label(t):
    if t == 0:
        return '0'
    if t == 1:
        return '1'
    f = Fraction(float(t)).limit_denominator(4**12)
    return str(f)


def colorbar(fig, norm, rect):
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap=COLORS),
                       cax=fig.add_axes(rect), orientation='horizontal',
                       ticks=range(int(norm.vmin), int(norm.vmax)+1, 2))
    bar.set_label(r'Spatial bisection level $g$  (triangle area $=2^{-g-1}$)',
                  fontsize=10, labelpad=5)
    bar.ax.tick_params(labelsize=9, length=3)
    bar.outline.set_linewidth(.5)


def save(fig, filename):
    fig.savefig(filename, bbox_inches='tight', pad_inches=.08)
    fig.savefig(filename.with_suffix('.png'), dpi=190, bbox_inches='tight', pad_inches=.08)
    plt.close(fig)
    print(filename)


def plot_meshes(snapshots, directory, slice_times=(0, 1/64, 1/16, .75)):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'text.color': INK, 'axes.labelcolor': INK,
                         'xtick.color': INK, 'ytick.color': INK,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    finest = snapshots[-1]
    all_levels = np.concatenate([slab_geometry(data, i)[1]
                                for data in snapshots for i in range(len(data['times'])-1)])
    norm = Normalize(all_levels.min(), all_levels.max())
    reference_dt = np.diff(finest['times']).min()
    # Identical coordinate transform on both panels, including t=0.
    transform = lambda t: np.log1p(t/reference_dt) / np.log1p(1/reference_dt)

    fig = plt.figure(figsize=(10.8, 6.3), facecolor='white')
    for j, data in enumerate(snapshots):
        ax = fig.add_axes([.015+.49*j, .17, .475, .74], projection='3d')
        draw_prisms(ax, data, list(range(len(data['times'])-1)), transform(data['times']), norm)
        style_axes(ax)
        ticks = [0, 1/64, 1/16, 1/4, 1]
        ax.set_zticks(transform(np.array(ticks)), labels=[time_label(t) for t in ticks])
        ax.set_zlabel('$t$ (stretched)', labelpad=5)
        count = len(data['triangles'])
        title = f"({chr(97+j)})  Accepted level {int(data['level'])}"
        fig.text(.26+.49*j, .965, title, ha='center', fontsize=12, weight='bold')
        fig.text(.26+.49*j, .93, f"{count:,} prisms · {len(data['times'])-1} time slabs",
                 ha='center', fontsize=10)
    colorbar(fig, norm, [.29, .085, .42, .018])
    fig.text(.5, -.045,
             r'Exterior faces and end caps; common display coordinate $z=\log(1+t/t_*)/\log(1+1/t_*)$'
             + f' with $t_*={time_label(reference_dt)}$.', ha='center', fontsize=9)
    save(fig, directory / 'constant_spacetime_meshes.pdf')

    # Pick first, early, intermediate and final slabs using physical time.
    selected = [min(np.searchsorted(finest['times'], float(t), side='right')-1,
                    len(finest['times'])-2) for t in slice_times]
    if len(set(selected)) != 4:
        raise ValueError('The detailed snapshot must resolve four distinct selected slabs.')
    fig = plt.figure(figsize=(10, 8.2), facecolor='white')
    for j, i in enumerate(selected):
        col, row = j % 2, j // 2
        left, bottom = .01+.5*col, .54-.41*row
        ax = fig.add_axes([left, bottom, .48, .29], projection='3d')
        draw_prisms(ax, finest, [i], [0, .18], norm)
        style_axes(ax, detail=True)
        a, b = finest['times'][i:i+2]
        triangles = finest['offsets'][i+1]-finest['offsets'][i]
        fig.text(left+.24, bottom+.335,
                 f"({chr(97+j)})  Slab {i+1}: $({time_label(a)},\,{time_label(b)}]$",
                 ha='center', fontsize=11, weight='bold')
        fig.text(left+.24, bottom+.307, f'{triangles:,} triangles', ha='center', fontsize=10)
    fig.text(.5, .98, f"Spatial meshes through time · accepted level {int(finest['level'])}",
             ha='center', fontsize=13, weight='bold')
    colorbar(fig, norm, [.28, .065, .44, .015])
    fig.text(.5, -.035, 'All triangles are shown. Slab thickness is enlarged to the same display height.',
             ha='center', fontsize=9)
    save(fig, directory / 'constant_mesh_slices.pdf')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshots', nargs=2, type=Path, help='Two accepted levels, coarser first.')
    parser.add_argument('--output-dir', type=Path, default=Path('output/planar'))
    parser.add_argument('--slice-times', nargs=4, type=Fraction,
                        default=(0, 1/64, 1/16, .75),
                        help='Four physical times in distinct slabs of the finer snapshot.')
    args = parser.parse_args()
    if not 0 <= min(args.slice_times) <= max(args.slice_times) <= 1:
        parser.error('Slice times must lie in [0, 1].')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_meshes([read_snapshot(p) for p in args.snapshots], args.output_dir, args.slice_times)


if __name__ == '__main__':
    main()
