"""Portable connectivity snapshots of accepted space--time meshes (no solution data)."""

import numpy as np


def write_snapshot(filename, path, level, eta):
    """Store every triangle on every slab, with shared spatial vertex coordinates.

    The experiment uses dyadic coordinates and times, represented exactly by
    float64 at the exported levels. Triangle ordering is kept deterministic.
    Slab i uses triangles[offsets[i]:offsets[i+1]] and times[i:i+2].
    """
    vertices = sorted({vertex for _, mesh in path for tri in mesh.values()
                       for vertex in (tri.a, tri.newest, tri.b)})
    index = {vertex: j for j, vertex in enumerate(vertices)}
    triangles, offsets = [], [0]
    for _, mesh in path:
        for name in sorted(mesh):
            tri = mesh[name]
            triangles.append([index[v] for v in (tri.a, tri.newest, tri.b)])
        offsets.append(len(triangles))
    times = [float(path[0][0][0])] + [float(interval[1]) for interval, _ in path]
    np.savez_compressed(filename, format_version=np.array(1),
                        vertices=np.asarray(vertices, dtype=float),
                        triangles=np.asarray(triangles, dtype=np.int32),
                        offsets=np.asarray(offsets, dtype=np.int64),
                        times=np.asarray(times), level=np.array(level), eta=np.array(eta))


def read_snapshot(filename):
    """Load a snapshot without pickle; reject inconsistent slab connectivity."""
    with np.load(filename, allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}
    if int(data['format_version']) != 1:
        raise ValueError('Unsupported mesh snapshot version.')
    vertices, triangles, offsets, times = (
        data[name] for name in ('vertices', 'triangles', 'offsets', 'times'))
    if (vertices.ndim != 2 or vertices.shape[1] != 2 or
            triangles.ndim != 2 or triangles.shape[1] != 3 or
            offsets.ndim != 1 or times.ndim != 1 or len(offsets) != len(times) or
            offsets[0] != 0 or offsets[-1] != len(triangles) or
            np.any(np.diff(offsets) <= 0) or np.any(np.diff(times) <= 0) or
            triangles.min() < 0 or triangles.max() >= len(vertices) or
            not np.all(np.isfinite(vertices)) or not np.all(np.isfinite(times))):
        raise ValueError('Inconsistent space--time mesh snapshot.')
    return data
