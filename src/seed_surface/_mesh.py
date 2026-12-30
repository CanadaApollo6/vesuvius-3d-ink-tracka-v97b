"""Common triangle filters for expansion and independent reference checks."""

import numpy as np


def present(xyz):
    return (xyz >= 0).all(axis=2) & np.isfinite(xyz).all(axis=2) & (xyz > 0).any(axis=2)


def quads(shape):
    j = np.arange(np.prod(shape)).reshape(shape)[:-1, :-1].ravel()
    return np.column_stack([j, j + 1, j + shape[1], j + shape[1] + 1])


def triangles(grid, step):
    if grid is None:
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64), np.empty(0)
    good = present(grid)
    xyz = np.ascontiguousarray(grid.reshape(-1, 3), dtype="d")
    q = quads(good.shape)
    faces = np.vstack((q[:, [0, 1, 2]], q[:, [1, 3, 2]]))
    faces = faces[good.ravel()[faces].all(axis=1)]
    a, b, c = xyz[faces.T]
    sides = np.maximum.reduce([np.linalg.norm(v, axis=1) for v in (b - a, c - b, a - c)])
    double = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    keep = (sides < 2.5 * step) & (double > 0.18 * step**2) & (double < 3.1 * step**2)
    faces = np.ascontiguousarray(faces[keep], dtype=np.int64)
    return xyz, faces, double[keep] / 2


def references(surfaces):
    result = []
    for mesh, step in surfaces:
        xyz, faces, _ = triangles(mesh, step)
        if not len(faces):
            raise ValueError("No valid triangles in reference")
        result.append((xyz, faces))
    if not result:
        raise ValueError("Need at least one reference")
    return result


def distances(grid, ref):
    # Keep the whole rectangular grid as the denominator, even across tears.
    try:
        import igl
    except ImportError as err:
        raise RuntimeError("Install libigl for point-to-triangle distances") from err
    valid = present(grid)
    result = np.full(valid.shape, np.inf)
    if valid.any():
        q = np.ascontiguousarray(grid[valid], dtype=np.float64)
        for xyz, faces in ref:
            d2, index, _ = igl.point_mesh_squared_distance(q, xyz, faces)
            if (index < 0).any() or not np.isfinite(d2).all() or (d2 < 0).any():
                raise ValueError("Failed nearest-triangle query")
            result[valid] = np.minimum(result[valid], np.sqrt(d2))
    return result
