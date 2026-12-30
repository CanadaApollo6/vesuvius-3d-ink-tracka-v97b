"""A small CT box normal to a candidate surface, in native voxel units."""

import numpy as np
from scipy.ndimage import map_coordinates


def unit(x):
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.all(length > 1.e-10):
        raise ValueError("Degenerate direction")
    return x / length


def frames(xyz, forward, normal):
    """Return right-handed frames. The last axis points in the direction of correction."""
    n = unit(np.asarray(normal, dtype=float))
    v = unit(np.cross(n, forward))
    return np.stack((xyz, np.cross(v, n), v, n), axis=1)


def coordinates(f):
    """Return XYZ addresses ordered by sample, depth, and two tangent axes."""
    p, u, v, n = np.asarray(f, float).transpose(1, 0, 2)
    t = np.arange(-12., 13., 3.)
    d = np.arange(-20., 21.)
    base = p[:, None, :] + n[:, None, :] * d[:, None]
    plane = v[:, None, None, :] * t[:, None, None] + u[:, None, None, :] * t[:, None]
    return base[:, :, None, None] + plane[:, None]


def sample(a, origin, f):
    """Sample uint8 ZYX data without extending the volume at a crop boundary."""
    points = coordinates(f) - np.asarray(origin, float)
    if not np.isfinite(points).all() or (points < 0).any() or (points > np.array(a.shape[::-1])-1).any():
        raise ValueError("CT sample outside input")
    return map_coordinates(a, np.moveaxis(points[..., ::-1], -1, 0), order=1, prefilter=False)
