"""Estimate a local motion frame on matched CT pixels at roughly fourfold scale."""

from __future__ import annotations

from itertools import product

import numpy as np
from numba import njit
from numpy.linalg import norm
from scipy.ndimage import map_coordinates


def _origin(value):
    p = np.asarray(value, float)
    if p.shape != (3,) or not np.isfinite(p).all() or np.any(p < 0) or np.any(p % 1):
        raise ValueError("Expected a nonnegative integer XYZ origin")
    return p


def _parameters(origin, x, y, linear):
    start = _origin(origin)
    x, y, linear = (np.asarray(v, float) for v in (x, y, linear))
    if (
        x.shape != (3,)
        or y.shape != (3,)
        or linear.shape != (3, 3)
        or not all(np.isfinite(v).all() for v in (x, y, linear))
        or not ((start <= x) & (x < start + 128)).all()
        or (y < 0).any()
    ):
        raise ValueError("Expected a native match inside the cube and a finite 3×3 linear map")
    return start, x, y, linear


def bounds(start, x, y, linear):
    """Half-open XYZ box for a native 128 cube in the moving scan at level two."""
    start, x, y, linear = _parameters(start, x, y, linear)
    xyz = (np.array(list(product([0, 127], repeat=3))) + start - x) @ linear.T + y
    g = (xyz + 0.5) / 4 - 0.5
    return np.floor(g.min(0)).astype(int) - 8, np.ceil(g.max(0)).astype(int) + 9


@njit(cache=True, nogil=True)
def _sample(fine, z, y, x):
    k, j, i = int(z), int(y), int(x)
    rx = x - i
    ry = y - j
    rz = z - k
    return (1 - rz) * (
        (1 - ry) * (fine[k, j, i] * (1 - rx) + fine[k, j, i + 1] * rx)
        + ry * (fine[k, j + 1, i] * (1 - rx) + fine[k, j + 1, i + 1] * rx)
    ) + rz * (
        (1 - ry) * (fine[k + 1, j, i] * (1 - rx) + fine[k + 1, j, i + 1] * rx)
        + ry * (fine[k + 1, j + 1, i] * (1 - rx) + fine[k + 1, j + 1, i + 1] * rx)
    )


@njit(cache=True, nogil=True)
def _matrix(design, coords, fine, cell):
    # Parameterization in one level-2 voxel and 64 nominal coarse pixels per axis.
    out = np.empty((len(coords), 14), np.float64)
    for j in range(len(coords)):
        x, y, z = coords[j]
        if (
            x < 1
            or x >= fine.shape[2] - 2
            or y < 1
            or y >= fine.shape[1] - 2
            or z < 1
            or z >= fine.shape[0] - 2
        ):
            raise ValueError("insufficient room")
        d = _sample(fine, z, y, x)
        dx = (_sample(fine, z, y, x + cell) - _sample(fine, z, y, x - cell)) / (2 * cell)
        dy = (_sample(fine, z, y + cell, x) - _sample(fine, z, y - cell, x)) / (2 * cell)
        dz = (_sample(fine, z + cell, y, x) - _sample(fine, z - cell, y, x)) / (2 * cell)
        for c in range(4):
            out[j, c * 3] = design[j, c] * dx
            out[j, c * 3 + 1] = design[j, c] * dy
            out[j, c * 3 + 2] = design[j, c] * dz
        out[j, 12] = d
        out[j, 13] = 1.0
    return out


def _sample_set(jitter):
    p = np.arange(2, 126, 5)
    sites = np.array(np.meshgrid(p, p, p, indexing="ij")).reshape(3, -1).T
    return sites + np.random.default_rng(87513 + jitter).integers(-2, 3, sites.shape)


def fit(a, b, low, origin, x, y, linear, jitter=0):
    """Estimate an affine update and a linear contrast change in one matched cube.

    Raw arrays a and b are uint8 in ZYX, at fixed level 0 and moving level
    2 respectively. Their integer lower corners origin and low are XYZ at
    those same levels. The matched points x and y and affine linear part
    are native level-zero XYZ. The output beta is in moving level-2
    voxels against [1, (point - x) / 64]. Rows 1 to 3 thus supplement
    linear.T by beta[1:] / 16 in the native row-vector derivative.
    """
    origin, x, y, linear = _parameters(origin, x, y, linear)
    low = _origin(low)
    if a.shape != (128,) * 3 or a.dtype != np.uint8 or b.ndim != 3 or b.dtype != np.uint8:
        raise ValueError("Expected native 128³ uint8 CT and a level-2 uint8 crop")
    q = _sample_set(jitter)
    val = a[tuple(q[:, ::-1].T)].astype(np.float64)
    if not np.ptp(val) or not b.size or not np.ptp(b):
        raise ValueError("No CT contrast")
    delta = q + origin - x
    m = np.column_stack([np.ones(len(q)), delta / 64])
    start = ((delta @ linear.T + y + 0.5) / 4 - 0.5) - low
    # Simultaneously adjust offset, gradient, gain, intercept. Ridge is on deviations from rigid.
    beta = np.zeros((4, 3))
    gain = 1.0
    bias = 0.0
    scores = []
    lam = len(val) * np.array([0.1] * 3 + [0.6] * 9 + [0.1, 0.001])

    def correl(t, s):
        t = t - t.mean()
        s = s - s.mean()
        return float(np.dot(t, s) / max(1.0e-8, np.sqrt(np.dot(t, t) * np.dot(s, s))))

    for it in range(8):
        u = _matrix(m, start + m @ beta, b, 0.86 if it < 3 else 0.5)
        if it in (0, 7):
            scores.append(correl(u[:, 12], val))
        diff = val - gain * u[:, 12] - bias
        scale = 28 if it == 0 else 19 if it < 3 else 13
        w = (1 / (1 + (diff / scale) ** 2)) * (val > 0) * (u[:, 12] > 0)
        if np.count_nonzero(w) < 14:
            raise ValueError("Too little shared CT support")
        wt = (u * w[:, None]).T
        gram = wt @ u
        target = wt @ diff
        target[:12] -= beta.ravel() * lam[:12]
        step = np.linalg.solve(gram + np.diag(lam), target)
        if it < 7:
            beta += 0.84 * step[:12].reshape(4, 3) / max(0.6, gain)
            gain += step[12]
            bias += step[13]
            if norm(beta) > 5 or not 0.2 < gain < 2.2:
                raise ValueError("bad fit")
    test = _sample_set(jitter + 57)
    rel = test + origin - x
    yy = a[tuple(test[:, ::-1].T)].astype(np.float64)
    xx = ((rel @ linear.T + y + 0.5) / 4 - 0.5) - low
    design = np.column_stack([np.ones(len(rel)), rel / 64])
    vscores = []
    for coord in (xx, xx + beta[0], xx + design @ beta):
        t = map_coordinates(b, coord.T[::-1], order=1, output=np.float64)
        vscores.append(correl(t, yy))
    return {
        "beta": beta.tolist(),
        "gain": float(gain),
        "bias": float(bias),
        "r": scores,
        "check": vscores,
        "sigma": (np.sqrt(np.diag(np.linalg.inv(gram + np.diag(lam)))[:12]) * 13).tolist(),
    }
