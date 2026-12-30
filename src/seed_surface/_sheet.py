"""Interpolate motion across a scan pair, allowing adjacent sheets to slip.

Coordinates are native XYZ. A normal and its negative define the same plane.
All lengths in the neighborhood search are coarse voxels. Residuals and
robust regression scales are fine voxels.
"""

from __future__ import annotations

import numpy as np

from ._frames import _LENGTH
from ._material import _normalize, _smooth


def _fit(offset, response, quality, distance, z, ridge, scale):
    """Robust local affine regression with a taper at the outer neighbor."""
    radius = np.maximum(distance[:, -1:], 1)
    influence = quality / (distance**2 + 32**2) ** 1.5
    prior = _normalize(influence * np.maximum(_smooth(distance, radius), 1e-10))
    delta = offset * [1, 1, z] / radius[..., None]
    design = np.concatenate([np.ones_like(delta[:, :, :1]), delta], axis=-1)
    penalty = np.diag([1e-10, ridge, ridge, ridge])
    weights = prior
    for i in range(6):
        a = (design * weights[..., None]).transpose(0, 2, 1)
        coef = np.linalg.solve(a @ design + penalty, a @ response)
        diff = design @ coef - response
        error = np.einsum("nki,nki->nk", diff, diff)
        width = scale * (1.5 if i == 0 else 1)
        weights = _normalize(prior / (1 + error / width**2))
    return coef[:, 0]


def _branch(field, x, normal, neighbors, distance, *, slip, oriented):
    """Use local slopes on well-behaved tissue and a narrower fit near slip."""
    z, count = (2, 12) if slip else (1.5, 24)
    delta = field.base.x[neighbors] - x[:, None]
    squared = distance**2 + (z * z - 1) * delta[:, :, 2] ** 2
    if slip and oriented:
        # Triple distance across the sheet, leaving tangential motion alone.
        across = np.einsum("ni,nki->nk", normal, delta)
        squared += 8 * across**2
    order = np.argsort(squared, axis=1, kind="stable")[:, :count]
    d = np.sqrt(np.take_along_axis(squared, order, axis=1))
    sites = np.take_along_axis(neighbors, order, axis=1)
    offset = field.base.x[sites] - x[:, None]
    response = field.residual[sites]
    if not slip:
        # A partial first-order correction is safer than extrapolating a full
        # measured derivative over hundreds of voxels.
        response -= 0.2 * np.einsum("nki,nkij->nkj", offset, field.slope[sites] / _LENGTH)
    return _fit(
        offset,
        response,
        field.base.w[sites],
        d,
        z,
        ridge=0.01 if slip else 0.03,
        scale=0.8 if slip else 1.0,
    )


def _estimate(field, x, normal, oriented):
    d, ix = field.base.tree.query(x, k=min(200, len(field.base.x)))
    scatter = np.sqrt(field.residual[ix[:, :32]].var(1).sum(1))
    gate = np.clip((scatter - 4) / 8, 0, 1)
    gate[~normal.any(axis=1)] = 0
    result = field.base._base(x)
    for slip, weight in ((False, 1 - gate), (True, gate)):
        take = weight > 0
        if take.any():
            value = _branch(
                field, x[take], normal[take], ix[take], d[take], slip=slip, oriented=oriented
            )
            result[take] += weight[take, None] * value
    return result, d[:, 0], gate


def estimate(field, points, normals, *, oriented=True):
    """Return fine positions, nearest coarse gaps, and mixing weights.

    The caller supplies a fitted FrameField. A zero normal disables the slip
    branch. Use oriented=False for a matched control with identical weights
    on the two branches but no preference for the plane of the sheet.
    """
    x = np.asarray(points, dtype=float)
    n = np.asarray(normals, dtype=float)
    if (
        x.ndim != 2
        or x.shape[1] != 3
        or n.shape != x.shape
        or not np.isfinite(x).all()
        or not np.isfinite(n).all()
    ):
        raise ValueError("Expected one finite XYZ point and normal per vertex")
    length = np.linalg.norm(n, axis=1)
    if not ((length == 0) | np.isclose(length, 1)).all():
        raise ValueError("Expected unit normals or zeros")
    out = np.empty_like(x)
    gap = np.empty(len(x))
    mix = np.empty(len(x))
    for i in range(0, len(x), 1024):
        s = slice(i, i + 1024)
        out[s], gap[s], mix[s] = _estimate(field, x[s], n[s], oriented)
    return out, gap, mix
