"""Fit local displacements and their spatial derivatives on the same piece of papyrus.

Coordinates are native voxel centres in XYZ order. A frame consists of the
mapped centre and a 3 by 3 derivative. For row vectors, `delta @ derivative`
gives the predicted change of the moving point in fine voxels.
"""

from __future__ import annotations

import numpy as np

from ._material import Transfer, _costs, _normalize, _smooth

_LENGTH = 320.0


def _square(x):
    return np.einsum("...i,...i->...", x, x)


def _tangents(base):
    """Infer the local slope from nearby sites when there is no CT measurement."""
    # Keep coincident anchors but omit the query point itself.
    count = min(81, len(base.x))
    result = np.empty((len(base.x), 3, 3))
    for start in range(0, len(base.x), 2048):
        sl = slice(start, start + 2048)
        d, ids = base.tree.query(base.x[sl], k=count)
        sites = np.arange(start, start + len(ids))
        d[ids == sites[:, None]] = np.inf
        order = np.argsort(d, axis=1, kind="stable")[:, :-1]
        ids = np.take_along_axis(ids, order, axis=1)
        d = np.take_along_axis(d, order, axis=1)
        delta = (base.x[ids] - base.x[sl, None]) / _LENGTH
        change = base.residual[ids] - base.residual[sl, None]
        prior = base.w[ids] / (1 + (d / 210) ** 2) ** 1.5
        error = _square(change)
        for step in range(6):
            limit = 1.5 + (d * 0.06) / (1 + min(step, 3))
            influence = (1 + error / limit**2) ** (1.5 if not step else 1)
            w = _normalize(prior / influence)
            m = (delta * w[..., None]).transpose(0, 2, 1)
            slope = np.linalg.solve(m @ delta + np.eye(3) * 0.007, m @ change)
            error = _square(change - delta @ slope)
        result[sl] = slope
    return result


def _consensus(prediction, distance, prior):
    """Let the seven closest candidates compete for support from the whole neighbourhood."""
    count = 7
    deviation = _square(prediction[:, :count, None] - prediction[:, None])
    scale = 5 + 0.012 * (distance[:, :count, None] + distance[:, None])
    score = (prior[:, None] / (1 + deviation / scale**2)).sum(2)
    index = np.argmax(score, axis=1)
    winner = prediction[np.arange(len(index)), index]
    disagreement = _square(prediction - winner[:, None])
    return _normalize(prior / (1 + disagreement / (5 + distance * 0.019) ** 2) ** 2)


def _interpolate(delta, value, slope, quality, distance, effective):
    # Approximate the integrated motion from a query to a landmark using
    # the mean derivative at the two endpoints. Fit the unknown derivative
    # at the query jointly with the offset there.
    kernel = quality / (effective**2 + 32**2) ** 2
    taper = kernel * _smooth(effective, effective[:, -1:])
    prior = _normalize(np.where(taper.sum(1, keepdims=True) > 0, taper, kernel))
    change = np.einsum("nki,nkij->nkj", delta, slope)
    mode = _consensus(value - change, distance, prior)
    basis = np.concatenate([np.ones_like(delta[:, :, :1]), delta * 0.5], axis=-1)
    target = value - change * 0.5
    penalty = np.diag([1e-10, 0.003, 0.003, 0.003])
    weights = mode
    for step in range(5):
        a = (basis * weights[:, :, None]).transpose(0, 2, 1)
        rhs = a @ target
        rhs[:, 1:] += 0.003 * np.einsum("nk,nkij->nij", weights, slope)
        coef = np.linalg.solve(a @ basis + penalty, rhs)
        error = _square(basis @ coef - target)
        weights = _normalize((0.2 * prior + 0.8 * mode) / (1 + error / (4 if step else 9)))
    return coef[:, 0]


class FrameField:
    """One-way map that augments a Transfer with optional measured local affine frames.

    `ids` indexes the original correspondence table. The reliability is the
    interpolation fraction between the estimated and measured frame at a site.
    A sharp change of piece can make the output discontinuous.
    """

    def __init__(self, base: Transfer, ids=None, moving=None, derivatives=None, reliability=None):
        self.base = base
        self.residual = base.residual.copy()
        self.slope = _tangents(base)
        if ids is None and moving is None and derivatives is None and reliability is None:
            return
        ids = np.asarray(ids)
        if (
            ids.ndim != 1
            or ids.dtype.kind not in "iu"
            or np.any(ids < 0)
            or np.any(ids >= len(base.x))
            or len(np.unique(ids)) != len(ids)
        ):
            raise ValueError("Expected distinct, in-range landmark indices")
        n = len(ids)
        y = np.asarray(moving, float)
        g = np.asarray(derivatives, float)
        r = np.ones(n) if reliability is None else np.asarray(reliability, float)
        if (
            y.shape != (n, 3)
            or g.shape != (n, 3, 3)
            or r.shape != (n,)
            or not all(np.isfinite(a).all() for a in (y, g, r))
            or np.any((r < 0) | (r > 1))
        ):
            raise ValueError("Expected finite XYZ frames with reliability in [0, 1]")
        measured = (g - base.matrix[:, :3].T) * _LENGTH
        self.slope[ids] += r[:, None, None] * (measured - self.slope[ids])
        offset = y - base._base(base.x[ids])
        self.residual[ids] += r[:, None] * (offset - self.residual[ids])

    def _offset(self, query):
        base = self.base
        dist, ids = base.tree.query(query, k=min(130, len(base.x)))
        effective = dist
        if base.material is not None:
            material = base.material
            cost = _costs(material.field, material.index(query), base.sites, ids)
            effective = (
                dist + 15 * (cost - cost.min(1, keepdims=True)) * material.blend(query)[:, None]
            )
        order = np.argsort(effective, axis=1, kind="stable")[:, :60]
        ids = np.take_along_axis(ids, order, axis=1)
        return _interpolate(
            (base.x[ids] - query[:, None]) / _LENGTH,
            self.residual[ids],
            self.slope[ids],
            base.w[ids],
            np.take_along_axis(dist, order, axis=1),
            np.take_along_axis(effective, order, axis=1),
        )

    def apply(self, points):
        x = np.asarray(points, float)
        if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
            raise ValueError("Expected finite XYZ points")
        out = self.base._base(x)
        for start in range(0, len(x), 2048):
            sl = slice(start, start + 2048)
            out[sl] += self._offset(x[sl])
        return out
