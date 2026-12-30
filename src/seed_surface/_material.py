"""Transfer coarse CT points to a finer scan using support on the same piece of papyrus.

Both sets of coordinates are native XYZ in voxel centres. This local regression is
one way. It can represent a discontinuity and need not have a continuous inverse.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.spatial import cKDTree

from ._registration import affine

_STRIDE = 16
_AXIS = np.array([1.0, 1.0, 1.5])


@njit(cache=True)
def _sample(a, x, y, z):
    """Trilinear penalty. Missing overview context adds no evidence of a crack."""
    k, j, i = int(np.floor(z)), int(np.floor(y)), int(np.floor(x))
    if k < 0 or j < 0 or i < 0 or k + 1 >= a.shape[0] or j + 1 >= a.shape[1] or i + 1 >= a.shape[2]:
        return 0.0
    u, v, w = z - k, y - j, x - i
    return (1 - u) * (
        (1 - v) * ((1 - w) * a[k, j, i] + w * a[k, j, i + 1])
        + v * ((1 - w) * a[k, j + 1, i] + w * a[k, j + 1, i + 1])
    ) + u * (
        (1 - v) * ((1 - w) * a[k + 1, j, i] + w * a[k + 1, j, i + 1])
        + v * ((1 - w) * a[k + 1, j + 1, i] + w * a[k + 1, j + 1, i + 1])
    )


@njit(cache=True, nogil=True)
def _costs(field, query, sites, candidates):
    """Integrate air along each straight segment, in coarse level-0 voxels."""
    out = np.empty(candidates.shape, np.float64)
    for row in range(len(query)):
        x, y, z = query[row]
        for col, idx in enumerate(candidates[row]):
            dx, dy, dz = sites[idx, 0] - x, sites[idx, 1] - y, sites[idx, 2] - z
            length = np.sqrt(dx * dx + dy * dy + dz * dz)
            samples = min(2048, max(round(length * 1.25), 3))
            cost = 0.0
            for n in range(samples):
                t = (n + 0.5) / samples
                cost += _sample(field, x + dx * t, y + dy * t, z + dz * t)
            out[row, col] = cost * length * _STRIDE / samples
    return out


@dataclass(frozen=True)
class Material:
    """Overview of a fracture in the coarse scan. Tuned for masked PHerc. 1451 CT."""

    field: np.ndarray
    origin: np.ndarray

    @classmethod
    def from_ct(cls, ct, origin):
        """Level-3 uint8 ZYX array and the XYZ lower box corner in level-0 units."""
        origin = np.asarray(origin, dtype=float)
        if (
            origin.shape != (3,)
            or not np.isfinite(origin).all()
            or np.any(origin < 0)
            or np.any(origin % 8 != 0)
        ):
            raise ValueError("Expected a level-3 aligned XYZ origin")
        if ct.ndim != 3 or ct.dtype != np.uint8 or any(n < 4 or n % 2 for n in ct.shape):
            raise ValueError("Expected an even level-3 uint8 ZYX box")
        field = np.empty(tuple(n // 2 for n in ct.shape), np.float32)
        for z in range(0, len(field), 16):
            block = ct[2 * z : 2 * (z + 16)].reshape(-1, 2, field.shape[1], 2, field.shape[2], 2)
            mu = block.mean((1, 3, 5), dtype="f")
            sd = block.std((1, 3, 5), dtype="f")
            dense = np.clip((mu - 48) / 32, 0, 1)
            textured = np.clip((sd - 2) / 10, 0, 1)
            field[z : z + 16] = (1 - np.maximum(dense, 0.8 * textured)) ** 2
        return cls(field, origin.copy())

    def index(self, xyz):
        return (xyz + 0.5 - self.origin) / _STRIDE - 0.5

    def blend(self, xyz):
        v = self.index(xyz)
        margin = np.minimum(v, np.array(self.field.shape[::-1]) - 1 - v).min(1)
        return np.clip(margin / 12, 0, 1)


def _smooth(distance, radius):
    x = np.clip(2 * (1 - distance / np.maximum(radius, 1.0)), 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _normalize(x):
    return x / x.sum(1, keepdims=True)


def _regress(delta, residual, q, dist, *, wide):
    """One offset and a local Jacobian. Outliers lose weight as 3-vectors."""
    radius = np.maximum(dist[:, -1:], 1.0)
    weights = q * (dist * dist + 32**2) ** (-2.0 if wide else -1.5)
    prior = weights * _smooth(dist, radius)
    # A regular lattice can put every site exactly on the outer radius.
    prior = _normalize(np.where(prior.sum(1, keepdims=True) > 0, prior, weights))
    unit = delta / 320 if wide else delta * _AXIS / radius[:, :, None]
    m = np.concatenate([np.ones_like(unit[:, :, :1]), unit], axis=-1)
    ridge = 0.002 if wide else 0.01
    eye = np.diag([1.0e-10, ridge, ridge, ridge])
    w = prior
    for it in range(5 if wide else 6):
        mt = (m * w[:, :, None]).transpose(0, 2, 1)
        coef = np.linalg.solve(mt @ m + eye, mt @ residual)
        diff = m @ coef - residual
        scale = (3.0 if wide else 2.0) * (1.5 if it == 0 else 1.0)
        w = _normalize(prior / (1 + np.square(diff).sum(2) / scale**2))
    return coef[:, 0]


class Transfer:
    """Fit a robust affine first and interpolate remaining motion in fine voxels.

    The wide kernel is always used with a material field. Set wide=True
    on its own for the identical regression with no penalty across air.
    """

    def __init__(self, fixed, moving, weights, material=None, *, wide=False):
        x, y, w = (np.array(a, dtype=float, copy=True) for a in (fixed, moving, weights))
        if (
            x.ndim != 2
            or x.shape[1] != 3
            or len(x) < 24
            or y.shape != x.shape
            or w.shape != (len(x),)
            or not all(np.isfinite(a).all() for a in (x, y, w))
            or np.any(w <= 0)
            or any(np.linalg.matrix_rank(a - a.mean(0)) < 3 for a in (x, y))
        ):
            raise ValueError(
                "Expected at least 24 weighted, finite, spatially distributed XYZ pairs"
            )
        self.matrix = affine(x, y)
        self.x, self.w = x, np.maximum(w / w.max(), 1.0e-12)
        self.residual = y - self._base(x)
        self.wide = wide or material is not None
        if not self.wide:
            self.scaled = cKDTree(x * _AXIS)
        self.tree = cKDTree(x)
        self.material = material
        if material is not None:
            self.sites = material.index(x)

    def _base(self, v):
        return v @ self.matrix[:, :3].T + self.matrix[:, 3]

    def _offset(self, v, crack):
        if crack:
            dist, ix = self.tree.query(v, k=min(130, len(self.x)))
            cost = _costs(self.material.field, self.material.index(v), self.sites, ix)
            # Factor out the portion shared by all paths from the query.
            dist += 15 * (cost - cost.min(1, keepdims=True))
            order = np.argsort(dist, axis=1, kind="stable")[:, :56]
            ix = np.take_along_axis(ix, order, axis=1)
            dist = np.take_along_axis(dist, order, axis=1)
        elif self.wide:
            dist, ix = self.tree.query(v, k=min(56, len(self.x)))
        else:
            dist, ix = self.scaled.query(v * _AXIS, k=24)
        return _regress(
            self.x[ix] - v[:, None], self.residual[ix], self.w[ix], dist, wide=self.wide
        )

    def apply(self, points):
        v = np.asarray(points, dtype=float)
        if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
            raise ValueError("Expected finite XYZ positions")
        out = self._base(v)
        for start in range(0, len(v), 2048):
            p = v[start : start + 2048]
            w = np.zeros(len(p)) if self.material is None else self.material.blend(p)
            block = out[start : start + 2048]
            for crack, alpha in ((False, 1 - w), (True, w)):
                use = alpha > 0
                if use.any():
                    block[use] += alpha[use, None] * self._offset(p[use], crack)
        return out
