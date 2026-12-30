"""Signed intersections of finite lines with a bilinear TIFXYZ grid."""

from dataclasses import dataclass
from math import copysign, sqrt

import numpy as np
from numba import njit

from .retrace import Grid, _number

_LEAF = 8


@dataclass
class Crossings:
    """Two closest distinct hits per line, in order of absolute distance.

    depth and dot have shape (n, 2), xy has shape (n, 2, 2). Values for
    missing hits are NaN. Each dot uses the target's unsmoothed local
    normal, i.e. increasing column crossed with increasing row.
    """

    depth: np.ndarray
    xy: np.ndarray
    dot: np.ndarray

    @property
    def ambiguous(self):
        """Another crossing is within four voxels in absolute distance."""
        return np.abs(self.depth[:, 1]) - np.abs(self.depth[:, 0]) <= 4.0


def _bounds(target, order):
    # Use the existing k-d tree's spatial order. Group neighboring cells
    # into leaves of a binary heap, with empty leaves at the far right.
    starts = np.arange(0, len(order), _LEAF)
    n = 1 << (len(starts) - 1).bit_length()
    lo = np.full((2 * n, 3), np.inf)
    hi = np.full((2 * n, 3), -np.inf)
    lo[n : n + len(starts)] = np.minimum.reduceat(target._lo[order], starts, axis=0)
    hi[n : n + len(starts)] = np.maximum.reduceat(target._hi[order], starts, axis=0)
    while n > 1:
        lo[n // 2 : n] = np.minimum(lo[n : 2 * n : 2], lo[n + 1 : 2 * n : 2])
        hi[n // 2 : n] = np.maximum(hi[n : 2 * n : 2], hi[n + 1 : 2 * n : 2])
        n //= 2
    return lo, hi


@njit(cache=True)
def _overlaps(p, n, low, high, limit):
    # Every bilinear point lies inside its four corners' bounding box.
    if low[0] > high[0]:
        return False
    left, right = -limit, limit
    for k in range(3):
        a = low[k] - p[k] - 1.0e-7
        b = high[k] - p[k] + 1.0e-7
        if n[k] == 0:
            if a > 0 or b < 0:
                return False
        else:
            x, y = a / n[k], b / n[k]
            left, right = max(left, min(x, y)), min(right, max(x, y))
            if left > right:
                return False
    return True


@njit(cache=True)
def _coefficients(q, p, n, i, k):
    # Remove the line direction by projecting along n onto coordinate i.
    f = n[i] / n[k]
    a = (q[0, i] - p[i]) - f * (q[0, k] - p[k])
    b = (q[1, i] - q[0, i]) - f * (q[1, k] - q[0, k])
    c = (q[2, i] - q[0, i]) - f * (q[2, k] - q[0, k])
    d = (q[3, i] - q[2, i]) - f * (q[3, k] - q[2, k]) - b
    return a, b, c, d


@njit(cache=True)
def _roots(a, b, c):
    if a == 0.0:
        if b == 0.0:
            return np.nan, np.nan
        return -c / b, np.nan
    disc = b * b - 4.0 * a * c
    if disc <= 0.0:  # A double root is grazing or singular.
        return np.nan, np.nan
    q = -0.5 * (b + copysign(sqrt(disc), b))
    return q / a, c / q


@njit(cache=True)
def _point(q, p, u, v, i):
    a = q[0, i] - p[i]
    b, c = q[1, i] - q[0, i], q[2, i] - q[0, i]
    d = (q[3, i] - q[2, i]) - b
    return a + c * v + (b + d * v) * u, b + d * v, c + d * u


@njit(cache=True)
def _record(hits, t, x, y, dot, cell):
    # Collapse a shared edge or vertex by *canvas* address. A fold can
    # have two distinct addresses even at exactly the same scan point.
    hit = (t, x, y, dot, cell)
    for slot, (old, ox, oy, _odot, owner) in enumerate(hits):
        if abs(x - ox) < 1.0e-9 and abs(y - oy) < 1.0e-9 and abs(t - old) < 1.0e-7:
            if cell < owner:
                hits[slot] = hit
            return
    hits.append(hit)


@njit(cache=True)
def _nearest(hits, pair):
    # Adjacent patches may differ by ulps in depth. Rank the canonical
    # owners only after all shared-edge duplicates have been collapsed.
    for t, x, y, dot, cell in hits:
        for slot in range(2):
            old = pair[slot, 0]
            if (abs(t), t, cell) < (abs(old), old, pair[slot, 4]):
                if slot == 0:
                    for j in range(5):
                        pair[1, j] = pair[0, j]
                pair[slot, 0], pair[slot, 1], pair[slot, 2] = t, x, y
                pair[slot, 3], pair[slot, 4] = dot, cell
                break


@njit(cache=True)
def _cell(p, n, k, q, ij, cell, limit, cosine, hits):
    # Solve a + cv + (b + dv)u = 0 in two dimensions. The determinant
    # of the two vectors must vanish, giving a quadratic in v.
    a, b, c, d = _coefficients(q, p, n, (k + 1) % 3, k)
    e, f, g, h = _coefficients(q, p, n, (k + 2) % 3, k)
    for v in _roots(c * h - g * d, c * f - g * b + a * h - e * d, a * f - e * b):
        if not -1.0e-10 <= v <= 1.0 + 1.0e-10:
            continue
        v = min(1.0, max(0.0, v))
        s, r = b + d * v, f + h * v
        den = s * s + r * r
        if den == 0.0:
            continue
        u = -((a + c * v) * s + (e + g * v) * r) / den
        if not -1.0e-10 <= u <= 1.0 + 1.0e-10:
            continue
        u = min(1.0, max(0.0, u))
        x, bx, cx = _point(q, p, u, v, 0)
        y, by, cy = _point(q, p, u, v, 1)
        z, bz, cz = _point(q, p, u, v, 2)
        t = x * n[0] + y * n[1] + z * n[2]
        if abs(t) > limit + 1.0e-10:
            continue
        if max(abs(x - t * n[0]), abs(y - t * n[1]), abs(z - t * n[2])) > 1.0e-7:
            continue
        nx, ny, nz = by * cz - bz * cy, bz * cx - bx * cz, bx * cy - by * cx
        length = sqrt(nx * nx + ny * ny + nz * nz)
        if length == 0.0:
            continue
        dot = (nx * n[0] + ny * n[1] + nz * n[2]) / length
        if abs(dot) >= cosine:
            _record(hits, t, ij[0] + u, ij[1] + v, min(1.0, max(-1.0, dot)), cell)


@njit(cache=True)
def _cast(positions, normals, order, lo, hi, cells, ij, limit, cosine):
    first = len(lo) // 2
    stack = np.empty(64, np.int64)
    result = np.full((len(positions), 2, 5), np.inf)
    for i in range(len(positions)):
        p, n = positions[i], normals[i]
        k = 0
        for j in (1, 2):
            if abs(n[j]) > abs(n[k]):
                k = j
        # The empty comprehension tells Numba the hit tuple type.
        hits = [(0.0, 0.0, 0.0, 0.0, 0) for _ in range(0)]
        stack[0], count = 1, 1
        while count:
            count -= 1
            node = stack[count]
            if not _overlaps(p, n, lo[node], hi[node], limit):
                continue
            if node < first:
                stack[count], stack[count + 1] = 2 * node + 1, 2 * node
                count += 2
            else:
                start = (node - first) * _LEAF
                for j in range(start, min(start + _LEAF, len(order))):
                    cell = order[j]
                    _cell(p, n, k, cells[cell], ij[cell], cell, limit, cosine, hits)
        _nearest(hits, result[i])
    return result


def intersect(target: Grid, origins, directions, *, limit=48.0, cosine=0.9):
    """Intersect lines p + t*n with target for |t| <= limit in native voxels.

    Both inputs are (n, 3) XYZ arrays in the target scan. Directions are
    normalized. Positive depth follows that direction. Ignore grazing hits
    (absolute normal cosine below cosine), singularities and coincident
    lines. Break ties by signed depth then by row-major cell index.
    """
    limit = _number(limit, 1.0e-5, 1.0e4)
    cosine = _number(cosine, 1.0e-5, 1.0)
    p, n = np.asarray(origins), np.asarray(directions)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or p.shape != n.shape
        or any(a.dtype.kind not in "fiu" or not np.isfinite(a).all() for a in (p, n))
    ):
        raise ValueError("Expected finite XYZ line origins and directions")
    p, n = np.ascontiguousarray(p, dtype=float), np.ascontiguousarray(n, dtype=float)
    scale = np.max(np.abs(n), axis=1, keepdims=True)
    if (scale == 0).any():
        raise ValueError("Expected nonzero directions")
    n = n / scale
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    order = target._tree.indices
    lo, hi = _bounds(target, order)
    raw = _cast(p, n, order, lo, hi, target._c, target.ij, limit, cosine)
    raw[~np.isfinite(raw)] = np.nan
    xy = raw[:, :, 1:3] * target.pitch + target._xy0[0] - target.ij[0] * target.pitch
    return Crossings(raw[:, :, 0], xy, raw[:, :, 3])
