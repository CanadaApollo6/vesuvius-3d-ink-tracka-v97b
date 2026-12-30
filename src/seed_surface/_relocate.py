"""Measure the local change in correspondence between two registered CT crops.

The input arrays share a coarse voxel lattice and use ZYX indexing. Positive
shift means sample farther along the corresponding XYZ axis of the second
lattice. Zero is a missing sample. No padding contributes to a match.
"""

from __future__ import annotations

import numpy as np
from scipy import fft
from scipy import ndimage as ndi

from ._rim import SIDE, _fraction

CENTER = SIDE // 2
SEARCH = 12
WIDTH = 64
RADIUS = 25
SPAN = 11
_INDEX = np.arange(-SEARCH, SEARCH + 1) % WIDTH
_CUT = np.ix_(_INDEX, _INDEX, _INDEX)
_BOX = (slice(CENTER - WIDTH // 2, CENTER + WIDTH // 2),) * 3


def _weights(q, sigma):
    w = np.exp(-0.5 * (q.astype(np.float32) / sigma) ** 2)
    return w[:, None, None] * w[None, :, None] * w[None, None, :]


def _taper():
    q = np.arange(WIDTH) - WIDTH // 2
    w = _weights(q, 20.0)
    w[np.abs(q) > RADIUS, :, :] = 0
    w[:, np.abs(q) > RADIUS, :] = 0
    w[:, :, np.abs(q) > RADIUS] = 0
    return w


_WINDOW = _taper()
_SMALL = _weights(np.arange(-SPAN, SPAN + 1), 5.0)


def _texture(a):
    if not isinstance(a, np.ndarray) or a.shape != (SIDE,) * 3 or a.dtype != np.uint8:
        raise ValueError("Expected an 80 × 80 × 80 uint8 CT lattice")
    valid = ndi.minimum_filter(a > 0, size=7, mode="constant", cval=0)
    return a - ndi.gaussian_filter(a, 1.3, radius=3, output=np.float32), valid


def _scores(x, y, left, right):
    # Each nonzero axis runs from -25 through +25. No pair can wrap
    # into the search range since 50 + 12 < 64.
    def transform(a):
        return fft.rfftn(a, workers=1)

    def dot(a, b):
        return fft.irfftn(a.conj() * b, workers=1)[_CUT].astype(float)

    a, b = left * x, right * y
    lft, rgt = transform(left), transform(right)
    weight = dot(lft, rgt)
    valid = weight > max(900.0, weight.max() * 0.25)
    if not valid.any():
        return None
    mass = np.maximum(weight, 1.0)
    u, v = transform(a), transform(b)
    sx, sy = dot(u, rgt), dot(lft, v)
    xx = dot(transform(a * x), rgt) - sx**2 / mass
    yy = dot(lft, transform(b * y)) - sy**2 / mass
    xy = dot(u, v) - sx * sy / mass
    good = valid & (xx > mass) & (yy > mass)
    score = np.full(good.shape, -np.inf)
    score[good] = np.clip(xy[good] / np.sqrt(xx[good] * yy[good]), -1.0, 1.0)
    return score


def _increment(w, a, b):
    """Symmetric gradient step for normalized texture. Reject aperture ambiguities."""
    n = w.sum()
    if n < 0.25 * _SMALL.sum():
        return None
    standardized = []
    for z in (a, b):
        c = z - np.sum(w * z) / n
        sd = np.sqrt(np.sum(w * c * c) / n)
        if sd < 0.1:
            return None
        standardized.append(c / sd)
    x, y = standardized
    residual = x - y
    error = 0.5 * np.sum(w * residual**2) / n
    if error > 0.68:
        return None
    grad = np.stack(np.gradient((x + y) * 0.5))
    g = grad.reshape(3, -1)
    weighted = (w * grad).reshape(3, -1)
    lhs = (weighted @ g.T).astype(float)
    rhs = weighted @ residual.ravel()
    if np.linalg.eigvalsh(lhs)[0] < n * 0.008:
        return None
    p = np.linalg.solve(lhs + np.eye(3) * np.trace(lhs) * 0.001, rhs)
    predicted = np.sum((g.T @ p) ** 2 * w.ravel()) / n
    return 0.82 * p, float(error - 0.3 * predicted)


def _fine(x, y, v, u, start):
    """Recenter on integer sites to avoid successively interpolating the input."""
    v, u = ndi.minimum_filter(v, 3), ndi.minimum_filter(u, 3)
    q = np.rint(start).astype(int)
    lo = CENTER - SPAN
    hi = CENTER + SPAN + 1
    a = (slice(lo, hi),) * 3
    choices = []
    for _ in range(3):
        b = tuple(slice(lo + j, hi + j) for j in q)
        step = _increment(_SMALL * v[a] * u[b], x[a], y[b])
        if step is None:
            return None
        p, error = step
        shifted = q + p
        if np.max(abs(shifted - start)) > 1.75:
            return None
        choices.append((error, shifted))
        if np.max(abs(p)) <= 0.65:
            break
        q = np.rint(shifted).astype(int)
    return min(choices, key=lambda z: z[0])[1]


def match(a, b):
    """Return a JSON-safe measurement. Ignore shifts unless status is ok."""
    x, v = _texture(a)
    y, u = _texture(b)
    left = _WINDOW * v[_BOX]
    right = _WINDOW * u[_BOX]
    result = {"status": "support", "shift": [0.0] * 3, "peak": None, "gap": None, "refined": False}
    if min(left.sum(), right.sum()) < 1500:
        return result
    score = _scores(x[_BOX], y[_BOX], left, right)
    if score is None or not np.isfinite(score).any():
        return result
    i = np.array(np.unravel_index(score.argmax(), score.shape))
    top = float(score[tuple(i)])
    result["peak"] = top
    d = i - SEARCH
    if top < 0.38:
        return {**result, "status": "weak"}
    if abs(d).max() >= SEARCH:
        return {**result, "status": "edge"}
    rest = score.copy()
    rest[tuple(slice(max(0, j - 2), j + 3) for j in i)] = -np.inf
    if not np.isfinite(rest).any():
        return result
    gap = top - float(rest.max())
    result["gap"] = gap
    if gap < 0.04:
        return {**result, "status": "ambiguous"}
    initial = d + _fraction(score, i)
    refined = _fine(x, y, v, u, initial)
    displacement = initial if refined is None else refined
    result.update(status="ok", shift=displacement[::-1].tolist(), refined=refined is not None)
    return result


def _influence(shifts, active):
    """Downweight a control that disagrees with most of its immediate neighbors."""
    w = active.astype(float)
    for row, col in zip(*np.nonzero(active), strict=True):
        sel = np.s_[max(0, row - 1) : row + 2, max(0, col - 1) : col + 2]
        neighbors = shifts[sel][active[sel]]
        if len(neighbors) < 4:
            continue
        center = np.median(neighbors, axis=0)
        # Allow a smooth gradient or a coherent change across several controls.
        scale = max(1.5, 3 * np.median(np.linalg.norm(neighbors - center, axis=1)))
        distance = np.linalg.norm(shifts[row, col] - center)
        if distance > scale:
            w[row, col] = (scale / distance) ** 4
    return w


def _basis(n, step):
    u = np.arange((n - 1) * step + 1, dtype=float) / step
    t = np.abs(u[:, None] - np.arange(n))
    m = np.where(t < 1, (4 - 6 * t**2 + 3 * t**3) / 6, np.maximum(2 - t, 0) ** 3 / 6)
    return m / m.sum(1, keepdims=True)


def interpolate(shifts, active, step):
    """Smooth XYZ corrections with a cubic B-spline on the original UV grid.

    No extrapolation beyond two lattice intervals. If less than a fifth of
    the usual weight remains, fade back to the supplied correspondence.
    """
    y = np.asarray(shifts, float)
    ok = np.asarray(active)
    if (
        y.ndim != 3
        or y.shape[2] != 3
        or ok.shape != y.shape[:2]
        or ok.dtype != bool
        or not (2 <= min(ok.shape) <= max(ok.shape) <= 65)
        or type(step) is not int
        or not 1 <= step <= 128
        or step * (max(ok.shape) - 1) > 1024
        or not (np.abs(y) <= 16).all()
    ):
        raise ValueError("Expected a bounded rectangular lattice of XYZ corrections")
    w = _influence(y, ok)
    a, b = (_basis(size, step) for size in ok.shape)
    mass = a @ w @ b.T
    values = [a @ (w * component) @ b.T for component in y.transpose(2, 0, 1)]
    return np.stack(values, axis=-1) / np.maximum(mass[..., None], 0.20)


def apply(fine, correction, linear, shape, pitch):
    """Keep every original quad and bound changes to corresponding edge vectors.

    If the requested motion would violate these conditions anywhere, reduce
    the entire patch together. A scale of zero leaves the supplied grid intact.
    """
    from .render import _quads

    y = np.asarray(fine, np.float32)
    d = np.asarray(correction, float)
    a = np.asarray(linear, float)
    size = np.asarray(shape)
    if (
        y.shape != d.shape
        or y.ndim != 3
        or y.shape[-1] != 3
        or min(y.shape[:2]) < 2
        or a.shape != (3, 3)
        or not np.isfinite(a).all()
        or abs(np.linalg.det(a)) < 1e-8
        or size.shape != (3,)
        or size.dtype.kind not in "iu"
        or (size <= 0).any()
        or not np.isfinite(pitch)
        or pitch <= 0
        or not (np.abs(d) <= 16.000001).all()
    ):
        raise ValueError("Invalid surface transfer")

    def valid(g):
        return (g >= 0).all() and (g < size[::-1]).all() and _quads(g, pitch)[0].all()

    if not valid(y):
        raise ValueError("Expected a complete in-bounds fine grid")
    lengths = [np.linalg.norm(np.diff(y, axis=i), axis=-1) for i in (0, 1)]
    if any((v <= 0).any() for v in lengths):
        raise ValueError("Zero-length edge")
    update = d @ a.T
    for gain in (1.0, 0.5, 0.25, 0.125, 0.0625):
        moved = (y + gain * update).astype(np.float32)
        if valid(moved) and all(
            np.all(np.linalg.norm(np.diff(moved - y, axis=i), axis=-1) <= 0.25 * lengths[i])
            for i in (0, 1)
        ):
            return moved, gain
    return y.copy(), 0.0
