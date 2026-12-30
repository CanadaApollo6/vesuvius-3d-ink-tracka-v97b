"""Estimate a residual displacement from the outer tissue of two registered CT crops.

Inputs are uint8 in ZYX order, already resampled at a shared physical pitch.
The returned XYZ displacement is added to the moving center in fixed axes.
The central 49³ voxels of both inputs have no influence on the estimate.
"""

from __future__ import annotations

import numpy as np
from scipy import fft
from scipy import ndimage as ndi

SIDE = 80
SEARCH = 11
INNER = 28
OUTER = 34
FILTER = 3
MIN_SAMPLES = 4096
MIN_CORRELATION = 0.40
MIN_GAP = 0.05

_R = abs(np.arange(SIDE) - SIDE // 2)
_DISTANCE = np.maximum(np.maximum(_R[:, None, None], _R[None, :, None]), _R[None, None, :])
_BAND = (_DISTANCE >= INNER) & (_DISTANCE <= OUTER)
_INDEX = np.arange(-SEARCH, SEARCH + 1) % SIDE
_CUT = np.ix_(_INDEX, _INDEX, _INDEX)
_OFFSETS = np.mgrid[-1:2, -1:2, -1:2].reshape(3, -1).T
_X, _Y, _Z = _OFFSETS.T
_FIT = np.linalg.pinv(
    np.column_stack([np.ones(27), _OFFSETS, _OFFSETS**2 / 2, _X * _Y, _X * _Z, _Y * _Z])
)


def features(a):
    """Zero is missing CT. Discard the entire filter footprint around a hole."""
    if not isinstance(a, np.ndarray) or a.shape != (SIDE,) * 3 or a.dtype != np.uint8:
        raise ValueError("Expected 80 × 80 × 80 uint8 CT samples")
    # Blank the center explicitly, so it cannot influence a future filter by accident.
    exterior = np.where(_DISTANCE >= INNER - FILTER, a, np.uint8(0))
    valid = _BAND & ndi.minimum_filter(exterior > 0, size=2 * FILTER + 1)
    texture = exterior - ndi.gaussian_filter(exterior, 1.2, radius=FILTER, output=np.float32)
    return texture * valid, valid.astype(np.float32)


def correlations(a, w, b, v):
    """Pearson correlation at every shift using only the intersection at that shift."""

    # Nonzero support spans 69 samples. No wrapped pair can contribute within ±11.
    def trans(x):
        return fft.rfftn(x, workers=1)

    def dot(x, y):
        return fft.irfftn(x.conj() * y, workers=1)[_CUT].astype(np.float64)

    left, right, u, t = map(trans, (a, b, w, v))
    count = np.rint(dot(u, t)).astype(np.int32)
    n = np.maximum(count, 1)
    sx, sy = dot(left, t), dot(u, right)
    xx = dot(trans(a * a), t) - sx * sx / n
    yy = dot(u, trans(b * b)) - sy * sy / n
    xy = dot(left, right) - sx * sy / n
    usable = (count >= MIN_SAMPLES) & (xx >= n) & (yy >= n)
    result = np.full(count.shape, -np.inf)
    corr = xy[usable] / np.sqrt(xx[usable] * yy[usable])
    result[usable] = np.clip(corr, -1.0, 1.0)
    return result, count


def _fraction(field, i):
    """Only use a well-defined local maximum within the fitted 3³ neighborhood."""
    scores = field[tuple((_OFFSETS + i).T)]
    if np.isfinite(scores).all():
        coeff = _FIT @ scores
        h = np.diag(coeff[4:7])
        h[0, 1], h[0, 2], h[1, 2] = coeff[7:]
        h += np.triu(h, 1).T
        if np.linalg.eigvalsh(h)[-1] < -1e-5:
            step = np.linalg.solve(h, -coeff[1:4])
            if np.max(abs(step)) < 0.9:
                return step
    return np.zeros(3)


def match(fixed, moving):
    """Propose a correction, or keep the existing center with a reason for abstention."""
    field, count = correlations(*features(fixed), *features(moving))
    pos = np.unravel_index(field.argmax(), field.shape)
    center = (SEARCH,) * 3
    result = {
        "status": "empty",
        "shift": [0.0] * 3,
        "peak": None,
        "prior": float(field[center]) if np.isfinite(field[center]) else None,
        "samples": 0,
        "gap": None,
    }
    peak = float(field[pos])
    if not np.isfinite(peak):
        return result
    result.update(peak=peak, samples=int(count[pos]))
    rest = field.copy()
    rest[tuple(slice(max(0, k - 2), k + 3) for k in pos)] = -np.inf
    runner_up = float(rest.max())
    if np.isfinite(runner_up):
        result["gap"] = peak - runner_up
    i = np.array(pos)
    delta = i - SEARCH
    if np.max(abs(delta)) == SEARCH:
        result["status"] = "edge"
    elif peak < MIN_CORRELATION:
        result["status"] = "weak"
    elif result["gap"] is None or result["gap"] < MIN_GAP:
        result["status"] = "ambiguous"
    else:
        result["status"] = "ok"
        result["shift"] = (delta + _fraction(field, i))[::-1].tolist()
    return result
