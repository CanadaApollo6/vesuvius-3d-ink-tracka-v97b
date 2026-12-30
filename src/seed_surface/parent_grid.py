"""Recover a parent tifxyz grid after fourfold bilinear enlargement.

Only use on a full, uncropped resize with half-pixel centering. Check the
forward error and scan bounds before using the result for CT sampling.
"""

from __future__ import annotations

import numpy as np


def _shape(grid):
    if (
        grid.ndim != 3
        or grid.shape[-1] != 3
        or min(grid.shape[:2]) < 8
        or any(n % 4 for n in grid.shape[:2])
    ):
        raise ValueError("Need a full 4H by 4W by 3 mesh")
    return grid.shape[0] // 4, grid.shape[1] // 4


def _present(a):
    return np.isfinite(a).all(-1) & (a >= 0).all(-1) & (a > 0).any(-1)


def recover4(dense):
    """Return float32 nodes. A missing entry invalidates its four-by-four block.

    The two centers on either side of the node lie at 1/8 and 3/8 of
    the incident edge. On each side extrapolate the line back to zero
    using 1.5 times the near value minus 0.5 times the far value. Average
    the two extrapolations and apply the same operator on the other axis.
    """
    h, w = _shape(dense)
    weights = np.array([-1, 3, 3, -1], float) / 4
    out = np.full((h, w, 3), -1, np.float32)
    for start in range(0, h, 32):
        row = dense[start * 4 : (start + 32) * 4].reshape(-1, 4, w, 4, 3)
        ok = _present(row).all((1, 3))
        v = row.transpose(0, 2, 1, 3, 4)[ok]
        out[start : start + len(row)][ok] = np.einsum("nabk,a,b->nk", v, weights, weights)
    return out


def verify4(dense, parent):
    """Count reconstructed interior samples and return their worst error in voxels."""
    if _shape(dense) + (3,) != parent.shape:
        raise ValueError("Incompatible parent mesh")
    good = _present(parent)
    valid = good[:-1, :-1] & good[1:, :-1] & good[:-1, 1:] & good[1:, 1:]
    if not valid.any():
        raise ValueError("No complete cells")
    p = parent.astype(float, copy=False)
    worst = 0.0
    for start in range(0, len(valid), 64):
        r, c = np.nonzero(valid[start : start + 64])
        if not len(r):
            continue
        r += start
        for i in range(4):
            u = (i + 0.5) / 4
            left = (1 - u) * p[r, c] + u * p[r + 1, c]
            right = (1 - u) * p[r, c + 1] + u * p[r + 1, c + 1]
            for j in range(4):
                v = (j + 0.5) / 4
                target = dense[4 * r + i + 2, 4 * c + j + 2]
                if not _present(target).all():
                    raise ValueError("Hole inside reconstructed cell")
                error = np.linalg.norm((1 - v) * left + v * right - target, axis=1)
                worst = max(worst, float(error.max()))
    return 16 * int(valid.sum()), worst
