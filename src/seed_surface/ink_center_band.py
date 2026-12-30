"""Test a narrow fitted-sheet response inside single CT cubes.

The stored prediction remains a lower bound at each voxel. The added
signal uses the same fitted sheets and the same two frozen ink readers.
"""

import numpy as np
from numba import njit


@njit(cache=True)
def _extend(out, basis, height, prob, conf):
    side = len(out)
    m = side // 2
    for z in range(side):
        for y in range(side):
            for x in range(side):
                if out[z, y, x] >= 153:
                    continue
                xx, yy, zz = x - m, y - m, z - m
                i = xx * basis[1, 0] + yy * basis[1, 1] + zz * basis[1, 2] + m
                j = xx * basis[0, 0] + yy * basis[0, 1] + zz * basis[0, 2] + m
                if i < 0 or j < 0 or i >= side - 1 or j >= side - 1:
                    continue
                t = xx * basis[2, 0] + yy * basis[2, 1] + zz * basis[2, 2]
                v, u = int(i), int(j)
                a, b = i - v, j - u
                best = 0.0
                for k in range(height.shape[2]):
                    if abs(t - height[v, u, k]) > 11:
                        continue
                    delta = abs(
                        t - (1 - a) * ((1 - b) * height[v, u, k] + b * height[v, u + 1, k])
                        - a * ((1 - b) * height[v + 1, u, k] + b * height[v + 1, u + 1, k])
                    )
                    if delta >= 3:
                        continue
                    ink = (1 - a) * ((1 - b) * prob[v, u, k] + b * prob[v, u + 1, k]) + a * (
                        (1 - b) * prob[v + 1, u, k] + b * prob[v + 1, u + 1, k]
                    )
                    support = min(1.0, 4.0 * conf[v, u, k])
                    best = max(best, ink * support * 0.6 * min(1.0, (3 - delta) / 1.5))
                value = int(np.float32(best) * np.float32(255) + np.float32(0.5))
                if value > out[z, y, x]:
                    out[z, y, x] = value
    return out


def complete(original, basis, height, probability, confidence):
    """Return a corrected ZYX cube. The ink probabilities are already rescaled."""
    if (original.ndim != 3 or original.shape != (len(original),) * 3
            or original.dtype != np.uint8 or len(original) < 2 or basis.shape != (3, 3)
            or height.ndim != 3 or height.shape[1:] != original.shape[1:]
            or probability.shape != height.shape or confidence.shape != height.shape):
        raise ValueError("Expected matching cubic prediction and sheet arrays")
    if (any(not np.isfinite(a).all() for a in (basis, height, probability, confidence))
            or any(((a < 0) | (a > 1)).any() for a in (probability, confidence))):
        raise ValueError("Expected finite sheet scores in [0,1]")
    # Keep the heights at one projected pixel adjacent for the inner loop.
    fields = (np.ascontiguousarray(np.moveaxis(a, 0, 2)) for a in (height, probability, confidence))
    return _extend(original.copy(), basis, *fields)
