"""Estimate local sheet normals at stride eight directly from packed recto bits.

At a single papyrus wall, intensity gradients change sign across the ridge.
Their outer products agree. Averaging these products also lets the principal
direction survive short gaps and the jagged edges of a thresholded mask.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange
from scipy import ndimage as ndi

TURNS_PER_CELL = 0.56


@njit(cache=True, parallel=True)
def _pool(bits):
    """Count active voxels in disjoint 2x2x2 cells, high X bit first."""
    z, y, x = bits.shape
    out = np.empty((z // 2, y // 2, 4 * x), np.uint8)
    for k in prange(z // 2):
        for j in range(y // 2):
            for i in range(x):
                a = bits[2 * k, 2 * j, i]
                b = bits[2 * k, 2 * j + 1, i]
                c = bits[2 * k + 1, 2 * j, i]
                d = bits[2 * k + 1, 2 * j + 1, i]
                for r in range(4):
                    total = 0
                    for byte in (a, b, c, d):
                        pair = (byte >> (2 * r)) & 3
                        total += (pair & 1) + (pair >> 1)
                    out[k, j, i * 4 + 3 - r] = total
    return out


@njit(cache=True, inline="always")
def _smooth(h, k, j, i, p, q):
    """Separable three-tap smoothing perpendicular to a central difference."""
    z, y, x = p
    v, w, u = q
    t = 0.196
    b = 1 - 2 * t
    return (
        b * b * h[k, j, i]
        + t
        * b
        * (
            h[k + z, j + y, i + x]
            + h[k - z, j - y, i - x]
            + h[k + v, j + w, i + u]
            + h[k - v, j - w, i - u]
        )
        + t
        * t
        * (
            h[k + z + v, j + y + w, i + x + u]
            + h[k + z - v, j + y - w, i + x - u]
            + h[k - z + v, j - y + w, i - x + u]
            + h[k - z - v, j - y - w, i - x - u]
        )
    )


@njit(cache=True, parallel=True)
def _tensors(h):
    """Accumulate six distinct matrix entries per field cell, skipping incomplete stencils."""
    z_axis = (1, 0, 0)
    y_axis = (0, 1, 0)
    x_axis = (0, 0, 1)
    z, y, x = h.shape
    out = np.empty((6, z // 4, y // 4, x // 4), np.float32)
    for k in prange(z // 4):
        for j in range(y // 4):
            for i in range(x // 4):
                zz = yy = xx = zy = zx = yx = 0.0
                for a in range(max(4 * k, 1), min(4 * k + 4, z - 1)):
                    for b in range(max(4 * j, 1), min(4 * j + 4, y - 1)):
                        for c in range(max(4 * i, 1), min(4 * i + 4, x - 1)):
                            dz = _smooth(h, a + 1, b, c, y_axis, x_axis) - _smooth(
                                h, a - 1, b, c, y_axis, x_axis
                            )
                            dy = _smooth(h, a, b + 1, c, z_axis, x_axis) - _smooth(
                                h, a, b - 1, c, z_axis, x_axis
                            )
                            dx = _smooth(h, a, b, c + 1, z_axis, y_axis) - _smooth(
                                h, a, b, c - 1, z_axis, y_axis
                            )
                            zz += dz * dz
                            yy += dy * dy
                            xx += dx * dx
                            zy += dy * dz
                            zx += dx * dz
                            yx += dx * dy
                out[0, k, j, i], out[1, k, j, i], out[2, k, j, i] = zz, yy, xx
                out[3, k, j, i], out[4, k, j, i], out[5, k, j, i] = zy, zx, yx
    return out


@njit(cache=True, parallel=True)
def _directions(t, y0, x0, cy, cx):
    out = np.empty((4, *t.shape[1:]), np.float32)
    for k in prange(t.shape[1]):
        for j in range(t.shape[2]):
            ry = y0 + 8 * j - cy[k]
            for i in range(t.shape[3]):
                rx = x0 + 8 * i - cx[k]
                a, b, c = t[0, k, j, i], t[1, k, j, i], t[2, k, j, i]
                d, e, f = t[3, k, j, i], t[4, k, j, i], t[5, k, j, i]
                # Start power iteration on the strongest coordinate axis.
                z = y = x = 0.0
                if a >= b and a >= c:
                    z = 1.0
                elif b >= c:
                    y = 1.0
                else:
                    x = 1.0
                for _ in range(6):
                    u = z * a + y * d + x * e
                    v = z * d + y * b + x * f
                    w = z * e + y * f + x * c
                    length = max(1e-9, math.sqrt(u * u + v * v + w * w))
                    z, y, x = u / length, v / length, w / length
                sign = 1.0 if ry * y + rx * x >= 0 else -1.0
                out[0, k, j, i] = z * sign
                out[1, k, j, i] = y * sign
                out[2, k, j, i] = x * sign
                # Map isotropic to zero and rank-one to one. Downweight weak evidence.
                confidence = max(0.0, 1.5 * length / max(2.0, a + b + c) - 0.5) * min(
                    1.0, length / 48.0
                )
                out[3, k, j, i] = (
                    TURNS_PER_CELL if np.float32(confidence) >= np.float32(0.20) else 0.0
                )
    return out


def gather(bits, y0, x0, cy, cx):
    tensors = _tensors(_pool(bits))
    for component in tensors:
        ndi.gaussian_filter(component, 1.0, output=component)
    return _directions(tensors, y0, x0, cy, cx)
