"""Correct a complete region of a paired tifxyz surface from sparse CT samples.

The coarse and fine grids must share a UV parameterization. The matrix maps
coarse XYZ vectors to fine XYZ vectors. The initial fine grid supplies the
position at each vertex, so we never treat a spline as an affine map.
"""

from __future__ import annotations

import math

import numpy as np

from . import _relocate, _rim_sample


def controls(shape, step):
    """Return row-major UV indices including the four corners."""
    if (
        len(shape) != 2
        or type(step) is not int
        or not 1 <= step <= 128
        or not all(
            type(n) is int and step <= n - 1 <= min(64 * step, 1024) and (n - 1) % step == 0
            for n in shape
        )
    ):
        raise ValueError("Expected whole control intervals along both axes")
    return [(i, j) for i in range(0, shape[0], step) for j in range(0, shape[1], step)]


def observe(fixed, moving, x, y, linear, level):
    """Sample one control, retaining the two source digests for replay."""
    a, ap = _rim_sample.patch(fixed, x, np.eye(3), 0)
    b, bp = _rim_sample.patch(moving, y, linear, level)
    return {"result": _relocate.match(a, b), "source": {"a": ap, "b": bp}}, {"a": a, "b": b}


def correct(fine, step, linear, scan_shape, pitch, samples):
    """Apply only matched controls. An entirely unsupported patch stays put."""
    points = controls(fine.shape[:2], step)
    if len(points) != len(samples) or not math.isfinite(pitch) or pitch <= 0:
        raise ValueError("Wrong control count or pitch")
    dims = tuple((n - 1) // step + 1 for n in fine.shape[:2])
    shifts = np.asarray([s["shift"] for s in samples], float)
    if shifts.shape != (len(samples), 3):
        raise ValueError("Invalid control shape")
    ok = np.asarray([s["status"] == "ok" for s in samples])
    field = _relocate.interpolate(shifts.reshape(*dims, 3), ok.reshape(dims), step)
    moved, gain = _relocate.apply(fine, field, linear, scan_shape, pitch)
    return moved, {"matched": int(ok.sum()), "controls": len(points), "gain": gain}
