"""Sample matched CT lattices in coarse voxel units at arbitrary sub-voxel centers."""

from __future__ import annotations

import hashlib

import numpy as np
from scipy import ndimage as ndi

from . import _rim


def bounds(center, linear, level, side=_rim.SIDE):
    """Use XYZ voxel centers. Resulting integer bounds include the interpolation stencil."""
    x = np.asarray(center, dtype=np.float64)
    m = np.asarray(linear, dtype=np.float64)
    if (
        x.shape != (3,)
        or m.shape != (3, 3)
        or not np.isfinite(x).all()
        or not np.isfinite(m).all()
        or type(level) is not int
        or not 0 <= level <= 5
        or type(side) is not int
        or not 2 <= side <= 256
    ):
        raise ValueError("Invalid CT lattice")
    scale = 1 << level
    origin = (x + 0.5) / scale - 0.5
    matrix = m / scale
    start = origin - matrix.sum(axis=1) * (side // 2)
    low = start + np.minimum(matrix, 0).sum(axis=1) * (side - 1)
    high = start + np.maximum(matrix, 0).sum(axis=1) * (side - 1)
    if not (np.all(low >= 0) and np.all(high < 2**31)):
        raise ValueError("Outside scan")
    lo = np.floor(low).astype(int)
    hi = np.ceil(high).astype(int) + 1
    if (hi - lo > 384).any() or np.prod(hi - lo) > 24 << 20:
        raise ValueError("Unexpected CT footprint")
    return lo, hi, start - lo, matrix


def resample(a, origin, matrix, side):
    if a.ndim != 3 or a.dtype != np.uint8:
        raise ValueError("Invalid uint8 CT block")

    def sample(x):
        return ndi.affine_transform(
            x,
            matrix[::-1, ::-1],
            offset=origin[::-1],
            output_shape=(side,) * 3,
            output=np.float32,
            order=1,
            mode="nearest",
        )

    view = sample(a)
    if not a.all():
        view[sample(a > 0) < 1 - 1e-6] = 0
    return np.rint(view).astype(np.uint8)


def patch(volume, xyz, linear, level):
    lo, hi, offset, matrix = bounds(xyz, linear, level)
    if (hi > volume.shape[::-1]).any():
        raise ValueError("Outside scan")
    lower, upper = lo.tolist(), hi.tolist()
    raw = volume.crop(tuple(lower), tuple(upper))
    if raw.shape != tuple((hi - lo)[::-1]):
        raise ValueError("Wrong crop shape")
    proof = {
        "url": volume.location,
        "level": level,
        "start": lower,
        "stop": upper,
        "sha": hashlib.sha256(np.ascontiguousarray(raw)).hexdigest(),
    }
    return resample(raw, offset, matrix, _rim.SIDE), proof
