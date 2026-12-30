"""Bound the chunk lookup to a patch, even on a very large native scan."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Window:
    origin: tuple[int, int, int]  # chunk coordinates, ZYX
    shape: tuple[int, int, int]  # voxels, ZYX
    chunks: tuple[int, int, int]

    def local(self, xyz):
        """Shift by whole chunks using float64, without regridding."""
        return np.asarray(xyz, float) - (np.array(self.origin) * self.chunks)[::-1]

    def global_keys(self, keys):
        keys = np.asarray(keys)
        if keys.ndim != 2 or keys.shape[1] != 3 or keys.dtype.kind not in "iu":
            raise ValueError("Expected ZYX chunk indices")
        if not ((keys >= 0) & (keys <= (np.asarray(self.shape) - 1) // self.chunks)).all():
            raise ValueError("Outside chunk window")
        return keys + self.origin


def cover(volume, grids, depth):
    """Cover all trilinear samples within depth voxels of any complete input quad."""
    shape = np.asarray(volume.shape)
    chunks = np.asarray(volume.chunks)
    if (
        shape.shape != (3,)
        or chunks.shape != (3,)
        or (shape <= 0).any()
        or (chunks <= 0).any()
        or shape.dtype.kind not in "iu"
        or chunks.dtype.kind not in "iu"
        or type(depth) is not int
        or depth < 0
    ):
        raise ValueError("Invalid volume or depth")
    left = np.full(3, np.inf)
    right = np.full(3, -np.inf)
    for g in grids:
        if g.ndim != 3 or g.shape[-1] != 3 or min(g.shape[:2]) < 2 or not np.isfinite(g).all():
            raise ValueError("Expected complete finite grids")
        left = np.minimum(left, g.min(axis=(0, 1))[::-1] - depth)
        right = np.maximum(right, g.max(axis=(0, 1))[::-1] + depth)
    if (left > right).any() or (left < 0).any() or (right >= shape - 1).any():
        raise ValueError("Grid plus interpolation support outside scan")
    origin = np.floor(left).astype(int) // chunks
    stop = np.floor(right).astype(int) + 2
    return Window(
        tuple(origin.tolist()), tuple((stop - origin * chunks).tolist()), tuple(chunks.tolist())
    )
