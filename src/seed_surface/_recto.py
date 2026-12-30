"""Expose thin recto slabs without keeping the expanded binary volume in RAM."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PackedRecto:
    """Store bits along X. Only the ZYX slab slices used by ridge_samples are needed."""

    bits: np.ndarray
    dtype = np.dtype(np.uint8)

    @property
    def shape(self):
        z, y, b = self.bits.shape
        return z, y, 8 * b

    @classmethod
    def read(cls, store, start, stop, *, target_bytes=512 << 20):
        """Hash raw ZYX in order. Read complete layers of chunks, clipping at the box."""
        x0, y0, z0 = map(int, start)
        x1, y1, z1 = map(int, stop)
        width, height = x1 - x0, y1 - y0
        if width % 8 or min(width, height, z1 - z0) <= 0:
            raise ValueError("Expected positive extents and a width divisible by eight")
        bits = np.empty((z1 - z0, height, width // 8), dtype=np.uint8)
        depth = store.chunks[0]
        count = max(1, target_bytes // (depth * width * height))
        digest = hashlib.sha256()
        z = z0
        while z < z1:
            end = min(z1, (z // depth + count) * depth)
            raw = store.crop((x0, y0, z), (x1, y1, end))
            digest.update(raw)
            bits[z - z0 : end - z0] = np.packbits(raw, axis=2)
            del raw
            z = end
        return cls(bits), digest.hexdigest()

    def __getitem__(self, index):
        z, y, x = index
        # A four-voxel X slab can straddle bytes. Decode only the touched bytes.
        first, limit = x.start // 8, (x.stop + 7) // 8
        part = np.unpackbits(self.bits[z, y, first:limit], axis=2)
        return part[..., x.start - 8 * first : x.stop - 8 * first]
