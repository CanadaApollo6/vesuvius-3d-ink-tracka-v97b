"""One bit per sample for level-1 masks that contain only 0 and 255."""

import math
from typing import NamedTuple

import numpy as np

from .volume import ChunkStore, _triple


def _pack(a):
    # A uint8 sum reaches this upper bound iff every nonzero value is 255.
    if int(a.sum(dtype=np.uint64)) != 255 * np.count_nonzero(a):
        raise ValueError("Packing requires 0 and 255 only. Use ordinary tracing for soft masks.")
    return np.packbits(a, axis=2, bitorder="little")


def _spans(lo, hi, step):
    while lo < hi:
        end = min(hi, (lo // step + 1) * step)
        yield lo, end
        lo = end


class PackedMask(NamedTuple):
    """Logical ZYX shape and rows of bits along X, least significant bit first.

    Build with from_array or from_store. Keep bits unchanged during tracing.
    """

    shape: tuple[int, int, int]
    bits: np.ndarray

    @classmethod
    def from_array(cls, a):
        """Pack a uint8 ZYX mask, rejecting intermediate values."""
        if a.dtype != np.uint8 or a.ndim != 3 or min(a.shape) <= 0:
            raise ValueError("Expected a nonempty three-dimensional uint8 mask")
        return cls(a.shape, _pack(a))

    @classmethod
    def from_store(cls, source: ChunkStore, start, stop):
        """Pack an in-bounds half-open XYZ crop, one row of chunks at a time."""
        lo = _triple(start, "start")
        hi = _triple(stop, "stop")
        if not all(0 <= a < b <= n for a, b, n in zip(lo, hi, source.shape[::-1])):
            raise ValueError("Expected a nonempty box inside the mask volume")
        x, y, z = (b - a for a, b in zip(lo, hi))
        if math.prod((z, y, x)) > source.max_bytes:
            raise MemoryError("Unpacked mask exceeds the input crop budget")
        bits = np.empty((z, y, (x + 7) // 8), np.uint8)
        # Keep full X rows together, even for unaligned crops and odd chunk widths.
        for a, b in _spans(lo[2], hi[2], source.chunks[0]):
            for c, d in _spans(lo[1], hi[1], source.chunks[1]):
                block = source.crop((lo[0], c, a), (hi[0], d, b))
                bits[a - lo[2] : b - lo[2], c - lo[1] : d - lo[1]] = _pack(block)
                del block
        return cls((z, y, x), bits)

    def validate(self):
        """Check the packed storage before passing it to bounds-unchecked kernels."""
        if len(self.shape) != 3 or any(type(v) is not int or v <= 0 for v in self.shape):
            raise ValueError("Invalid packed mask shape")
        z, y, x = self.shape
        if self.bits.dtype != np.uint8 or self.bits.shape != (z, y, (x + 7) // 8):
            raise ValueError("Packed buffer does not match the mask shape")

    def near_seed(self, z, y, x):
        """Return the same 5×5×5 seed neighborhood test as for an unpacked mask."""
        left = (x - 2) // 8
        block = self.bits[z - 2 : z + 3, y - 2 : y + 3, left : (x + 2) // 8 + 1]
        start = x - 2 - 8 * left
        return np.unpackbits(block, axis=2, bitorder="little")[:, :, start : start + 5].any()
