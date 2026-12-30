"""Share a bounded set of native CT chunks between sheet tracers."""
import hashlib
import math
from collections import OrderedDict

import numpy as np

from .volume import ChunkStore, _triple


class TraceLevel(ChunkStore):
    """Villa's read_region uses ZYX. Fail on gaps instead of inferring through fill."""

    def __init__(self, level, *, z_stop=None, workers=4):
        super().__init__(level, workers=workers, max_bytes=350_000_000)
        self.z_stop = self.shape[0] if z_stop is None else z_stop
        if type(self.z_stop) is not int or not 0 < self.z_stop <= self.shape[0]:
            raise ValueError("Invalid exclusive Z limit")
        self._limit = min(2048, (512 << 20) // math.prod(self.chunks))
        self._blocks = OrderedDict()
        self.used = {}

    def clear(self):
        """Drop cached CT while retaining the record of samples used."""
        with self._lock:
            self._blocks.clear()

    def chunk(self, idx):
        index = _triple(idx, "index")
        if min((index[0]+1)*self.chunks[0], self.shape[0]) > self.z_stop:
            raise ValueError("CT block crosses the Z limit")
        with self._lock:
            if index in self._blocks:
                self._blocks.move_to_end(index)
                return self._blocks[index]
        value = super().chunk(index)
        key = "/".join(map(str, index))
        if value is None:
            raise ValueError(f"Missing CT block {key}")
        value.flags.writeable = False
        digest = hashlib.sha256(value).hexdigest()
        with self._lock:
            if self.used.setdefault(key, digest) != digest:
                raise ValueError(f"Changed CT block {key}")
            self._blocks[index] = value
            if len(self._blocks) > self._limit:
                self._blocks.popitem(last=False)
        return value

    def read_region(self, origin, size):
        """Require an in-bounds box and check whole chunk support before I/O."""
        lo = np.asarray(_triple(origin, "origin"))
        size = np.asarray(_triple(size, "size"))
        if (lo < 0).any() or (size <= 0).any() or (size > self.shape - lo).any():
            raise ValueError("CT box outside scan")
        hi = lo + size
        dz = self.chunks[0]
        if min(((hi[0]-1)//dz+1)*dz, self.shape[0]) > self.z_stop:
            raise ValueError("CT box needs a block above the Z limit")
        return self.crop(lo[::-1], hi[::-1])
