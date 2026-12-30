"""Stream independent CT cubes into one resumable, native-coordinate Zarr v2 array.

A tile is an *output* chunk, aligned to the global stride. A cube is a model
input. Each tile receives up to eight cubes, including at physical boundaries.
No cube sees the predictions, origin or clipping box of another.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile

import numcodecs
import numpy as np

from ._ink_strips import StripCache
from .volume import GIB, _triple

BLENDS = ("mean", "nonzero")


def check_blend(blend):
    if blend not in BLENDS:
        raise ValueError(f"Unknown ink blend {blend!r}")
    return blend


@dataclass(frozen=True)
class Grid:
    side: int = 192
    stride: int = 128
    border: int = 16

    def __post_init__(self):
        s, t, b = _triple((self.side, self.stride, self.border), "window")
        if t <= 0 or b < 0 or not t + 2 * b < s <= 2 * t:
            raise ValueError("Require positive ramp width and at most two contributions per axis")

    def weights(self):
        """Separable partition of unity, centered on voxels."""
        r = np.arange(self.side, dtype=np.float32) + 0.5
        overlap = self.side - self.stride - 2 * self.border
        return np.clip((np.minimum(r, self.side - r) - self.border) / overlap, 0, 1)


def bounds(shape, box):
    extent = _triple(shape, "shape")[::-1]
    if box is None:
        box = ((0, 0, 0), extent)
    lo, hi = (_triple(q, "coordinate") for q in box)
    if any(not 0 <= a < b <= s for a, b, s in zip(lo, hi, extent)):
        raise ValueError(f"Invalid half-open XYZ box {lo} to {hi} for extent {extent}")
    return lo, hi


def _atomic(path, blob):
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        tmp = Path(file.name)
        try:
            file.write(blob)
            file.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def _save(path, info):
    _atomic(path, json.dumps(info, sort_keys=True, indent=2, allow_nan=False).encode())


def _room(dest, reserve, needed):
    if shutil.disk_usage(dest).free < reserve + needed:
        raise OSError("Insufficient free space above the output reserve")


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").digest()


class _Writer:
    def __init__(self, dest, db, codec, reserve):
        self.dest = dest
        self.db = db
        self.codec = codec
        self.reserve = reserve

    def _path(self, index):
        return self.dest / ".".join(map(str, index))

    def valid(self, index):
        path = self._path(index)
        row = self.db.execute("SELECT digest FROM chunks WHERE name=?", (path.name,)).fetchone()
        if row is None:
            return False
        if row[0] is None:
            return not path.exists()
        return path.is_file() and _digest(path) == row[0]

    def put(self, index, values):
        path = self._path(index)
        _room(self.dest, self.reserve, 2 * values.nbytes + (1 << 20))
        digest = None
        if values.any():
            data = self.codec.encode(values)
            digest = hashlib.sha256(data).digest()
            _atomic(path, data)
        else:
            path.unlink(missing_ok=True)
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO chunks VALUES (?,?)", (path.name, digest))


@contextmanager
def _store(dest, shape, box, grid, identity, reserve, blend):
    # Directory locking is local to the writer. The reader just needs a Zarr v2 implementation.
    import fcntl

    codec = numcodecs.Blosc(cname="zstd", clevel=2, shuffle=0)
    spec = {
        "zarr_format": 2,
        "shape": list(shape),
        "chunks": [grid.stride] * 3,
        "compressor": codec.get_config(),
        "order": "C",
        "filters": None,
        "fill_value": 0,
        "dtype": "|u1",
        "dimension_separator": ".",
    }
    info = {
        "writer": "seed_surface.ink_tiles/1",
        "identity": identity,
        "grid": asdict(grid),
        "box_xyz": box,
        "axes": ["z", "y", "x"],
        "value": "ink probability times 255",
    }
    # Preserve old receipts, which applied the mean and had no blend tag.
    if check_blend(blend) != "mean":
        info["blend"] = blend
    info = json.loads(json.dumps(info, allow_nan=False))
    dest.mkdir(exist_ok=True, parents=True)
    handle = os.open(dest, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _room(dest, reserve, 2 * grid.stride**3 + (1 << 20))
        attrs = dest / ".zattrs"
        meta = dest / ".zarray"
        if any(dest.iterdir()):
            if not attrs.is_file():
                raise ValueError("Output directory is not owned by this runner")
            existing = json.loads(attrs.read_bytes())
            existing.pop("complete", None)
            if info != existing or (meta.exists() and json.loads(meta.read_bytes()) != spec):
                raise ValueError(
                    "Input, model, ROI or volume settings differ from existing predictions"
                )
        _save(attrs, dict(info, complete=False))
        if not meta.exists():
            _save(meta, spec)
        with closing(sqlite3.connect(dest / ".receipts.sqlite")) as db:
            db.execute("CREATE TABLE IF NOT EXISTS chunks(name TEXT PRIMARY KEY, digest BLOB)")
            yield _Writer(dest, db, codec, reserve)
        _save(attrs, dict(info, complete=True))
    finally:
        os.close(handle)


def _add(out, prediction, offset, w, support=None):
    """Align the previous/current cube along each axis and add only the intersection."""
    t = len(out)
    lo = [max(0, -a) for a in offset]
    hi = [min(t, len(w) - a) for a in offset]
    src = tuple(slice(a + b, a + c) for a, b, c in zip(offset, lo, hi))
    dst = tuple(map(slice, lo, hi))
    z, y, x = (w[q] for q in src)
    out[dst] += prediction[src] * z[:, None, None] * y[None, :, None] * x[None, None, :]
    if support is not None:
        support[dst] += (
            (prediction[src] > 0) * z[:, None, None] * y[None, :, None] * x[None, None, :]
        )


def _quantize(out, support):
    """Finish a complete blend in place. Limit amplification near the tent edges."""
    if support is not None:
        out /= np.maximum(support, 0.05, out=support)
    out += 0.5
    return np.minimum(out, 255, out=out).astype(np.uint8)


def _strips(start, end, width):
    z0, y0, x0 = start
    z1, y1, x1 = end
    for y in range(y0, y1, width):
        for x in range(x0, x1, width):
            yield range(z0, z1), range(y, min(y + width, y1)), range(x, min(x + width, x1))


def crop_counts(box, stride, width):
    """Distinct and strip-by-strip requests for a fresh run, including blank cubes."""
    x, y, z = ((b + stride - 1) // stride - a // stride for a, b in zip(*box, strict=True))
    # The negative-side halo contributes once per strip and once across Z.
    unique = (x + 1) * (y + 1) * (z + 1)
    separate = (x + math.ceil(x / width)) * (y + math.ceil(y / width)) * (z + 1)
    return unique, separate


def _crop(source, origin, side, predict):
    lo = origin[::-1]
    ct = source.crop(lo, tuple(v + side for v in lo))
    if ct.shape != (side,) * 3 or ct.dtype != np.uint8:
        raise ValueError("Expected a cubic uint8 CT array")
    if not ct.any():
        return None
    out = predict(ct)
    if out.shape != ct.shape or out.dtype != np.uint8:
        raise ValueError("Expected a uint8 prediction matching the CT cube")
    return out if out.any() else None


def write_predictions(
    source,
    dest,
    predict,
    *,
    identity,
    box=None,
    grid=Grid(),
    blend="mean",
    reserve=8 * GIB,
    width=8,
    reuse_bytes=0,
    progress=None,
):
    """Predict a half-open XYZ box. Outside the box Zarr returns the fill value.

    The model sees the full cube even when a z-range slices it. Only data
    outside the physical scan is zero padded. Strips bound resident predictions
    independently of scan size. A wider strip saves redundant evaluation at
    strip boundaries. With reuse_bytes, compressed prediction faces can pass
    between strips in RAM. Resuming requires the same immutable input and weights.
    """
    if reserve < 0 or width < 1:
        raise ValueError("Invalid reserve or strip width")
    if type(reuse_bytes) is not int or reuse_bytes < 0:
        raise ValueError("Expected a nonnegative integer prediction cache size")
    box = bounds(source.shape, box)
    lo, hi = (q[::-1] for q in box)
    t = grid.stride
    w = grid.weights()
    start = tuple(q // t for q in lo)
    end = tuple((q + t - 1) // t for q in hi)
    total = math.prod(b - a for a, b in zip(start, end))
    stats = {"total": total, "written": 0, "verified": 0, "crops": 0}
    carry = StripCache(grid, end, reuse_bytes, stats) if reuse_bytes else None
    with _store(Path(dest), source.shape, box, grid, identity, reserve, blend) as output:
        for strip in _strips(start, end, width):
            cache = {}
            for idx in product(*strip):
                seen = output.valid(idx)
                if not seen:
                    out = np.zeros((t,) * 3, np.float32)
                    support = np.zeros_like(out) if blend == "nonzero" else None
                for prev in product((1, 0), repeat=3):
                    key = tuple(i - p for i, p in zip(idx, prev))
                    if not seen:
                        if key not in cache and carry is not None and key in carry:
                            cache[key] = carry.take(key)
                        if key not in cache:
                            origin = tuple(u * t for u in key)
                            cache[key] = _crop(source, origin, grid.side, predict)
                            stats["crops"] += 1
                        if cache[key] is not None:
                            _add(out, cache[key], tuple(p * t for p in prev), w, support)
                    # Drop even on a skipped tile. The last contributing tile
                    # in this strip is the componentwise maximum consumer.
                    if all(p or i == span.stop - 1 for p, i, span in zip(prev, idx, strip)):
                        if carry is not None:
                            carry.finish(key, idx, cache)
                        cache.pop(key, None)
                if seen:
                    stats["verified"] += 1
                else:
                    region = tuple(
                        slice(max(0, a - i * t), min(t, b - i * t)) for a, b, i in zip(lo, hi, idx)
                    )
                    chunk = np.zeros(out.shape, np.uint8)
                    chunk[region] = _quantize(
                        out[region], None if support is None else support[region]
                    )
                    output.put(idx, chunk)
                    stats["written"] += 1
                if progress:
                    progress(stats.copy())
    return stats
