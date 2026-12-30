"""Package complete predictions as a native VC3D uint8 overlay.

Two inputs are supported. One is the output of ink-volume. The other is a
sparse set of independent model outputs, used to reproduce short benchmarks.
Uncomputed voxels read as zero in both. Never renormalize a partial blend.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sqlite3
from contextlib import closing
from functools import lru_cache
from itertools import product
from pathlib import Path

import numcodecs
import numpy as np

from .ink_tiles import Grid, _add, _atomic, _quantize, _room, _save, _Writer, bounds, check_blend
from .volume import GIB, ChunkStore, _triple


def _sha(values):
    return hashlib.sha256(values).hexdigest()


def _save_layer(dest, shape, grid, blocks, *, name, source, pixel_um, setting, support, reserve):
    dest = Path(dest)
    t = grid.stride
    if not (reserve >= 0 and 0 < pixel_um < math.inf and min(shape) > 0 and dest.name):
        raise ValueError("Invalid overlay shape, voxel size, name or reserve")
    dest.mkdir(parents=True, exist_ok=False)
    out = dest / "0"
    out.mkdir()
    codec = numcodecs.Blosc(cname="zstd", clevel=5, shuffle=0)
    records = []
    for idx, values, valid in blocks:
        key = ".".join(map(str, idx))
        stored = codec.encode(values) if values.any() else b""
        if stored:
            _room(dest, reserve, len(stored) + (1 << 20))
            _atomic(out / key, stored)
        records.append(
            {
                "name": key,
                "sha256": _sha(values),
                "encoded": _sha(stored),
                "stored": len(stored),
                "valid": valid,
                "nonzero": int(np.count_nonzero(values)),
                "hot": int(np.count_nonzero(values > 209)),
            }
        )
    if not records:
        raise ValueError("No voxels with complete prediction coverage")
    meta = {
        "type": "vol",
        "uuid": dest.name,
        "name": dest.name,
        "format": "zarr",
        "width": shape[2],
        "height": shape[1],
        "slices": shape[0],
        "voxelsize": pixel_um,
        "min": 0.0,
        "max": 255.0,
    }
    zmeta = {
        "zarr_format": 2,
        "shape": shape,
        "chunks": [t] * 3,
        "compressor": codec.get_config(),
        "order": "C",
        "filters": None,
        "fill_value": 0,
        "dtype": "|u1",
        "dimension_separator": ".",
    }
    info = dict(
        name=name,
        source=source,
        setting=setting,
        side=grid.side,
        stride=t,
        border=grid.border,
        method="Only voxels with complete overlap. Uncomputed positions also read as zero.",
        blocks=records,
        **support,
    )
    _room(dest, reserve, 2 * len(json.dumps(info)) + (1 << 20))
    _save(dest / ".zgroup", {"zarr_format": 2})
    _save(out / ".zarray", zmeta)
    _save(dest / "meta.json", meta)
    _save(dest / "prediction.json", info)
    return info


def _sparse(shape, grid, indices, read, blend="mean"):
    t = grid.stride
    weights = grid.weights()
    b = grid.border
    neighbors = list(product((1, 0), repeat=3))
    targets = {
        tuple(x + y for x, y in zip(key, n, strict=True)) for key in indices for n in neighbors
    }

    @lru_cache(maxsize=24)
    def fetch(key):
        block = read(tuple(i * t for i in key[::-1]))
        if (
            not isinstance(block, np.ndarray)
            or block.shape != (grid.side,) * 3
            or block.dtype != np.uint8
        ):
            raise ValueError("Missing or invalid prediction cube")
        return block

    for idx in sorted(targets):
        if any(x < 0 or x * t >= n for x, n in zip(idx, shape, strict=True)):
            continue
        valid = np.ones((t,) * 3, bool)
        parts = []
        for n in neighbors:
            key = tuple(x - y for x, y in zip(idx, n, strict=True))
            offset = tuple(v * t for v in n)
            if key in indices:
                parts.append((key, offset))
            else:
                # A missing cube invalidates its entire positive-weight box.
                # Even a tiny missing corner matters, irrespective of float rounding.
                missing = tuple(slice(max(0, b - d), min(t, grid.side - b - d)) for d in offset)
                valid[missing] = False
        for axis, (i, length) in enumerate(zip(idx, shape, strict=True)):
            if (i + 1) * t > length:
                valid.swapaxes(axis, 0)[length - i * t :] = False
        if not valid.any():
            continue
        total = np.zeros((t,) * 3, "f")
        support = np.zeros_like(total) if blend == "nonzero" else None
        for key, offset in parts:
            _add(total, fetch(key), offset, weights, support)
        total[~valid] = 0
        yield idx, _quantize(total, support), int(valid.sum())


def write_layer(
    dest, shape, grid, origins, read, *, name, source, pixel_um, setting, reserve=0, blend="mean"
):
    """Read uint8 arrays at aligned XYZ origins. Output indices are ZYX."""
    shape = _triple(shape, "shape")
    coords = [_triple(lo, "origin") for lo in origins]
    if not coords or len(set(coords)) != len(coords):
        raise ValueError("Need distinct prediction origins")
    indices = set()
    for origin in coords:
        key = origin[::-1]
        if any(
            i % grid.stride or i + grid.side <= 0 or i >= size
            for i, size in zip(key, shape, strict=True)
        ):
            raise ValueError("Expected grid-aligned cubes intersecting the scan")
        indices.add(tuple(i // grid.stride for i in key))
    check_blend(blend)
    return _save_layer(
        dest,
        shape,
        grid,
        _sparse(shape, grid, indices, read, blend),
        name=name,
        source=source,
        pixel_um=pixel_um,
        setting=setting,
        support={"origins_xyz": coords, "blend": blend},
        reserve=reserve,
    )


def _complete(src, store, grid, box, db):
    t = grid.stride
    check = _Writer(src, db, None, 0)
    ranges = [range(lo // t, (hi + t - 1) // t) for lo, hi in zip(*box, strict=True)]
    for idx in product(*reversed(ranges)):
        if not check.valid(idx):
            raise ValueError(f"Missing or damaged output receipt at {idx}")
        values = store.chunk(idx)
        if values is None:
            values = np.zeros((t,) * 3, "u1")
        count = math.prod(
            min(hi, (i + 1) * t) - max(lo, i * t) for lo, hi, i in zip(*box, idx[::-1], strict=True)
        )
        yield idx, values, count


def from_volume(src, dest, *, name, reserve=8 * GIB):
    """Verify ink-volume receipts under a shared lock before re-encoding."""
    import fcntl

    src = Path(src)
    fd = os.open(src, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        info = json.loads((src / ".zattrs").read_bytes())
        if info.get("writer") != "seed_surface.ink_tiles/1" or info.get("complete") is not True:
            raise ValueError("Expected complete ink-volume predictions")
        store = ChunkStore(src)
        grid = Grid(**info["grid"])
        if tuple(store.chunks) != (grid.stride,) * 3 or store.separator != ".":
            raise ValueError("Prediction array and receipts use different grids")
        box = bounds(store.shape, info["box_xyz"])
        model = info["identity"]
        url = (src / ".receipts.sqlite").resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(url, uri=True)) as db:
            blocks = _complete(src, store, grid, box, db)
            return _save_layer(
                dest,
                store.shape,
                grid,
                blocks,
                name=name,
                source=model["source"],
                pixel_um=model["pixel_um"],
                setting=model,
                support={
                    "box_xyz": info["box_xyz"],
                    "blend": check_blend(info.get("blend", "mean")),
                },
                reserve=reserve,
            )
    finally:
        os.close(fd)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path, help="completed ink-volume output")
    p.add_argument("dest", type=Path, help="new folder, also used as the volume ID")
    p.add_argument("--name", required=True, help="project name, e.g. PHerc0306B")
    p.add_argument("--reserve-gib", type=float, default=8)
    a = p.parse_args()
    if a.reserve_gib < 0 or not math.isfinite(a.reserve_gib * GIB):
        p.error("Expected a nonnegative finite reserve")
    try:
        rec = from_volume(a.src, a.dest, name=a.name, reserve=math.ceil(a.reserve_gib * GIB))
        print(f"Wrote {len(rec['blocks'])} blocks to {a.dest}")
    except (OSError, KeyError, TypeError, ValueError, sqlite3.Error) as exc:
        p.exit(1, f"Could not create overlay. {exc}\n")


if __name__ == "__main__":
    main()
