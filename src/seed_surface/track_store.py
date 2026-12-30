"""Write SQLite-backed DBM tracks for Villa's spiral fitter."""

from __future__ import annotations

import hashlib
import os
import pickle
import shutil
import sqlite3
import tempfile
import time
from contextlib import closing
from pathlib import Path

import numpy as np

from .ridges import voxel_tracks
from .volume import GIB, ChunkStore


def slabs(box, shape, planes):
    if len(box) != 6 or not all(isinstance(v, (int, np.integer)) for v in box):
        raise ValueError("Expected integer XYZ lower and upper corners")
    start = tuple(reversed(box[:3]))
    stop = tuple(reversed(box[3:]))
    for a, b, n in zip(start, stop, shape, strict=True):
        if a < 0 or a % 4 or a + 4 > b or b > n:
            raise ValueError(
                "Use a box inside the array, starting on multiples of four, at least four voxels wide"
            )
    if not planes or not set(planes) <= {"h", "vy", "vx"}:
        raise ValueError("Expected at least one of h, vy and vx")
    for axis, (prefix, stride) in enumerate([("h", 16), ("vy", 64), ("vx", 64)]):
        if prefix not in planes:
            continue
        for i in range(start[axis], stop[axis] - 3, stride):
            lo, hi = list(start), list(stop)
            lo[axis], hi[axis] = i, i + 4
            yield f"{prefix}:{i}", axis, lo, hi


def export_tracks(
    src: ChunkStore, dst: Path, box, *, planes=("h", "vy", "vx"), mode="balanced", reserve=8 * GIB
):
    """Write tracks under keys h:z, vy:y and vx:x with ZYX int32 coordinates.

    Only a completed database is published. Each slab is independent. Only
    load trusted DBMs, since Villa uses a pickle payload for each record.
    """
    dst = Path(dst)
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(dst)
    if mode not in ("balanced", "complete") or reserve < 0:
        raise ValueError("Invalid mode or disk reserve")
    jobs = list(slabs(box, src.shape, planes))
    dst.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    tracks = points = 0
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(prefix=".tracks-", dir=dst.parent) as temp:
        p = Path(temp) / "out.dbm"
        with closing(sqlite3.connect(p)) as db:
            db.execute("CREATE TABLE Dict (key BLOB UNIQUE NOT NULL, value BLOB NOT NULL)")
            for key, axis, lo, hi in jobs:
                data = src.crop(lo[::-1], hi[::-1])
                curves = voxel_tracks(data, axis, lo, mode)
                tracks += len(curves)
                points += sum(map(len, curves))
                row = pickle.dumps(curves, protocol=5)
                k = key.encode("ascii")
                digest.update(k)
                digest.update(hashlib.sha256(row).digest())
                if shutil.disk_usage(temp).free < reserve + 2 * len(row) + (1 << 20):
                    raise OSError("Writing tracks would exceed the disk reserve")
                with db:
                    db.execute("INSERT INTO Dict VALUES(?,?)", (k, row))
        os.link(p, dst)
    return {
        "source": src.location,
        "box": list(map(int, box)),
        "mode": mode,
        "planes": list(planes),
        "slabs": len(jobs),
        "tracks": tracks,
        "points": points,
        "sha256_keys_and_row_hashes": digest.hexdigest(),
        "seconds": time.monotonic() - start,
    }


def add_tracks_parser(sub, source_args):
    p = sub.add_parser(
        "tracks", help="extract same-surface tracks in a native box for Villa's spiral fitter"
    )
    source_args(p, "recto")
    p.add_argument(
        "--box",
        nargs=6,
        required=True,
        type=int,
        metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"),
        help="half-open voxel bounds, starts on 4-voxel grid",
    )
    p.add_argument("--mode", choices=["balanced", "complete"], default="balanced")
    p.add_argument("--planes", nargs="+", choices=["h", "vy", "vx"], default=["h", "vy", "vx"])
    p.set_defaults(run=run)


def run(args):
    from .cli import open_store

    src = open_store(args, "recto")
    return export_tracks(
        src,
        args.out,
        args.box,
        planes=args.planes,
        mode=args.mode,
        reserve=int(args.reserve_gib * GIB),
    )
