"""Refine one complete patch of an existing coarse/fine tifxyz pair using CT.

Run with --plan first to verify the geometry and estimate the CT reads
without connecting to storage. The output is in native fine voxels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import _rim_sample, registration, relocate, render
from .frames import _check_source
from .register import _Sampling, _space
from .tracer import Surface

FRAMES = "6a261bc0c0e5f889a8926d12afb1ff1c5b0ec00668ccd2df50210b86df5932d2"


def _frames():
    data = Path(__file__).with_name("paired_frames.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != FRAMES:
        raise ValueError("Unexpected paired-scan frames")
    return json.loads(data)


def frame(pair):
    """Public affine component. Absolute positions come from the supplied grid."""
    row = _frames().get(pair.name)
    if row is None or (row["fixed"], row["moving"]) != (pair.fixed.id, pair.moving.id):
        raise ValueError("No public frame for this scan pair")
    m = np.asarray(row["matrix"], float)
    if not pair.valid_linear(m[:, :3]):
        raise ValueError("Incompatible public scale or handedness")
    return m


@dataclass
class Job:
    pair: registration.ScanPair
    coarse: np.ndarray
    fine: np.ndarray
    matrix: np.ndarray
    pitch: float
    step: int
    level: int
    points: list
    plan: dict


def _domain(scan, x, matrix, level):
    lo, hi = _rim_sample.bounds(x, matrix, level)[:2]
    shape = ((np.array(scan.shape[::-1]) - 1) >> level) + 1
    if (hi > shape).any():
        raise ValueError("Control crop outside CT scan")
    # Published masked Zarr arrays have 128-cubed uint8 chunks.
    return math.prod(((hi - 1) // 128 - lo // 128 + 1).tolist()) * 128**3


def _pair(x, y, matrix):
    error = y @ matrix[:, :3].T + matrix[:, 3] - x
    if np.max(abs(error)) > 16:
        raise ValueError("Starting grids disagree by more than 16 coarse voxels")
    for axis in (0, 1):
        size = np.linalg.norm(np.diff(x, axis=axis), axis=-1)
        mismatch = np.linalg.norm(np.diff(error, axis=axis), axis=-1)
        if (mismatch >= 0.5 * size).any():
            raise ValueError("Starting grids disagree on UV direction or edge length")


def prepare(sample, coarse, fine, origin=(0, 0), intervals=(4, 4), step=None):
    pair = registration.ScanPair.named(sample)
    m = frame(pair)
    level = round(math.log2(1 / pair.scale))
    if (
        len(origin) != 2
        or len(intervals) != 2
        or any(type(k) is not int or k < 0 for k in origin)
        or any(type(k) is not int or not 1 <= k <= 64 for k in intervals)
    ):
        raise ValueError("Expected nonnegative origin and 1 to 64 intervals")
    _check_source(coarse, pair.fixed)
    _check_source(fine, pair.moving)
    x, p = render.read_surface(coarse, fractional=True)
    y, q = render.read_surface(fine, fractional=True)
    if x.shape != y.shape or not math.isclose(p, q * pair.scale, rel_tol=1e-4):
        raise ValueError("The grids must have the same shape and physical pitch")
    if step is None:
        step = 2 * math.ceil(96 / p)
    if type(step) is not int or not 1 <= step <= 128:
        raise ValueError("Step must be in [1,128]")
    shape = tuple(step * n + 1 for n in intervals)
    coordinates = relocate.controls(shape, step)
    i, j = origin
    h, w = shape
    x = np.ascontiguousarray(x[i : i + h, j : j + w], dtype=np.float32)
    y = np.ascontiguousarray(y[i : i + h, j : j + w], dtype=np.float32)
    for g, scan, pitch in ((x, pair.fixed, p), (y, pair.moving, q)):
        if (
            g.shape != (*shape, 3)
            or not (g < scan.shape[::-1]).all()
            or not render._quads(g, pitch)[0].all()
        ):
            raise ValueError(f"Need a complete {h} by {w} surface on volume {scan.id}")
    _pair(x, y, m)
    a = np.linalg.inv(m[:, :3])
    estimated = sum(
        _domain(pair.fixed, x[rc], np.eye(3), 0) + _domain(pair.moving, y[rc], a, level)
        for rc in coordinates
    )
    doc = _frames()[pair.name]
    plan = {
        "pair": sample,
        "origin": list(origin),
        "shape": list(shape),
        "step": step,
        "controls": len(coordinates),
        "level": level,
        "decoded_bytes": estimated,
        "coarse_xyz_sha256": hashlib.sha256(x).hexdigest(),
        "fine_xyz_sha256": hashlib.sha256(y).hexdigest(),
        "to_volume": pair.moving.id,
        "from_volume": pair.fixed.id,
        "transform": doc["revision"],
        "inverted_public_frame": doc.get("inverted", False),
        "transform_sha256": doc["sha256"],
    }
    return Job(pair, x, y, a, q, step, level, coordinates, plan)


def measure(job, workers=2, mirror=None):
    """Stream controls. The returned surface includes each control's source and status."""
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("Choose from one to eight workers")
    fixed = registration.resolution(job.pair.fixed, 0, 3, mirror)
    moving = registration.resolution(job.pair.moving, job.level, 3, mirror)

    def one(point):
        record, _ = relocate.observe(
            fixed, moving, job.coarse[point], job.fine[point], job.matrix, job.level
        )
        return {"rc": list(point), **record}

    with ThreadPoolExecutor(workers) as pool:
        samples = list(pool.map(one, job.points))
    grid, stats = relocate.correct(
        job.fine,
        job.step,
        job.matrix,
        job.pair.moving.shape,
        job.pitch,
        [r["result"] for r in samples],
    )
    info = {**job.plan, **stats, "samples": samples, "unchanged": np.array_equal(grid, job.fine)}
    return Surface(grid, _Sampling(job.pitch, job.pair.moving.um), (), info)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", choices=sorted(_frames()))
    parser.add_argument("coarse", type=Path)
    parser.add_argument("fine", type=Path)
    parser.add_argument("--origin", nargs=2, metavar=("ROW", "COL"), type=int, default=(0, 0))
    parser.add_argument("--intervals", nargs=2, metavar=("ROWS", "COLS"), type=int, default=(4, 4))
    parser.add_argument(
        "--step", type=int, help="Quads per control interval, default 2 × ceil(96 / coarse pitch)"
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--mirror", type=Path, help="Local parent of both masked Zarr volumes")
    parser.add_argument("--reserve-gib", type=float, default=8)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "--plan", action="store_true", help="Inspect inputs without any CT requests"
    )
    target.add_argument("--out", type=Path, help="New fine tifxyz directory")
    args = parser.parse_args(argv)
    try:
        if not 1 <= args.workers <= 8:
            raise ValueError("Choose from one to eight workers")
        job = prepare(args.sample, args.coarse, args.fine, args.origin, args.intervals, args.step)
        if args.plan:
            report = job.plan
        else:
            extra = job.fine.nbytes + len(job.points) * 4096 + (1 << 20)
            _space(args.out, args.reserve_gib, extra)
            surface = measure(job, args.workers, args.mirror)
            _space(args.out, args.reserve_gib, extra)
            surface.save(args.out)
            report = {k: v for k, v in surface.details.items() if k != "samples"}
        print(json.dumps(report, allow_nan=False))
    except (ValueError, TypeError, OSError, RuntimeError, MemoryError, OverflowError) as exc:
        print(f"refine: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
