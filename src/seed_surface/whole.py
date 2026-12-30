"""Refine an entire paired tifxyz surface, preserving holes and torn edges.

Use --plan to check geometry and estimate reads before sampling any CT.
Use --replay with a previous output's meta.json to reapply its shifts offline.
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

from . import _rim, _whole, refine, registration, relocate, render
from .frames import _check_source
from .register import _Sampling, _space
from .tracer import Surface


@dataclass
class Job(refine.Job):
    shared: np.ndarray


def _normalize(grid, scan):
    valid = (grid >= 0).all(-1) & (grid > 0).any(-1) & (grid < scan.shape[::-1]).all(-1)
    missing = grid[~valid]
    grid[~valid] = -1
    return int((missing != -1).any(-1).sum())


def _eligible(grid, scan, linear, level):
    # Keep the complete matched lattice one interpolator step inside both scans.
    margin = np.abs(linear).sum(1) * (_rim.SIDE // 2) + (1 << level)
    return (grid >= margin).all(-1) & (grid < np.asarray(scan.shape[::-1]) - margin).all(-1)


def _compatible(x, y, m, shared):
    """Check frame and local UV direction on edges belonging to matched quads."""
    if not shared.any():
        raise ValueError("Starting grids have no common quads")
    for s in _whole.bands(*x.shape[:2]):
        a, b = x[s], y[s]
        d = b @ m[:, :3].T + m[:, 3] - a
        cells = shared[s.start : s.stop - 1]
        v = np.pad(cells, 1)
        rows = v[1:-1, :-1] | v[1:-1, 1:]
        cols = v[:-1, 1:-1] | v[1:, 1:-1]
        if (abs(d[(a[..., 0] >= 0) & (b[..., 0] >= 0)]) > 16).any():
            raise ValueError("Starting grids disagree by more than 16 coarse voxels")
        for axis, edges in enumerate((rows, cols)):
            length = np.linalg.norm(np.diff(a, axis=axis), axis=-1)
            err = np.linalg.norm(np.diff(d, axis=axis), axis=-1)
            # Jointly repeated vertices carry no directional information.
            # A collapse in only one grid still has a nonzero mismatch.
            if (edges & (err > 0) & (err >= 0.5 * length)).any():
                raise ValueError("Starting grids disagree on UV direction or edge length")


def prepare(sample, coarse, fine, budget=1024):
    """Select a stable sample using only geometry. Keep both original grids in memory."""
    if type(budget) is not int or not 1 <= budget <= 65536:
        raise ValueError("Expected 1 to 65536 controls")
    pair = registration.ScanPair.named(sample)
    m = refine.frame(pair)
    level = round(math.log2(1 / pair.scale))
    _check_source(coarse, pair.fixed)
    _check_source(fine, pair.moving)
    x, p = render.read_surface(coarse, fractional=True)
    y, q = render.read_surface(fine, fractional=True)
    if (
        x.shape != y.shape
        or min(x.shape[:2]) < 2
        or max(x.shape[:2]) > 65536
        or not math.isclose(p, q * pair.scale, rel_tol=1e-4)
        or not 1 <= p <= 128
    ):
        raise ValueError("Need equal grid dimensions and matching physical pitch")
    xn = _normalize(x, pair.fixed)
    yn = _normalize(y, pair.moving)
    shared = _whole.quads(x, p)[0]
    native, present = _whole.quads(y, q)
    shared &= native
    _compatible(x, y, m, shared)
    a = np.linalg.inv(m[:, :3])
    ok = _whole.vertices(shared)
    ok &= _eligible(x, pair.fixed, np.eye(3), 0)
    ok &= _eligible(y, pair.moving, a, level)
    points, step = _whole.select(ok, 2 * math.ceil(96 / p), budget)
    points = list(map(tuple, points.tolist()))
    estimated = sum(
        refine._domain(pair.fixed, x[rc], np.eye(3), 0)
        + refine._domain(pair.moving, y[rc], a, level)
        for rc in points
    )
    doc = refine._frames()[sample]
    plan = {
        "method": "whole-1",
        "pair": sample,
        "shape": list(x.shape[:2]),
        "step": step,
        "coarse_pitch": p,
        "fine_pitch": q,
        "level": level,
        "budget": budget,
        "controls": len(points),
        "decoded_bytes": estimated,
        "coarse_normalized": xn,
        "fine_normalized": yn,
        "matched_quads": int(shared.sum()),
        "fine_vertices": int(present.sum()),
        "fine_quads": int(native.sum()),
        "coarse_xyz_sha256": hashlib.sha256(x).hexdigest(),
        "fine_xyz_sha256": hashlib.sha256(y).hexdigest(),
        "to_volume": pair.moving.id,
        "from_volume": pair.fixed.id,
        "transform": doc["revision"],
        "transform_sha256": doc["sha256"],
        "inverted_public_frame": doc.get("inverted", False),
    }
    return Job(pair, x, y, a, q, step, level, points, plan, shared)


def _digest(samples):
    return hashlib.sha256(
        json.dumps(samples, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


class _Surface(Surface):
    def metadata(self, name):
        """Compute bounds and physical area in strips, skipping torn quads."""
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        twice = 0.0
        quads = 0
        for s in _whole.bands(*self.xyz.shape[:2]):
            g = self.xyz[s]
            cells, good = render._quads(g, self.options.step)
            quads += int(cells.sum())
            if good.any():
                q = g[good]
                lo = np.minimum(lo, q.min(0))
                hi = np.maximum(hi, q.max(0))
            if cells.any():
                a, b, c, d = (
                    g[i : i + cells.shape[0], j : j + cells.shape[1]][cells]
                    for i, j in ((0, 0), (0, 1), (1, 0), (1, 1))
                )
                for v, u in ((b - a, c - a), (c - d, b - d)):
                    twice += np.linalg.norm(np.cross(v, u), axis=-1).sum(dtype="d")
        if not quads or quads != self.details["fine_quads"]:
            raise ValueError("Surface changed before saving")
        return {
            "format": "tifxyz",
            "type": "seg",
            "name": name,
            "uuid": name,
            "scale": [1 / self.options.step] * 2,
            "bbox": [lo.tolist(), hi.tolist()],
            "area_cm2": float(twice) * 0.5 * (self.options.pixel_um / 10000) ** 2,
            "voxelsize": self.options.pixel_um,
            "source": "seed-surface",
            "seed_surface": self.details,
        }


def apply(job, samples):
    """Apply measured XYZ displacements in coarse voxels, returning a native fine surface."""
    if not isinstance(samples, list) or len(samples) != len(job.points):
        raise ValueError("Wrong control count")
    points = []
    shifts = []
    for rc, sample in zip(job.points, samples, strict=True):
        if sample["rc"] != list(rc):
            raise ValueError("Control locations changed")
        r = sample["result"]
        if r["status"] == "ok":
            points.append(rc)
            shifts.append(r["shift"])
        elif r["status"] not in ("weak", "support", "edge", "ambiguous", "unavailable"):
            raise ValueError("Unknown match status")
    if points:
        field, support = _whole.spread(job.shared, points, shifts, job.step)
        supported = int((support > 0).sum())
        for s in range(0, len(field), 64):
            t = field[s : s + 64]
            t[:] = t @ job.matrix.T
        out, info = _whole.move(job.fine, job.pitch, job.pair.moving.shape, field)
    else:
        supported = 0
        out = job.fine.copy()
        info = {"reduced": 0, "iterations": 0, "fallback": False}
    changed = int(np.count_nonzero((out != job.fine).any(axis=-1)))
    report = {
        **job.plan,
        **info,
        "samples": samples,
        "samples_sha256": _digest(samples),
        "matched": len(points),
        "supported_vertices": supported,
        "changed_vertices": changed,
        "unchanged": changed == 0,
        "output_xyz_sha256": hashlib.sha256(out).hexdigest(),
    }
    return _Surface(out, _Sampling(job.pitch, job.pair.moving.um), (), report)


def measure(job, workers=2, mirror=None):
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("Choose from one to eight workers")
    fixed = registration.resolution(job.pair.fixed, 0, 3, mirror)
    moving = registration.resolution(job.pair.moving, job.level, 3, mirror)

    def one(rc):
        row, _ = relocate.observe(
            fixed, moving, job.coarse[rc], job.fine[rc], job.matrix, job.level
        )
        return {"rc": list(rc), **row}

    with ThreadPoolExecutor(workers) as pool:
        return apply(job, list(pool.map(one, job.points)))


def replay(job, report):
    if (
        any(report[k] != v for k, v in job.plan.items())
        or _digest(report["samples"]) != report["samples_sha256"]
    ):
        raise ValueError("Different starting pair, plan or measurements")
    surface = apply(job, report["samples"])
    if surface.details != report:
        raise ValueError("Replayed surface does not match the saved output")
    return surface


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", choices=sorted(refine._frames()))
    parser.add_argument("coarse", type=Path)
    parser.add_argument("fine", type=Path)
    parser.add_argument(
        "--budget", type=int, help="Maximum number of matched CT crops (default 1024)"
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--reserve-gib", type=float, default=8)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--mirror", type=Path, help="Local parent directory of both masked Zarr volumes"
    )
    source.add_argument(
        "--replay", type=Path, help="Reapply measurements from output meta.json, offline"
    )
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--plan", action="store_true", help="Check the inputs without fetching CT")
    output.add_argument("--out", type=Path, help="New fine tifxyz directory")
    args = parser.parse_args(argv)
    try:
        if not 1 <= args.workers <= 8:
            raise ValueError("Choose from one to eight workers")
        old = None
        budget = args.budget
        if args.replay is not None:
            old = json.loads(args.replay.read_bytes())["seed_surface"]
            if not isinstance(old, dict):
                raise ValueError("Invalid transfer report")
            if budget is None:
                budget = old["budget"]
        job = prepare(args.sample, args.coarse, args.fine, 1024 if budget is None else budget)
        if args.plan:
            report = job.plan if old is None else replay(job, old).details
        else:
            extra = job.fine.nbytes + len(job.points) * 4096 + (1 << 20)
            _space(args.out, args.reserve_gib, extra)
            surface = measure(job, args.workers, args.mirror) if old is None else replay(job, old)
            _space(args.out, args.reserve_gib, extra)
            surface.save(args.out)
            report = surface.details
        print(json.dumps({k: v for k, v in report.items() if k != "samples"}, allow_nan=False))
    except (
        ValueError,
        TypeError,
        KeyError,
        OSError,
        MemoryError,
        RuntimeError,
        OverflowError,
    ) as exc:
        print(f"whole: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
