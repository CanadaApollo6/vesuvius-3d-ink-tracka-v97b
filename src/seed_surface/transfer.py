"""Transfer a tifxyz mesh to a finer scan and refine it with sparse local CT.

The input is the coarse mesh. The output stays on the same UV grid.
The public registration sets the initial coordinates, unless a second
placement of the mesh is supplied with --fine.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import _placement, _whole, refine, registration, relocate, render, whole
from .frames import _check_source
from .register import _space
from .whole_local import apply


def prepare(sample, coarse, *, fine=None, budget=1024):
    """Construct a bounded control lattice without contacting a CT store."""
    if fine is not None:
        return whole.prepare(sample, coarse, fine, budget)
    if type(budget) is not int or not 1 <= budget <= 65536:
        raise ValueError("Expected 1 to 65536 controls")
    pair = registration.ScanPair.named(sample)
    _check_source(coarse, pair.fixed)
    x, p = render.read_surface(coarse, fractional=True)
    if min(x.shape[:2]) < 2 or max(x.shape[:2]) > 65536 or not 1 <= p <= 128:
        raise ValueError("Expected a 2D grid at 1 to 128 coarse voxels per step")
    xn = whole._normalize(x, pair.fixed)
    mapping = _placement.load(pair)
    y = _placement.project(x, mapping, pair.moving.shape)
    q = p / pair.scale
    native, present = _whole.quads(y, q)
    shared = _whole.quads(x, p)[0] & native
    if not shared.any():
        raise ValueError("The mapped surface has no shared quads in the target scan")
    level = round(math.log2(1 / pair.scale))
    # Center each crop on the full nonlinear map. Orient the short CT axes
    # using the same linear frame as the two-placement trial.
    a = np.linalg.inv(refine.frame(pair)[:, :3])
    ok = _whole.vertices(shared)
    ok &= whole._eligible(x, pair.fixed, np.eye(3), 0)
    ok &= whole._eligible(y, pair.moving, a, level)
    points, step = _whole.select(ok, 2 * math.ceil(96 / p), budget)
    points = list(map(tuple, points.tolist()))
    estimated = sum(
        refine._domain(pair.fixed, x[rc], np.eye(3), 0)
        + refine._domain(pair.moving, y[rc], a, level)
        for rc in points
    )
    doc = refine._frames()[sample]
    count = int((x[..., 0] >= 0).sum())
    plan = {
        "method": "transfer-1",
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
        "coarse_vertices": count,
        "outside_target": count - int(present.sum()),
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
        "nonlinear": mapping.residual is not None,
        "reverses_handedness": pair.reflection,
    }
    return whole.Job(pair, x, y, a, q, step, level, points, plan, shared)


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
        or whole._digest(report["samples"]) != report["samples_sha256"]
    ):
        raise ValueError("Different starting grid, plan or measurements")
    result = apply(job, report["samples"])
    if result.details != report:
        raise ValueError("Replayed surface does not match the saved output")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", choices=sorted(refine._frames()))
    parser.add_argument("coarse", type=Path, help="Input tifxyz directory in the coarse scan")
    parser.add_argument("--fine", type=Path, help="Existing fine placement of the same mesh")
    parser.add_argument("--budget", type=int, help="Maximum matched CT crops (default 1024)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--reserve-gib", type=float, default=8)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--mirror", type=Path, help="Local parent of both masked Zarr directories")
    source.add_argument("--replay", type=Path, help="Use saved output meta.json without CT reads")
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument(
        "--plan", action="store_true", help="Show projected coverage and read budget"
    )
    output.add_argument("--out", type=Path, help="New fine tifxyz directory")
    args = parser.parse_args(argv)
    try:
        if not 1 <= args.workers <= 8:
            raise ValueError("Choose from one to eight workers")
        if args.out:
            _space(args.out, args.reserve_gib, 1 << 20)
        old = None
        budget = args.budget
        if args.replay is not None:
            old = json.loads(args.replay.read_bytes())["seed_surface"]
            if not isinstance(old, dict):
                raise ValueError("Invalid transfer report")
            if budget is None:
                budget = old["budget"]
        job = prepare(
            args.sample, args.coarse, fine=args.fine, budget=1024 if budget is None else budget
        )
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
        print(f"transfer: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
