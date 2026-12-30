"""Transfer a PHerc. 139 part 2 tifxyz mesh from 9.362 to 2.403 µm CT."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

from . import frames, material, render
from ._sheet import estimate
from .register import _Sampling, _space
from .tracer import Surface

PAIR = "PHerc0139-part2"


def transfer(fit, source, *, max_gap=320.0, oriented=True):
    """Map each UV vertex in its own tangent plane, preserving grid indices."""
    if not math.isfinite(max_gap) or max_gap <= 0:
        raise ValueError("Need a positive maximum gap in coarse voxels")
    pair, field, key = frames.load(PAIR, fit)
    frames._check_source(source, pair.fixed)
    xyz, pitch = render.read_surface(source, fractional=True)
    step = pitch * pair.fixed.um / pair.moving.um
    if not math.isfinite(step) or not 1 <= step <= max(pair.moving.shape):
        raise ValueError("Unusable physical spacing for this scan")
    valid = (xyz >= 0).all(2) & (xyz > 0).any(2) & (xyz < pair.fixed.shape[::-1]).all(2)
    if min(valid.shape) < 2 or not valid.any():
        raise ValueError("Empty input surface")
    normals = render._normals(xyz, valid, 2)[valid]
    normals[np.linalg.norm(normals, axis=1) < 0.999999] = 0
    y, distance, gate = estimate(field, xyz[valid], normals, oriented=oriented)
    y = y.astype(np.float32)
    inside = (y < pair.moving.shape[::-1]).all(1) & (y >= 0).all(1) & (y > 0).any(1)
    supported = (distance <= max_gap) & inside
    out = np.full_like(xyz, -1)
    out[valid] = np.where(supported[:, None], y, -1)
    audit = material._cut_jumps(xyz, out, step, field.base.matrix[:, :3])
    cells = render._quads(out, step)[0]
    if not cells.any():
        raise ValueError("No supported surface cells in the other scan")
    keep = np.zeros_like(valid)
    for i in range(2):
        for j in range(2):
            keep[i : i + cells.shape[0], j : j + cells.shape[1]] |= cells
    out[~keep] = -1
    audit.update(
        registration=key,
        method="sheet" if oriented else "sheet-no-normal",
        from_volume=pair.fixed.id,
        to_volume=pair.moving.id,
        reverses_handedness=pair.reflection,
        input_vertices=int(valid.sum()),
        supported_vertices=int(keep.sum()),
        slip_branch_inputs=int(np.count_nonzero(gate)),
        max_gap_coarse_voxels=max_gap,
        source_pitch=pitch,
        target_pitch_before_rounding=step,
    )
    return Surface(out, _Sampling(step, pair.moving.um), (), audit)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fit", type=Path, help="Directory with the frozen PHerc. 139 frame model")
    p.add_argument("source", type=Path, help="Native coarse tifxyz directory")
    p.add_argument("--max-gap", type=float, default=320)
    p.add_argument("--no-normal", action="store_true", help="Run the control without orientation")
    p.add_argument("--reserve-gib", type=float, default=8)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    try:
        _space(args.out, args.reserve_gib, 0)
        result = transfer(args.fit, args.source, max_gap=args.max_gap, oriented=not args.no_normal)
        _space(args.out, args.reserve_gib, result.xyz.nbytes + (1 << 20))
        result.save(args.out)
        print(f"Transferred {result.valid.sum()} vertices to {args.out}")
    except (OSError, ValueError, MemoryError, RuntimeError, np.linalg.LinAlgError) as exc:
        print(f"Sheet transfer failed. {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
