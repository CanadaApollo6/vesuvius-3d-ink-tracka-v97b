"""Transfer a tifxyz mesh to the finer scan with a frozen local fit.

The two supplied fits have different kernels. Each maps native level-0 XYZ
in one direction only. Check the source volume ID before running.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

from ._material import Material, Transfer
from .register import _map_surface, _space
from .registration import ScanPair
from .render import _quads
from .tracer import valid_cells

# Each digest binds the anchors, scan, training split, estimator, and
# (for PHerc. 1451) the overview. The compact model uses no overview.
SEALED = {
    "PHerc1451": "4637cd79f0e94aad8f50f855f5c1b2f7eca5991e245315541e304f2f7db9e680",
    "PHerc0139-part2": "3af90f7b1a38410553610f6aefb0b96d71091893dc0f82aadaf01ae4a09bdcdb",
}


def _checked(file, expected):
    file.seek(0)
    if hashlib.file_digest(file, "sha256").hexdigest() != expected:
        raise ValueError(f"Wrong or damaged registration data in {file.name}")
    file.seek(0)


def load(name, fit):
    """Read one frozen experiment by its full digest. No CT or Villa needed."""
    if name not in SEALED:
        raise ValueError(f"No local fit for {name}")
    pair = ScanPair.named(name)
    fit = Path(fit)
    with (fit / "sealed.json").open("rb") as f:
        _checked(f, SEALED[name])
        doc = json.load(f)
    if doc["name"] != name:
        raise ValueError("Unexpected scan pair")
    with (fit / "model.npz").open("rb") as f:
        _checked(f, doc["weights"])
        with np.load(f, allow_pickle=False) as a:
            x, y, w = a["x"], a["y"], a["w"]
    field = None
    if name == "PHerc1451":
        with (fit / "tissue.npz").open("rb") as f:
            _checked(f, doc["tissue"])
            with np.load(f, allow_pickle=False) as a:
                field = Material(a["field"], a["origin"])
    transform = Transfer(x, y, w, field)
    if not pair.valid_linear(np.linalg.inv(transform.matrix[:, :3])):
        raise ValueError("Packing or voxel scale disagrees with the scan pair")
    return pair, transform, SEALED[name]


def _cut_jumps(source, mapped, step, linear):
    """Cut both ends of an edge when local motion exceeds half its affine length.

    Removing just the bad quad would leave its vertices in adjacent good cells.
    tifxyz has no cell mask. The renderer would reconnect the two sides.
    """
    cells, valid = _quads(mapped, step)
    bad = valid_cells(valid) & ~cells
    remove = np.zeros_like(valid)
    for y in range(2):
        for x in range(2):
            remove[y : y + len(bad), x : x + bad.shape[1]] |= bad
    for axis in (0, 1):
        a, b = (
            (slice(None, -1), slice(1, None))
            if axis == 0
            else (
                (slice(None), slice(None, -1)),
                (slice(None), slice(1, None)),
            )
        )
        both = valid[a] & valid[b]
        expected = (source[b][both] - source[a][both]) @ linear.T
        observed = mapped[b][both] - mapped[a][both]
        broken = np.zeros_like(both)
        broken[both] = np.linalg.norm(observed - expected, axis=1) >= 0.5 * np.linalg.norm(
            expected, axis=1
        )
        remove[a] |= broken
        remove[b] |= broken
    mapped[remove] = -1
    return {"jump_vertices": int(remove.sum()), "method": "local"}


def transfer(name, fit, source, *, max_gap=320.0):
    """Retain UV indices and physical pitch. Unsupported vertices become holes."""
    if not math.isfinite(max_gap) or max_gap <= 0:
        raise ValueError("Need a positive maximum gap in coarse voxels")
    pair, transform, sha = load(name, fit)
    return _map_surface(
        pair,
        source,
        transform,
        transform.x,
        sha,
        back=False,
        exact_scale=True,
        max_gap=max_gap,
        guard=lambda a, b, step: _cut_jumps(a, b, step, transform.matrix[:, :3]),
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sample", choices=sorted(SEALED))
    p.add_argument("fit", type=Path, help="Directory containing sealed.json and model.npz")
    p.add_argument("source", type=Path, help="Coarse native tifxyz directory")
    p.add_argument("--max-gap", type=float, default=320, help="Support radius in coarse voxels")
    p.add_argument("--reserve-gib", type=float, default=8)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args(argv)
    try:
        _space(args.out, args.reserve_gib, 0)
        result = transfer(args.sample, args.fit, args.source, max_gap=args.max_gap)
        _space(args.out, args.reserve_gib, result.xyz.nbytes + (1 << 20))
        result.save(args.out)
        print(f"Transferred {result.valid.sum()} vertices to {args.out}")
    except (ValueError, OSError, RuntimeError, MemoryError, np.linalg.LinAlgError) as exc:
        print(f"Local transfer failed. {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
