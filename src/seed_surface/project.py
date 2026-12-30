"""Build and apply the two-way Villa spline for PHerc. 139 part 2."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

from . import material, register, registration
from .frames import _check_source

NAME = "PHerc0139-part2"
MAX_CYCLE = 0.5


def transfer(fit, source, *, back=False, max_gap=320.0):
    """Return a grid with native physical spacing and only supported, reversible cells."""
    if not math.isfinite(max_gap) or max_gap <= 0:
        raise ValueError("Need a positive maximum gap in coarse voxels")
    pair, correction, sites, sha = register.load_fit(fit)
    if pair.name != NAME:
        raise ValueError(f"Expected a fit for {NAME}")
    _check_source(source, pair.moving if back else pair.fixed)
    forward, reverse = (
        (correction, correction.inverted()) if back else (correction.inverted(), correction)
    )

    def guard(source_xyz, mapped, step):
        # Test the coordinates that a downstream tifxyz reader will see.
        usable = (mapped >= 0).all(-1) & (mapped > 0).any(-1)
        index = np.flatnonzero(usable)
        result = mapped.reshape(-1, 3)
        rejected = 0
        worst = 0.0
        for start in range(0, len(index), 4096):
            ids = index[start : start + 4096]
            expected = source_xyz.reshape(-1, 3)[ids]
            restored = reverse.apply(result[ids].astype(float))
            errors = np.linalg.norm(restored - expected, axis=1)
            if back:
                errors *= pair.scale
            keep = np.isfinite(errors) & (errors <= MAX_CYCLE)
            result[ids[~keep]] = -1
            rejected += int((~keep).sum())
            worst = max(worst, float(errors[keep].max(initial=0)))
        stats = material._cut_jumps(source_xyz, mapped, step, forward.matrix[:, :3])
        return dict(stats, method="projected", cycle_rejected=rejected, max_cycle_coarse=worst)

    return register._map_surface(
        pair, source, forward, sites, sha, back=back, max_gap=max_gap, exact_scale=True, guard=guard
    )


def _project(model, *, bits=17):
    """Approximate a local displacement field with a single radial spline.

    The field contributes Sobol targets near measured tissue. Each observed
    displacement contributes a second constraint with its own weight. Retain
    the affine null space and penalise both bending and large coefficients.
    """
    from scipy.linalg.blas import dsyrk
    from scipy.spatial.distance import cdist
    from scipy.stats import qmc

    x = model.x
    count = len(x)
    centre = x.mean(0)
    unit = qmc.Sobol(3, seed=13945, scramble=True).random_base2(bits)
    probes = unit * (np.ptp(x, axis=0) + 512) + x.min(0) - 256
    distance = model.tree.query(probes)[0]
    keep = distance < 350
    probes = probes[keep]
    residual = model.apply(probes) - model._base(probes)
    weight = (1 + (distance[keep] / 170) ** 4) ** -1

    def design(z):
        return np.column_stack([-cdist(z, x) / 256, (z - centre) / 256, np.ones(len(z))])

    # A full design for this scan needs over 4 GB. Accumulate in blocks.
    gram = np.zeros((count + 4, count + 4), order="F")
    rhs = np.zeros((count + 4, 3))
    for start in range(0, len(probes), 640):
        rows = slice(start, start + 640)
        w = np.sqrt(weight[rows])[:, None]
        a = design(probes[rows]) * w
        rhs += a.T @ (residual[rows] * w)
        gram = dsyrk(1.0, a.T, 1.0, gram, overwrite_c=1, lower=1)
    gram = np.tril(gram) + np.tril(gram, -1).T
    at = design(x)
    basis = np.vstack([at[:, count:], np.zeros((4, 4))])
    measured = at * np.sqrt(model.w[:, None])
    gram += (measured.T @ measured) * 4
    rhs += 4 * (at.T @ (model.w[:, None] * model.residual))
    matrix = np.block([[gram, basis], [basis.T, np.zeros((4, 4))]])
    matrix[:count, :count] += 0.30 * at[:, :count]
    matrix[np.arange(count), np.arange(count)] += 0.03
    beta = np.linalg.solve(matrix, np.vstack([rhs, np.zeros((4, 3))]))[:-4]
    if not np.isfinite(beta).all() or np.max(np.abs(basis.T @ beta)) >= 1e-5:
        raise ValueError("Unstable spline projection")
    return model._base(x) + at @ beta


def rebuild(teacher, out, *, reserve_gib=8.0):
    """Fit both directions from predicted knot partners. Preserve the measured pairs."""
    start = time.monotonic()
    pair, model, seal = material.load(NAME, teacher)
    register._space(out, reserve_gib, 16 << 20)
    predicted = _project(model)
    doc = registration.fit_spline(pair, predicted, model.x)
    info = {
        "teacher": seal,
        "projected": True,
        "measured_controls": len(model.x),
        "note": "Fixed support is measured. Moving correspondences are predictions of a projected field.",
    }
    arrays = {"fixed": model.x, "projected": predicted}
    register.save_fit(out, reserve_gib, pair, doc, info, arrays, start)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("rebuild", help="Refit both directions from the sealed local map")
    build.add_argument("teacher", type=Path, help="Directory with sealed.json and model.npz")
    warp = commands.add_parser("surface", help="Transfer a native tifxyz grid")
    warp.add_argument("fit", type=Path, help="Directory with transform.json and report.json")
    warp.add_argument("source", type=Path)
    warp.add_argument("--back", action="store_true", help="Transfer from fine to coarse")
    warp.add_argument(
        "--max-gap", type=float, default=320.0, help="Support radius in coarse voxels"
    )
    for sub in (build, warp):
        sub.add_argument("--out", required=True, type=Path)
        sub.add_argument("--reserve-gib", type=float, default=8)
    args = parser.parse_args(argv)
    try:
        register._space(args.out, args.reserve_gib, 0)
        if args.command == "rebuild":
            rebuild(args.teacher, args.out, reserve_gib=args.reserve_gib)
            print(args.out / "transform.json")
        else:
            grid = transfer(args.fit, args.source, back=args.back, max_gap=args.max_gap)
            register._space(args.out, args.reserve_gib, grid.xyz.nbytes + (1 << 20))
            grid.save(args.out)
            print(
                f"Transferred {grid.valid.sum()} of {grid.details['input_vertices']} vertices to {args.out}"
            )
    except (ValueError, OSError, RuntimeError, MemoryError, np.linalg.LinAlgError) as exc:
        print(f"Projected registration failed. {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
