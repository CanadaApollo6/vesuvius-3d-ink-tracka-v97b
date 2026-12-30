"""Fit a pair of CT volumes or transfer a tifxyz or VolCart OBJ surface."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ._obj import transfer_obj
from .registration import ScanPair, register, solver
from .render import _quads, read_surface
from .tracer import Surface
from .volume import GIB


def _space(path, reserve, extra):
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    if not math.isfinite(reserve) or reserve < 0:
        raise ValueError("Expected a finite nonnegative disk reserve")
    ancestor = next(p for p in path.absolute().parents if p.exists())
    if shutil.disk_usage(ancestor).free < reserve * GIB + extra:
        raise OSError(f"Insufficient space to write {path} and retain {reserve:g} GiB")


def _write(path, doc):
    path.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")


def _fit(args):
    pair = ScanPair.named(args.sample)
    start = time.monotonic()

    def status(message):
        print(f"{pair.name}  {time.monotonic() - start:7.1f}s  {message}", flush=True)

    doc, info, rows, spots = register(
        pair,
        workers=args.workers,
        mirror=args.mirror,
        even_only=args.even_only,
        extra_native=args.extra_native,
        progress=status,
    )
    n = info.get("native", len(spots))
    arrays = {"rows": rows, "spots": spots[:n], "extra": spots[n:]}
    save_fit(args.out, args.reserve_gib, pair, doc, info, arrays, start)
    status(str(args.out / "transform.json"))


def save_fit(dest, reserve_gib, pair, doc, info, arrays, start):
    """Commit the warp, its support and its volume IDs as a single directory."""
    _space(dest, reserve_gib, sum(x.nbytes for x in arrays.values()) + (12 << 20))
    dest.parent.mkdir(exist_ok=True, parents=True)
    stage = Path(tempfile.mkdtemp(dir=dest.parent, prefix=".volreg-"))
    try:
        _write(stage / "transform.json", doc)
        # volreg.cli new looks up either the start file's name or NAME.json.
        volumes = {
            "fixed": pair.fixed.url.rstrip("/"),
            "moving": pair.moving.url.rstrip("/"),
            "fixed_voxel_size_um": pair.fixed.um,
            "moving_voxel_size_um": pair.moving.um,
        }
        _write(stage / "manifest.json", {"transform.json": volumes, pair.name + ".json": volumes})
        base = {k: v for k, v in doc.items() if k != "deformation"}
        _write(stage / "affine.json", dict(base, schema_version="1.0.0"))
        np.savez_compressed(stage / "matches.npz", **arrays)
        digest = hashlib.sha256((stage / "transform.json").read_bytes()).hexdigest()
        info.update(
            sample=pair.name,
            fixed=pair.fixed.id,
            moving=pair.moving.id,
            sha=digest,
            seconds=time.monotonic() - start,
        )
        _write(stage / "report.json", info)
        _space(dest, reserve_gib, 0)
        stage.rename(dest)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def load_fit(directory):
    """Load the two directions together. An affine-only file cannot supply the inverse bend."""
    directory = Path(directory)
    raw = (directory / "transform.json").read_bytes()
    try:
        report = json.loads((directory / "report.json").read_bytes())
        if hashlib.sha256(raw).hexdigest() != report["sha"]:
            raise ValueError("Transform and report do not match")
        pair = ScanPair.named(report["sample"])
        doc = json.loads(raw)
        if (
            report["fixed"] != pair.fixed.id
            or report["moving"] != pair.moving.id
            or doc["fixed_volume"] != pair.fixed.filename
            or doc["schema_version"] != "1.3.0"
        ):
            raise ValueError("Unexpected transform version or scan pair")
        matrix = np.asarray(doc["transformation_matrix"], dtype=float)
        controls = np.asarray(doc["fixed_landmarks"], dtype=float)
        if (
            matrix.shape != (3, 4)
            or not np.isfinite(matrix).all()
            or not pair.valid_linear(matrix[:, :3])
            or controls.ndim != 2
            or controls.shape[1] != 3
            or len(controls) < 16
            or not np.isfinite(controls).all()
        ):
            raise ValueError("Malformed fitted transform")
        # The micro-scan fit appends approximation knots after the measured rows.
        # Only an observation can support transferring a vertex on either scan.
        n = report.get("measured_controls", len(controls))
        if type(n) is not int or not 16 <= n <= len(controls):
            raise ValueError("Invalid count of measured support points")
        correction = solver().correction_from_json(matrix, doc["deformation"])
        if correction.inverse is None:
            raise ValueError("Transform missing inverse deformation")
        return pair, correction, controls[:n], report["sha"]
    except (TypeError, KeyError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError("Malformed registration files") from exc


@dataclass(frozen=True)
class _Sampling:
    step: float
    pixel_um: float


def transfer(fit, source, *, back=False, max_gap=800.0, exact_scale=False):
    """Map the original vertices. Keep each index, exclude poorly supported cells.

    `max_gap` is measured in fixed-scan voxels regardless of direction.
    """
    if not math.isfinite(max_gap) or max_gap <= 0:
        raise ValueError("Need a positive maximum gap in coarse voxels")
    pair, correction, controls, sha = load_fit(fit)
    transform = correction if back else correction.inverted()
    return _map_surface(
        pair, source, transform, controls, sha, back=back, max_gap=max_gap, exact_scale=exact_scale
    )


def _map_surface(pair, source, transform, controls, sha, *, back, max_gap, exact_scale, guard=None):
    """Shared coarse-distance support, scale conversion and tifxyz cell filtering."""
    src, dst = (pair.moving, pair.fixed) if back else (pair.fixed, pair.moving)
    xyz, pitch = read_surface(source, fractional=True)
    target_pitch = pitch * src.um / dst.um
    if exact_scale:
        # Native tifxyz supports fractional scales. In particular the ten
        # public .55 µm meshes are spaced at 156.98 voxels per vertex.
        if not math.isfinite(target_pitch) or not 1 <= target_pitch <= max(dst.shape):
            raise ValueError("Unusable physical spacing for this scan")
        step = target_pitch
    else:
        if not math.isfinite(target_pitch) or not 1 <= round(target_pitch) <= 128:
            raise ValueError("Pitch outside 1 to 128 voxels. Use --exact-scale for tifxyz.")
        step = round(target_pitch)
    valid = (xyz >= 0).all(2) & (xyz > 0).any(2) & (xyz < src.shape[::-1]).all(2)
    ij = np.flatnonzero(valid)
    out = np.full_like(xyz, -1)
    tree = cKDTree(controls)
    for start in range(0, len(ij), 4096):
        index = ij[start : start + 4096]
        x = xyz.reshape(-1, 3)[index].astype(float)
        y = transform.apply(x)
        distance, _ = tree.query(y if back else x)
        # Check bounds at the precision that will actually be saved.
        y = y.astype(out.dtype)
        good = (distance <= max_gap) & (y >= 0).all(1) & (y < dst.shape[::-1]).all(1)
        out.reshape(-1, 3)[index[good]] = y[good]
    audit = {} if guard is None else guard(xyz, out, step)
    cells, _ = _quads(out, step)
    if not cells.any():
        raise ValueError("No supported surface cells in the other scan")
    use = np.zeros(valid.shape, bool)
    for y in range(2):
        for x in range(2):
            use[y : y + len(cells), x : x + cells.shape[1]] |= cells
    out[~use] = -1
    details = {
        "registration": sha,
        "from_volume": src.id,
        "to_volume": dst.id,
        "reverses_handedness": pair.reflection,
        "input_vertices": int(valid.sum()),
        "supported_vertices": int(use.sum()),
        "max_gap_coarse_voxels": max_gap,
        "source_pitch": pitch,
        "target_pitch_before_rounding": target_pitch,
        **audit,
    }
    return Surface(out, _Sampling(step, dst.um), (), details)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    fit = sub.add_parser("fit", help="Estimate a thin-plate spline directly from two CT scans")
    fit.add_argument("sample", help="Sample name, e.g. PHerc1203")
    fit.add_argument("--workers", type=int, default=4)
    fit.add_argument(
        "--extra-native",
        type=int,
        help="Additional native CT probes, 0 to 6000 (default 1700 at 2x, 0 at 4x)",
    )
    fit.add_argument("--mirror", type=Path, help="Directory containing both masked Zarr volumes")
    fit.add_argument(
        "--even-only", action="store_true", help="Reserve odd axial eighths for native checks"
    )
    surface = sub.add_parser("surface", help="Transfer a tifxyz surface from coarse to fine")
    surface.add_argument(
        "--exact-scale",
        action="store_true",
        help="Preserve physical grid spacing, including fractional pitches outside render's range",
    )
    obj = sub.add_parser("obj", help="Transfer a VolCart OBJ, keeping material references and UVs")
    for p, help_text in ((surface, "Source tifxyz directory"), (obj, "Source OBJ file")):
        p.add_argument("fit", type=Path, help="Directory written by fit")
        p.add_argument("source", type=Path, help=help_text)
        p.add_argument("--back", action="store_true", help="Map from fine to coarse instead")
        p.add_argument(
            "--max-gap",
            type=float,
            default=800,
            help="Maximum distance to a landmark in coarse voxels",
        )
    for p in (fit, surface, obj):
        p.add_argument("--out", required=True, type=Path)
        p.add_argument("--reserve-gib", type=float, default=8)
    args = parser.parse_args(argv)
    try:
        _space(args.out, args.reserve_gib, 12 << 20 if args.action == "fit" else 0)
        if args.action == "fit":
            _fit(args)
        elif args.action == "obj":
            data = transfer_obj(
                args.source, load_fit(args.fit), back=args.back, max_gap=args.max_gap
            )
            _space(args.out, args.reserve_gib, len(data))
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=args.out.parent) as f:
                f.write(data)
                f.flush()
                os.link(f.name, args.out)
            print(f"Transferred OBJ to {args.out}")
        else:
            result = transfer(
                args.fit,
                args.source,
                back=args.back,
                max_gap=args.max_gap,
                exact_scale=args.exact_scale,
            )
            _space(args.out, args.reserve_gib, result.xyz.nbytes + (1 << 20))
            result.save(args.out)
            print(f"Transferred {result.valid.sum()} vertices to {args.out}")
    except (ValueError, OSError, RuntimeError, MemoryError, np.linalg.LinAlgError) as exc:
        print(f"Registration failed. {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
