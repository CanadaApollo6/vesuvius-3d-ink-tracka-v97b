"""Check repeated TIFXYZ placements in a shared native scan. No CT reads."""

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from tifffile import TiffFileError

from . import render, retrace


def _label(value):
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return str(value)
    if not isinstance(value, str) or not value.strip().rstrip("/") or value != value.strip():
        raise ValueError("Expected a nonempty native frame ID")
    return value.rstrip("/")


def _metadata(path):
    meta = json.loads((path / "meta.json").read_bytes())
    if (
        not isinstance(meta, dict)
        or meta.get("format", "tifxyz") != "tifxyz"
        or not isinstance(meta.get("seed_surface", {}), dict)
    ):
        raise ValueError("Invalid TIFXYZ metadata")
    if os.path.lexists(path / "mask.tif"):
        raise ValueError("Apply the separate mask to XYZ before comparing")
    scale = meta.get("scale")
    if (
        not isinstance(scale, list)
        or len(scale) != 2
        or any(type(n) not in (int, float) or not math.isfinite(n) or n <= 0 for n in scale)
    ):
        raise ValueError("Invalid scale")
    info = meta.get("seed_surface", {})
    ids = set()
    for obj in (meta, info):
        # A transferred surface carries its previous frame as provenance.
        keys = [
            "volume",
            "volume_uuid",
            "target_volume",
            "to_volume" if "to_volume" in obj else "source_volume",
        ]
        ids.update(_label(obj[k]) for k in keys if k in obj)
        for name in ("coordinates", "coordinate_binding"):
            if name in obj:
                binding = obj[name]
                if (
                    not isinstance(binding, dict)
                    or type(binding.get("scale_factor")) not in (int, float)
                    or binding["scale_factor"] != 1
                ):
                    raise ValueError("Expected native scan coordinates")
                ids.add(_label(binding.get("volume_uuid")))
    scrolls = {_label(d["scroll"]) for d in (meta, info) if "scroll" in d}
    if "voxelsize" in meta:
        p = meta["voxelsize"]
        if type(p) not in (float, int) or not math.isfinite(p) or p <= 0:
            raise ValueError("Invalid voxelsize")
    return ids, scrolls, meta.get("voxelsize")


def _frame(a, b, volume):
    if volume is None and (not a[0] or not b[0]):
        raise ValueError("Unbound mesh. Confirm both frames with --volume ID")
    names = a[0] | b[0]
    if volume is not None:
        names.add(_label(volume))
    if len(names) != 1 or len(a[1] | b[1]) > 1:
        raise ValueError("Conflicting scrolls or volume IDs")
    if a[2] is not None and b[2] is not None and not math.isclose(a[2], b[2], rel_tol=1e-5):
        raise ValueError("Conflicting voxel sizes")
    return names.pop(), a[2] or b[2]


def _grid(path, bound):
    xyz, pitch = render.read_surface(path, fractional=True)
    mesh = retrace.Grid(xyz, pitch)
    return mesh, {
        "xyz_sha256": hashlib.sha256(xyz.astype("<f4", copy=False)).hexdigest(),
        "shape_yx": xyz.shape[:2],
        "pitch": pitch,
        "bound": bound,
    }


def _direction(a, b, pitch_um, gap, prefix, arrays):
    m = retrace.compare(a, b, gap=gap)
    area = float(a.area[m.keep].sum())
    if arrays is not None:
        for k, v in dict(ij=a.ij, source=a.xy, xyz=a.mid, area=a.area, **vars(m)).items():
            arrays[prefix + "_" + k] = v
    return {
        "cells": len(a.ij),
        "within_four": int((m.distance <= 4).sum()),
        "accepted": int(m.keep.sum()),
        "opposite": int((m.face < 0).sum()),
        "area_voxels2": float(a.area.sum()),
        "accepted_voxels2": area,
        "accepted_cm2": None if pitch_um is None else area * (pitch_um / 10000) ** 2,
        "median_distance": float(np.median(m.distance[m.keep])) if m.keep.any() else None,
    }


def _write(path, report, arrays):
    # Publish a complete, new file. A concurrent writer can never replace an index.
    with tempfile.NamedTemporaryFile(dir=path.parent) as f:
        np.savez_compressed(f, report=report, **arrays)
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    p.add_argument("--volume", help="confirm the native frame of any unbound input")
    p.add_argument("--out", type=Path, help="also write both per-cell maps to a new NPZ")
    p.add_argument(
        "--gap",
        type=float,
        default=64.0,
        help="reject distant grid branches beyond this canvas radius in pixels",
    )
    args = p.parse_args(argv)
    try:
        if args.out and (os.path.lexists(args.out) or not args.out.parent.is_dir()):
            raise ValueError("Choose a new output in an existing directory")
        ma, mb = _metadata(args.a), _metadata(args.b)
        volume, um = _frame(ma, mb, args.volume)
        a, first = _grid(args.a, bool(ma[0]))
        b, second = _grid(args.b, bool(mb[0]))
        report = {
            "version": 1,
            "volume": volume,
            "voxel_um": um,
            "gap": args.gap,
            "a": first,
            "b": second,
        }
        arrays = {} if args.out else None
        for key, s, t in [("a_to_b", a, b), ("b_to_a", b, a)]:
            report[key] = _direction(s, t, um, args.gap, key, arrays)
        doc = json.dumps(report, allow_nan=False, sort_keys=True, indent=2)
        if args.out:
            _write(args.out, doc, arrays)
    except (ValueError, OSError, OverflowError, TiffFileError) as e:
        print(e, file=sys.stderr)
        return 2
    print(doc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
