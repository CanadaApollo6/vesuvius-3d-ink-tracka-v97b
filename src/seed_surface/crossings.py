"""Find signed normal crossings on one TIFXYZ mesh or between two from one scan."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from tifffile import TiffFileError

from . import normal_crossings, retrace_cli


def same_surface(a, hits):
    """Keep a second hit only after confirming the center as the first hit."""
    recovered = (np.abs(hits.depth[:, 0]) <= 1.0e-5) & (
        np.linalg.norm(hits.xy[:, 0] - a.xy, axis=1) <= 1.0e-5
    )
    other = recovered & np.isfinite(hits.depth[:, 1])
    gap = np.linalg.norm(hits.xy[:, 1] - a.xy, axis=1)
    near = other & (gap > 64) & (np.abs(hits.depth[:, 1]) <= 4)
    return (
        {
            "cells": len(a.mid),
            "recovered": int(recovered.sum()),
            "second": int(other.sum()),
            "near_nonlocal": int(near.sum()),
        },
        recovered,
        near,
    )


def _direction(a, b, key, args, arrays):
    hits = normal_crossings.intersect(b, a.mid, a.normal, limit=args.limit, cosine=args.cosine)
    if key == "self":
        record, recovered, near = same_surface(a, hits)
        if args.out:
            arrays["self_recovered"], arrays["self_near_nonlocal"] = recovered, near
    else:
        record = {
            "cells": len(a.mid),
            "hits": int(np.isfinite(hits.depth[:, 0]).sum()),
            "two": int(np.isfinite(hits.depth[:, 1]).sum()),
            "ambiguous": int(hits.ambiguous.sum()),
            "opposite": int((hits.dot[:, 0] < 0).sum()),
        }
    if args.out:
        for name, field in (
            ("ij", a.ij),
            ("source", a.xy),
            ("xyz", a.mid),
            ("normal", a.normal),
            ("depth", hits.depth),
            ("xy", hits.xy),
            ("dot", hits.dot),
            ("ambiguous", hits.ambiguous),
        ):
            arrays[key + "_" + name] = field
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", nargs="?", type=Path, help="omit to check A for internal overlaps")
    parser.add_argument("--volume", help="confirm the native frame for unbound inputs")
    parser.add_argument("--limit", type=float, default=48.0, help="reach in voxels on each side")
    parser.add_argument("--cosine", type=float, default=0.9, help="minimum absolute normal cosine")
    parser.add_argument("--out", type=Path, help="write all hits and the report to a new NPZ")
    args = parser.parse_args(argv)
    try:
        if args.out and (os.path.lexists(args.out) or not args.out.parent.is_dir()):
            raise ValueError("Choose a new output in an existing directory")
        ma = retrace_cli._metadata(args.a)
        mb = retrace_cli._metadata(args.b) if args.b else ma
        volume, um = retrace_cli._frame(ma, mb, args.volume)
        a, meta = retrace_cli._grid(args.a, bool(ma[0]))
        report = {
            "version": 1,
            "volume": volume,
            "voxel_um": um,
            "a": meta,
            "limit": args.limit,
            "cosine": args.cosine,
        }
        arrays = {}
        if args.b:
            b, report["b"] = retrace_cli._grid(args.b, bool(mb[0]))
            report["a_to_b"] = _direction(a, b, "a_to_b", args, arrays)
            report["b_to_a"] = _direction(b, a, "b_to_a", args, arrays)
        else:
            report["self"] = _direction(a, a, "self", args, arrays)
        doc = json.dumps(report, allow_nan=False, sort_keys=True, indent=2)
        if args.out:
            retrace_cli._write(args.out, doc, arrays)
    except (ValueError, OSError, OverflowError, TiffFileError) as e:
        print(e, file=sys.stderr)
        return 2
    print(doc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
