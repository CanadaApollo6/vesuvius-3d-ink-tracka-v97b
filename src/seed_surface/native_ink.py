"""Predict 3D ink from a whole CT scan, a Z range or a box with one fixed reader."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import compact_ink
from .cli import source_args


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    source_args(parser, "ct", ink_volume=True)
    region = parser.add_mutually_exclusive_group()
    region.add_argument("--z-range", nargs=2, type=int, metavar=("START", "STOP"),
                        help="half-open range in native Z voxels")
    region.add_argument("--box", nargs=6, type=int,
                        metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"),
                        help="keep just this half-open region in the full scan frame")
    parser.add_argument("--weights", type=Path, help="folder containing m7 and Reader v3 and v4")
    parser.add_argument("--plan", action="store_true", help="read metadata only and estimate output size")
    parser.add_argument("--resume", action="store_true", help="verify and resume an existing run")
    parser.add_argument("--strip-width", type=int, default=4, help="lateral tile count per strip")
    parser.add_argument("--reuse-mib", type=int, default=0,
                        help="RAM budget for compressed predictions shared by strips (default 0)")
    parser.add_argument("--stride", type=int, choices=compact_ink.STRIDES, default=compact_ink.GRID.stride,
                        help="spacing between 256-voxel cubes (192 by default, 128 for more overlap)")
    parser.add_argument("--host-skip", action="store_true", help="store the long m7 skip on the CPU")
    parser.add_argument("--triton", action="store_true",
                        help="use the optional CUDA projection with the same fixed model")
    parser.set_defaults(reader="twin", projection="both", blend="nonzero")
    args = parser.parse_args(argv)
    try:
        report = compact_ink.run(args, triton=args.triton, stride=args.stride)
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
