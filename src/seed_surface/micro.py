"""Measure, fit and score the half-micron PHerc. 500 P2 pair."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from . import _micro_blocks as blocks
from . import _mosaic
from .register import _space, load_fit, save_fit


def _progress(text):
    print(text, file=sys.stderr, flush=True)


def _pose(directory, *, fitted):
    pair, _, _, digest = load_fit(directory)
    if pair.name != blocks.pair().name:
        raise ValueError("Expected a PHerc0500P2-micro registration")
    report = json.loads((directory / "report.json").read_bytes())
    if fitted:
        if report.get("experiment") != blocks.EXPERIMENT:
            raise ValueError("Expected a micro fit")
        return np.asarray(report["pose"], float), digest
    # Reuse only the coarse overview's affine, never the starting spline.
    matrix = np.array(report["start"]["tile_affine"], float)
    if matrix.shape != (3, 4):
        raise ValueError("Expected a 3×4 XYZ tile affine")
    pose = np.eye(4)
    pose[:3, :3] = matrix[::-1, 2::-1]
    pose[:3, 3] = matrix[::-1, 3]
    return pose, digest


def _measure(args):
    fitted = args.split == "hold"
    pose, digest = _pose(args.source, fitted=fitted)
    doc = blocks.measure(
        pose, args.split, workers=args.workers, mirror=args.mirror, progress=_progress
    )
    doc["source_fit_sha"] = digest
    data = json.dumps(doc, allow_nan=False, separators=(",", ":")).encode()
    _space(args.out, args.reserve_gib, len(data))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=args.out.parent) as f:
        f.write(data)
        f.flush()
        os.link(f.name, args.out)


def _fit(args):
    pair = blocks.pair()
    start = time.monotonic()
    train = blocks.load(args.train, "train")
    data = train.strong_arrays()
    model = _mosaic.Mosaic(train.pose, data["centre"], data["peak"], data["phase"])
    doc = _mosaic.export(pair, model, progress=_progress)
    info = {
        "experiment": blocks.EXPERIMENT,
        "train_sha": train.digest,
        "pose": train.pose.tolist(),
        "training": train.counts,
        "measured_controls": len(model.x),
        "downweighted": model.downweighted,
        "knots": len(doc["fixed_landmarks"]),
        "match_order": "ZYX",
    }
    save_fit(args.out, args.reserve_gib, pair, doc, info, data, start)


def _score(args):
    from volreg import scoring

    tx, digest = _pose(args.fit, fitted=True)
    test = blocks.load(args.hold, "hold")
    if not np.array_equal(tx, test.pose):
        raise ValueError("Fitted and test grid poses differ")
    doc = json.loads((args.fit / "transform.json").read_bytes())
    out = {
        "experiment": blocks.EXPERIMENT,
        "transform_sha": digest,
        "test_sha": test.digest,
        "counts": test.counts,
        "evidence": "automatic peaks, no human decisions",
    }
    for k in ("strong", "all_measured"):
        units = test.units(strong=k == "strong")
        score = scoring.score(doc, None, True, blocks.pair().moving.um, units=units)
        out[k] = {"metrics": score, "numerical_check": scoring.bar_check(score)}
    print(json.dumps(out, allow_nan=False, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    measure = sub.add_parser("measure", help="Read the fixed CT grid and the fine pyramid")
    measure.add_argument("split", choices=["train", "hold"])
    measure.add_argument(
        "source", type=Path, help="For train use a register fit, for hold use the frozen micro fit"
    )
    measure.add_argument("--workers", type=int, default=4)
    measure.add_argument("--mirror", type=Path, help="Directory containing both Zarr volumes")
    fit = sub.add_parser("fit", help="Fit a two-way Villa transform without reading CT")
    fit.add_argument("train", type=Path, help="Training measurement file")
    score = sub.add_parser("score", help="Report Villa's scalar checks for automatic peaks")
    score.add_argument("fit", type=Path)
    score.add_argument("hold", type=Path, help="Held measurement file")
    for p in (measure, fit):
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--reserve-gib", type=float, default=8)
    args = parser.parse_args(argv)
    try:
        if args.action == "score":
            _score(args)
        else:
            _space(args.out, args.reserve_gib, 12 << 20)
            (_fit if args.action == "fit" else _measure)(args)
            _progress(f"Wrote {args.out}")
    except ImportError as exc:
        print(
            f"Load Villa's volume-registration pipeline and its dependencies. {exc}",
            file=sys.stderr,
        )
        return 1
    except (
        ValueError,
        TypeError,
        KeyError,
        OSError,
        RuntimeError,
        MemoryError,
        np.linalg.LinAlgError,
    ) as exc:
        print(f"Micro registration failed. {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
