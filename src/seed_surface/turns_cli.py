"""Review two-click winding constraints before attaching them to spiral patches."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from .turns import FIELDS, TurnVolume, decide, order, read_axis, winding_document
from .volume import GIB


def add_parser(sub):
    p = sub.add_parser(
        "turns", help="count windings from distinct recto clicks and export relative pairs"
    )
    p.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="JSON paths and scales for m7, recto, cos, nx, ny",
    )
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--pair", type=float, nargs=6, metavar=("X", "Y", "Z", "X2", "Y2", "Z2"))
    source.add_argument(
        "--pairs", type=Path, help="JSON object mapping pair names to two XYZ points each"
    )
    sense = p.add_mutually_exclusive_group(required=True)
    sense.add_argument(
        "--ordered", action="store_true", help="all input points given from inner to outer recto"
    )
    sense.add_argument(
        "--umbilicus", type=Path, help="estimate radial order from these XYZ control points"
    )
    p.add_argument("--volume-uuid", help="volume identifier for the spiral object store")
    p.add_argument(
        "--scale-factor",
        type=float,
        help="click coordinates per native voxel, e.g. 0.25 at level 2",
    )
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--cache-dir", type=Path)
    p.add_argument("--cache-gib", type=float, default=0.5, help="cache size per field")
    p.add_argument("--reserve-gib", type=float, default=8)
    p.add_argument("--max-gib", type=float, default=0.5, help="maximum crop per field")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=run)


def review(profiles, result, name):
    """Raster of responses in path order. Each row is a separate shifted path."""
    h, w = 268, 1000
    text = (50, 43, 32)
    sheet = np.full((h, w, 3), 250, "u1")

    def label(x, y, s, color=text):
        cv2.putText(sheet, s[:104], (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)

    label(12, 23, str(name)[:35])
    state = "candidate" if result["accepted"] else "review"
    label(405, 23, f"Turns  {result['turns']}     Agreement  {result['votes']:.1%}     {state}")
    t = profiles["t"]
    for i, k in enumerate(FIELDS[:3]):
        y = 39 + i * 62
        label(12, y + 26, k)
        values = cv2.resize(profiles[k], (880, 49), interpolation=cv2.INTER_LINEAR)
        sheet[y : y + 49, 93:973] = (244 - 0.82 * values[..., None]).clip(0, 255).astype("u1")
        for v in (0, 1):
            x = 93 + round((v - t[0]) / (t[-1] - t[0]) * 879)
            cv2.line(sheet, (x, y - 4), (x, y + 52), (165, 115, 8), 1)
    label(
        12,
        242,
        " / ".join(result["flags"])
        or "All checks passed. Confirm the geometry and direction before fitting.",
    )
    label(
        12,
        261,
        "Blue marks show the clicks in lexicographic XYZ order. Dark bands show predicted surfaces.",
    )
    return sheet


def run(args):
    if (args.volume_uuid is not None or args.scale_factor is not None) and (
        not (args.volume_uuid or "").strip()
        or args.scale_factor is None
        or not math.isfinite(args.scale_factor)
        or args.scale_factor <= 0
    ):
        raise ValueError("Supply --volume-uuid and a positive --scale-factor together")
    if (
        any(not math.isfinite(v) or v < 0 for v in (args.cache_gib, args.reserve_gib, args.max_gib))
        or args.max_gib <= 0
    ):
        raise ValueError("Use nonnegative byte limits and a positive crop limit")
    pairs = (
        json.loads(args.pairs.read_text())
        if args.pairs
        else {"1": np.array(args.pair).reshape(2, 3)}
    )
    if not isinstance(pairs, dict) or not pairs:
        raise ValueError("Supply at least one named pair")
    axis = read_axis(args.umbilicus) if args.umbilicus else None
    volume = TurnVolume.from_manifest(
        args.manifest,
        workers=args.workers,
        cache=args.cache_dir,
        cache_bytes=int(args.cache_gib * GIB),
        reserve_bytes=int(args.reserve_gib * GIB),
        max_bytes=int(args.max_gib * GIB),
    )
    records = []
    rows = []
    sheets = []
    args.out.mkdir(parents=True)
    start = time.monotonic()
    for i, (key, x) in enumerate(pairs.items()):
        prof = volume.sample(x)
        points, r = order(x, decide(prof), axis)
        records.append((key, points, r))
        rows.append(dict(name=key, clicks=np.asarray(x).tolist(), ordered=points.tolist(), **r))
        sheets.append(review(prof, r, key))
        if len(sheets) == 8 or i == len(pairs) - 1:
            page = "profiles.png" if i < 8 else f"profiles_{1 + i // 8:03d}.png"
            if not cv2.imwrite(str(args.out / page), np.vstack(sheets)):
                raise OSError(f"Could not write {page}")
            sheets.clear()
    doc = winding_document(records)
    if args.volume_uuid:
        doc["coordinates"] = {"volume_uuid": args.volume_uuid, "scale_factor": args.scale_factor}
    stats = {
        "queries": len(records),
        "suggested": len(doc["collections"]),
        "seconds": time.monotonic() - start,
        "bytes_fetched": sum(v.bytes_fetched for v, _ in volume.stores.values()),
    }
    for filename, value in [
        ("review.json", dict(**stats, pairs=rows)),
        ("relative_windings.json", doc),
    ]:
        with (args.out / filename).open("x") as f:
            json.dump(value, f, indent=2, allow_nan=False)
            f.write("\n")
    return stats
