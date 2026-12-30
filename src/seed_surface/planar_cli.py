"""Review a constrained same-winding proposal in a horizontal or vertical slice."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from . import planar
from .turns import TurnVolume
from .volume import GIB, ChunkStore


def open_fields(manifest, **opts):
    path = Path(manifest)
    volume = TurnVolume.from_manifest(path, **opts)
    item = json.loads(path.read_text()).get("grad")
    if not (
        isinstance(item, list)
        and len(item) == 2
        and isinstance(item[0], str)
        and isinstance(item[1], (int, float))
        and math.isfinite(item[1])
        and item[1] > 0
    ):
        raise ValueError("Add a grad path and positive scale to the field manifest")
    src, scale = item
    if not src.startswith(("https://", "http://")):
        src = path.parent / src
    return {**volume.stores, "grad": (ChunkStore(src, **opts), scale)}


def add_line_parser(sub):
    p = sub.add_parser("lines", help="propose a same-winding trace between two recto clicks")
    p.add_argument(
        "--manifest",
        required=True,
        type=Path,
        help="paths and scales for m7, recto, cos, nx, ny, grad",
    )
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--pair", nargs=6, type=float, metavar=("X", "Y", "Z", "X2", "Y2", "Z2"))
    source.add_argument("--pairs", type=Path, help="mapping from names to pairs of XYZ coordinates")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--cache-dir", type=Path)
    p.add_argument("--cache-gib", type=float, default=0.5, help="per field")
    p.add_argument("--max-gib", type=float, default=0.25, help="maximum volume read per field")
    p.add_argument("--reserve-gib", type=float, default=8)
    p.add_argument("--volume-uuid")
    p.add_argument("--scale-factor", type=float, help="click coordinates per native voxel")
    p.add_argument("--out", required=True, type=Path)
    p.set_defaults(run=run)


def diagnostic(r):
    return {k: v for k, v in r.items() if not isinstance(v, np.ndarray)}


def review(plane, r, name):
    """Show the unmarked slice above an exact copy with the predicted path."""
    offset = r["offset"]
    mid = len(plane["y"]) // 2
    lo = max(0, int(np.floor(mid + offset.min())) - 50)
    hi = min(2 * mid + 1, int(np.ceil(mid + offset.max())) + 51)
    sl = np.s_[lo:hi]
    score = np.mean([plane[k][:, sl] for k in ("m7", "recto", "cos")], axis=0)
    width = len(score)
    scale = min(2.0, 1800 / width)
    rows = max(1, round(score.shape[1] * scale))
    cols = max(1, round(width * scale))
    image = cv2.cvtColor(
        cv2.resize(score.T.astype("u1"), (cols, rows), interpolation=cv2.INTER_LINEAR),
        cv2.COLOR_GRAY2BGR,
    )
    colored = image.copy()
    color = (110, 240, 40) if r["accepted"] else (90, 176, 255)
    xy = np.array([np.arange(width), mid + offset - lo]).T
    pts = np.int32(np.round((xy + 0.5) * scale - 0.5))
    cv2.polylines(colored, [pts], False, color, 1, lineType=cv2.LINE_AA)
    for edge in (pts[0], pts[-1]):
        cv2.circle(colored, edge, 4, color, 1, lineType=cv2.LINE_AA)
    body = np.vstack([image, np.full((4, cols, 3), 245, "u1"), colored])
    out = np.full((len(body) + 68, max(760, cols + 28), 3), 242, "u1")
    out[54 : 54 + len(body), 14 : 14 + cols] = body
    status = ", ".join(r["flags"]) or "proposal"
    text = (46, 37, 19)
    cv2.putText(
        out,
        str(name)[:45] + " / " + status,
        (14, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        text,
        1,
        cv2.LINE_AA,
    )
    line = f"Mean of 3 predictions | endpoint release {r['release']:.1f} | cost gap {r['gap']:.1f} | normal travel {r['crossing']:.1f}"
    cv2.putText(out, line, (14, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.45, text, 1, cv2.LINE_AA)
    return out


def run(args):
    if (args.volume_uuid is not None or args.scale_factor is not None) and (
        not (args.volume_uuid or "").strip()
        or args.scale_factor is None
        or not math.isfinite(args.scale_factor)
        or args.scale_factor <= 0
    ):
        raise ValueError("Supply --volume-uuid with a positive --scale-factor")
    if (
        any(not math.isfinite(x) or x < 0 for x in [args.cache_gib, args.reserve_gib, args.max_gib])
        or args.max_gib <= 0
    ):
        raise ValueError("Expected nonnegative disk limits and a positive crop limit")
    pairs = (
        json.loads(args.pairs.read_text())
        if args.pairs
        else {"1": np.array(args.pair).reshape(2, 3)}
    )
    if not isinstance(pairs, dict) or not pairs:
        raise ValueError("Specify at least one named pair")
    stores = open_fields(
        args.manifest,
        workers=args.workers,
        cache=args.cache_dir,
        cache_bytes=int(args.cache_gib * GIB),
        max_bytes=int(args.max_gib * GIB),
        reserve_bytes=int(args.reserve_gib * GIB),
    )
    records = []
    rows = []
    args.out.mkdir(parents=True)
    start = time.monotonic()
    for i, (name, points) in enumerate(pairs.items(), 1):
        ab = planar.segment(points)["clicks"]
        rev = tuple(ab[0]) > tuple(ab[1])
        plane = planar.sample_plane(stores, ab[::-1] if rev else ab)
        r = planar.solve(plane)
        img = f"{i:05d}.png"
        if not cv2.imwrite(str(args.out / img), review(plane, r, name)):
            raise OSError("Could not save " + img)
        path = r["path"][::-1] if rev else r["path"]
        rows.append(dict(name=name, image=img, path=planar.sparse(path).tolist(), **diagnostic(r)))
        records.append((name, {"accepted": r["accepted"], "path": path}))
    doc = planar.collection(records)
    if args.volume_uuid:
        doc["coordinates"] = {"volume_uuid": args.volume_uuid, "scale_factor": args.scale_factor}
    stats = {
        "queries": len(rows),
        "suggested": len(doc["collections"]),
        "seconds": time.monotonic() - start,
        "bytes_fetched": sum(v.bytes_fetched for v, _ in stores.values()),
    }
    for file, data in [("review.json", dict(**stats, lines=rows)), ("same_windings.json", doc)]:
        with (args.out / file).open("x") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")
    return stats
