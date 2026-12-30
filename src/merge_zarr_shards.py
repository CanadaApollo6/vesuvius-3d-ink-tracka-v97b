#!/usr/bin/env python3
"""Merge disjoint multi-GPU Z-shard Zarr v2 outputs from v9_runner.py into one verified Zarr v2 array.

Because v9_runner.py guarantees bit-exact tile parity across whole-volume and --z-range runs,
multiple GPUs can run disjoint stride-aligned (multiples of 192) --z-range bands in parallel and
merge their chunk files and SHA-256 receipts losslessly into a single Zarr v2 volume.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path


def _sha256_bytes(path: Path) -> bytes:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").digest()


def merge_shards(shards: list[Path], out: Path, *, link: bool = False) -> dict:
    if not shards:
        raise ValueError("Provide at least one shard directory to merge")
    base_zarray = None
    base_identity = None
    base_grid = None
    base_blend = None
    box_lo = [10**9, 10**9, 10**9]
    box_hi = [-1, -1, -1]
    seen_chunks: dict[str, tuple[bytes | None, Path]] = {}

    for sd in shards:
        zarr_p = sd / ".zarray"
        attrs_p = sd / ".zattrs"
        db_p = sd / ".receipts.sqlite"
        if not (zarr_p.is_file() and attrs_p.is_file() and db_p.is_file()):
            raise FileNotFoundError(f"Incomplete shard directory: {sd}")
        za = json.loads(zarr_p.read_text(encoding="utf-8"))
        at = json.loads(attrs_p.read_text(encoding="utf-8"))
        if not at.get("complete"):
            raise RuntimeError(f"Shard {sd} is marked complete=False; finish it before merging")
        if base_zarray is None:
            base_zarray = za
            base_identity = at["identity"]
            base_grid = at["grid"]
            base_blend = at["blend"]
        else:
            if za != base_zarray or at["identity"] != base_identity or at["grid"] != base_grid or at["blend"] != base_blend:
                raise ValueError(f"Shard {sd} metadata disagrees with {shards[0]}")
        lo, hi = at["box_xyz"]
        for k in range(3):
            box_lo[k] = min(box_lo[k], lo[k])
            box_hi[k] = max(box_hi[k], hi[k])
        # Verify disjointness (unless exact byte-identical chunk) and verify every receipt digest!
        with closing(sqlite3.connect(db_p)) as db:
            rows = db.execute("SELECT name, digest FROM chunks").fetchall()
        for name, digest in rows:
            cp = sd / name
            if digest is None:
                if cp.exists():
                    raise RuntimeError(f"Corrupt shard {sd}: empty receipt {name} still has file on disk")
            else:
                if not cp.is_file() or _sha256_bytes(cp) != digest:
                    raise RuntimeError(f"Digest mismatch for {cp}")
            if name in seen_chunks:
                prev_dig, prev_sd = seen_chunks[name]
                if prev_dig != digest:
                    raise ValueError(
                        f"Overlapping non-identical chunk {name} between {prev_sd} and {sd} "
                        f"(use stride=192-aligned disjoint --z-range boundaries!)"
                    )
            else:
                seen_chunks[name] = (digest, sd)

    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output directory {out} already exists and is non-empty")
    out.mkdir(parents=True, exist_ok=True)
    (out / ".zarray").write_text(json.dumps(base_zarray, sort_keys=True, indent=2), encoding="utf-8")
    merged_attrs = {
        "writer": "tracka_v9.runner/1",
        "identity": base_identity,
        "grid": base_grid,
        "box_xyz": [box_lo, box_hi],
        "blend": base_blend,
        "axes": ["z", "y", "x"],
        "value": "ink probability times 255",
        "complete": False,
    }
    (out / ".zattrs").write_text(json.dumps(merged_attrs, sort_keys=True, indent=2), encoding="utf-8")

    copied = 0
    empty = 0
    with closing(sqlite3.connect(out / ".receipts.sqlite")) as db:
        db.execute("CREATE TABLE IF NOT EXISTS chunks(name TEXT PRIMARY KEY, digest BLOB)")
        with db:
            for name, (digest, sd) in sorted(seen_chunks.items()):
                if digest is not None:
                    src_f = sd / name
                    dst_f = out / name
                    if link:
                        os.link(src_f, dst_f)
                    else:
                        shutil.copy2(src_f, dst_f)
                    copied += 1
                else:
                    empty += 1
                db.execute("INSERT INTO chunks VALUES (?, ?)", (name, digest))

    merged_attrs["complete"] = True
    (out / ".zattrs").write_text(json.dumps(merged_attrs, sort_keys=True, indent=2), encoding="utf-8")
    return {"shards": len(shards), "chunks_nonempty": copied, "chunks_empty": empty, "box_xyz": [box_lo, box_hi]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True, help="Merged Zarr v2 output directory")
    ap.add_argument("--link", action="store_true", help="Hardlink chunk files instead of copying (same filesystem)")
    ap.add_argument("shards", type=Path, nargs="+", help="Completed shard Zarr directories to merge")
    args = ap.parse_args()
    info = merge_shards(args.shards, args.out, link=args.link)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
