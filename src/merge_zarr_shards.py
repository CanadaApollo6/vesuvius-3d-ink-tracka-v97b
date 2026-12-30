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


def merge_shards(shards: list[Path], out: Path, *, link: bool = False, allow_gaps: bool = False) -> dict:
    if not shards:
        raise ValueError("Provide at least one shard directory to merge")
    base_zarray = None
    base_identity = None
    base_grid = None
    base_blend = None
    box_lo = [10**9, 10**9, 10**9]
    box_hi = [-1, -1, -1]
    shard_boxes: list[tuple[list[int], list[int], Path]] = []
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
        lo, hi = [int(v) for v in at["box_xyz"][0]], [int(v) for v in at["box_xyz"][1]]
        if any(hi[k] <= lo[k] for k in range(3)):
            raise ValueError(f"Shard {sd} has degenerate box_xyz={at['box_xyz']}")
        shard_boxes.append((lo, hi, sd))
        for k in range(3):
            box_lo[k] = min(box_lo[k], lo[k])
            box_hi[k] = max(box_hi[k], hi[k])
        # Verify disjointness (unless exact byte-identical chunk) and verify every receipt digest!
        with closing(sqlite3.connect(db_p)) as db:
            rows = db.execute("SELECT name, digest FROM chunks").fetchall()
        shard_names = set()
        for name, digest in rows:
            shard_names.add(name)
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
        # Verify the shard itself has receipts for every chunk inside its own declared box_xyz
        cz_s, cy_s, cx_s = (int(c) for c in za["chunks"])
        for cz in range(int(lo[2]) // cz_s, (int(hi[2]) - 1) // cz_s + 1):
            for cy in range(int(lo[1]) // cy_s, (int(hi[1]) - 1) // cy_s + 1):
                for cx in range(int(lo[0]) // cx_s, (int(hi[0]) - 1) // cx_s + 1):
                    cname = f"{cz}.{cy}.{cx}"
                    if cname not in shard_names:
                        raise RuntimeError(f"Corrupt shard {sd}: missing chunk receipt {cname} for declared box_xyz={at['box_xyz']}")

    # Verify contiguous voxel & chunk coverage across the entire merged bounding box unless --allow-gaps is passed
    if not allow_gaps:
        # 1. Every interior shard face (strictly inside [box_lo, box_hi]) MUST be aligned to the chunk stride
        #    so partial-chunk gaps (e.g. [0, 128) + [192, 384) inside 192-vx chunks) can never slip past!
        chunk_xyz = (int(base_zarray["chunks"][2]), int(base_zarray["chunks"][1]), int(base_zarray["chunks"][0]))
        for lo, hi, sd in shard_boxes:
            for k, ax in enumerate(("x", "y", "z")):
                if lo[k] > box_lo[k] and (lo[k] % chunk_xyz[k] != 0):
                    raise RuntimeError(
                        f"Unaligned interior shard start {ax}0={lo[k]} in {sd} (chunk stride={chunk_xyz[k]}); "
                        "split shards strictly on stride-aligned boundaries or pass --allow-gaps."
                    )
                if hi[k] < box_hi[k] and (hi[k] % chunk_xyz[k] != 0):
                    raise RuntimeError(
                        f"Unaligned interior shard end {ax}1={hi[k]} in {sd} (chunk stride={chunk_xyz[k]}); "
                        "split shards strictly on stride-aligned boundaries or pass --allow-gaps."
                    )

        # 2. Verify exact 3D voxel-box union covers 100% of [box_lo, box_hi) (zero interior gaps or missing slabs!)
        xs = sorted({box_lo[0], box_hi[0]} | {v for lo, hi, _ in shard_boxes for v in (lo[0], hi[0])})
        ys = sorted({box_lo[1], box_hi[1]} | {v for lo, hi, _ in shard_boxes for v in (lo[1], hi[1])})
        zs = sorted({box_lo[2], box_hi[2]} | {v for lo, hi, _ in shard_boxes for v in (lo[2], hi[2])})
        for iz in range(len(zs) - 1):
            zc = 0.5 * (zs[iz] + zs[iz + 1])
            for iy in range(len(ys) - 1):
                yc = 0.5 * (ys[iy] + ys[iy + 1])
                for ix in range(len(xs) - 1):
                    xc = 0.5 * (xs[ix] + xs[ix + 1])
                    if not any(lo[0] <= xc <= hi[0] and lo[1] <= yc <= hi[1] and lo[2] <= zc <= hi[2] for lo, hi, _ in shard_boxes):
                        raise RuntimeError(
                            f"Incomplete voxel coverage across merged box_xyz={[box_lo, box_hi]}: "
                            f"uncovered region x=[{xs[ix]},{xs[ix+1]}), y=[{ys[iy]},{ys[iy+1]}), z=[{zs[iz]},{zs[iz+1]})."
                        )

        # 3. Verify every expected chunk receipt exists in seen_chunks
        cz_s, cy_s, cx_s = (int(c) for c in base_zarray["chunks"])
        missing = []
        for cz in range(int(box_lo[2]) // cz_s, (int(box_hi[2]) - 1) // cz_s + 1):
            for cy in range(int(box_lo[1]) // cy_s, (int(box_hi[1]) - 1) // cy_s + 1):
                for cx in range(int(box_lo[0]) // cx_s, (int(box_hi[0]) - 1) // cx_s + 1):
                    cname = f"{cz}.{cy}.{cx}"
                    if cname not in seen_chunks:
                        missing.append(cname)
        if missing:
            raise RuntimeError(
                f"Incomplete shard coverage across merged box_xyz={[box_lo, box_hi]}: "
                f"{len(missing)} missing chunks (first 5: {missing[:5]}). "
                "Provide all contiguous shards or pass --allow-gaps explicitly."
            )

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


def _self_test() -> None:
    """Verify valid 3-shard contiguous merge AND rejection of missing middle shard or deleted receipt."""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="merge_shards_test_") as td:
        root = Path(td)
        za = {"chunks": [192, 192, 192], "shape": [576, 192, 192], "dtype": "|u1", "zarr_format": 2}

        def _make_shard(name: str, z0: int, z1: int, val: bytes, drop_receipt: bool = False) -> Path:
            sd = root / name
            sd.mkdir()
            (sd / ".zarray").write_text(json.dumps(za), encoding="utf-8")
            at = {
                "writer": "tracka_v9.runner/1",
                "identity": {"test": True},
                "grid": {"cube": 256, "stride": 192},
                "box_xyz": [[0, 0, z0], [192, 192, z1]],
                "blend": "supw",
                "complete": True,
            }
            (sd / ".zattrs").write_text(json.dumps(at), encoding="utf-8")
            cname = f"{z0 // 192}.0.0"
            (sd / cname).write_bytes(val)
            dig = _sha256_bytes(sd / cname)
            with closing(sqlite3.connect(sd / ".receipts.sqlite")) as db:
                db.execute("CREATE TABLE chunks(name TEXT PRIMARY KEY, digest BLOB)")
                if not drop_receipt:
                    db.execute("INSERT INTO chunks VALUES (?, ?)", (cname, dig))
                db.commit()
            return sd

        s0 = _make_shard("s0", 0, 192, b"A" * 16)
        s1 = _make_shard("s1", 192, 384, b"B" * 16)
        s2 = _make_shard("s2", 384, 576, b"C" * 16)
        s1_bad = _make_shard("s1_bad", 192, 384, b"B" * 16, drop_receipt=True)

        # 1. Valid contiguous 3-shard merge passes
        info = merge_shards([s0, s1, s2], root / "ok_merged")
        if info["chunks_nonempty"] != 3:
            raise AssertionError(f"Expected 3 merged chunks, got {info}")

        # 2. Missing middle shard MUST fail
        try:
            merge_shards([s0, s2], root / "gap_merged")
            raise AssertionError("Expected gap failure when omitting middle shard")
        except RuntimeError as e:
            if "Incomplete voxel coverage" not in str(e) and "Incomplete shard coverage" not in str(e):
                raise

        # 3. Deleted receipt inside a shard MUST fail
        try:
            merge_shards([s0, s1_bad, s2], root / "bad_receipt_merged")
            raise AssertionError("Expected failure on deleted chunk receipt")
        except RuntimeError as e:
            if "missing chunk receipt" not in str(e):
                raise

        # 4. Partial-chunk interior gap ([0, 128) + [192, 384) inside 192-vx chunks) MUST fail!
        s0_partial = _make_shard("s0_partial", 0, 128, b"A" * 16)
        try:
            merge_shards([s0_partial, s1], root / "partial_gap_merged")
            raise AssertionError("Expected failure on partial-chunk interior gap [0,128)+[192,384)")
        except RuntimeError as e:
            if "Unaligned interior shard" not in str(e) and "Incomplete voxel coverage" not in str(e):
                raise

    print("merge_zarr_shards.py self-test PASSED (contiguous 3-shard merge + gap rejection + partial-chunk gap rejection + deleted-receipt rejection)!")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, help="Merged Zarr v2 output directory")
    ap.add_argument("--link", action="store_true", help="Hardlink chunk files instead of copying (same filesystem)")
    ap.add_argument("--allow-gaps", action="store_true", help="Explicitly permit non-contiguous shard coverage")
    ap.add_argument("--self-test", action="store_true", help="Run built-in shard integrity unit tests")
    ap.add_argument("shards", type=Path, nargs="*", help="Completed shard Zarr directories to merge")
    args = ap.parse_args()
    if args.self_test:
        _self_test()
        return
    if not args.out or not args.shards:
        ap.error("--out and at least one shard directory are required unless --self-test is set")
    info = merge_shards(args.shards, args.out, link=args.link, allow_gaps=args.allow_gaps)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
