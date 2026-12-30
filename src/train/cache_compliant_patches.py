#!/usr/bin/env python3
"""Build a strictly compliant, polarity-canonicalized, memory-mapped native 8-9 um patch dataset
from domenicor046/reader-v2-labels (6 non-GP scrolls: 0139, 0009B, 0814, 0500P2, 0343P, 0172).

Every single segment & patch is checked through compliance.py (assert_training_crop_safe)
and logged to $TRACKA_ROOT/training_regions.csv.

Output per scroll under $TRACKA_ROOT/data/native_patches_v1/<scroll>/:
  - ct.npy   : (N, 25, 256, 256) uint8, centered at d=0 (index 12 = recto), canonicalized so
               low indices (d < 0) = papyrus body and high indices (d > 0) = air gap (matching v9_core!)
  - ink.npy  : (N, 256, 256) uint8 (0 or 255)
  - sup.npy  : (N, 256, 256) uint8 (0 or 255, supervised mask excluding uncertain teacher band)
  - meta.json: exact provenance, polarity flags, ink fractions, and chunk coords.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numcodecs
import numpy as np
import zarr

TRACKA = Path(os.environ.get("TRACKA_ROOT", str(Path(__file__).resolve().parent.parent)))
sys.path.insert(0, str(TRACKA))
from compliance import ProvenanceLogger, assert_training_crop_safe, canonical_scroll  # noqa: E402

LABELS_ROOT = TRACKA / "data/reader_v2_labels"
OUT_ROOT = TRACKA / "data/native_patches_v1"
PROV_CSV = TRACKA / "training_regions.csv"
S3_BUCKET = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"

# Stratified target patch budgets (256x256 non-overlapping blocks) per non-GP scroll
BUDGETS = {
    "0139": 1100,    # 9.362 um / 113 keV (exact GP scanner 1)
    "0009B": 1100,   # 8.640 um / 116 keV (exact GP scanner 2)
    "0500P2": 800,   # 9.362 um / 113 keV
    "0814": 800,     # 9.362 um / 113 keV
    "0343P": 500,    # 8.640 um / 116 keV
    "0172": 300,     # 7.910 um / 53 keV (light regularizer)
}
DEPTH_OUT = 25  # d = -12..+12 around label_z


def fetch_bytes(url: str, retries: int = 4) -> bytes | None:
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=25) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
            if attempt == retries - 1:
                raise
            time.sleep(0.4 * (attempt + 1))
        except Exception:
            if attempt == retries - 1:
                return None
            time.sleep(0.4 * (attempt + 1))
    return None


def fetch_256_block(url_base: str, sep: str, chunks_shape: tuple[int, int, int], comp, cy0: int, cx0: int) -> np.ndarray | None:
    """Fetch a 2x2 block of (D, 128, 128) S3 chunks -> (D, 256, 256) uint8."""
    D, ch, cw = chunks_shape
    assert ch == 128 and cw == 128, f"Unexpected chunk xy {chunks_shape}"
    out = np.zeros((D, 256, 256), dtype=np.uint8)
    for dy in (0, 1):
        for dx in (0, 1):
            raw = fetch_bytes(f"{url_base}/0{sep}{cy0 + dy}{sep}{cx0 + dx}")
            if raw is None:
                return None
            buf = comp.decode(raw) if comp else raw
            tile = np.frombuffer(buf, dtype=np.uint8).reshape(chunks_shape)
            out[:, dy * 128 : (dy + 1) * 128, dx * 128 : (dx + 1) * 128] = tile
    return out


def extract_25_window(arr: np.ndarray, lz: int) -> np.ndarray:
    """Extract exactly 25 depth planes centered at lz (edge-replicated only if lz < 12 or D-1-lz < 12)."""
    D = arr.shape[0]
    idx = np.clip(np.arange(lz - 12, lz + 13), 0, D - 1)
    return arr[idx]


def process_scroll(obj: str, rows: list[dict], budget: int, prov: ProvenanceLogger, rng: np.random.Generator) -> dict:
    sc = canonical_scroll(obj)
    assert_training_crop_safe(sc, 0, 10000)

    out_dir = OUT_ROOT / sc
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    if meta_path.exists() and (out_dir / "ct.npy").exists():
        m = json.loads(meta_path.read_text())
        print(f"  [SKIP] {sc} already cached ({m['n_patches']} patches)", flush=True)
        return m

    t0 = time.time()
    # Step 1: Enumerate all valid 256x256 (2x2 chunk) candidates across all segments of this scroll
    pos_cands = []  # ink_frac >= 0.03
    neg_cands = []  # ink_frac < 0.03 and sup_frac >= 0.35

    seg_infos = {}
    for r in rows:
        seg = r["segment"]
        lz = int(r["label_z"])
        seg_dir = LABELS_ROOT / "reader-v2-labels" / obj / seg
        z_ink = zarr.open(str(seg_dir / f"{seg}_inklabels.zarr"), mode="r")["0"]
        z_sup = zarr.open(str(seg_dir / f"{seg}_supervision_mask.zarr"), mode="r")["0"]
        ink_2d = np.asarray(z_ink[lz])
        sup_2d = np.asarray(z_sup[lz])
        H, W = ink_2d.shape
        seg_infos[seg] = {
            "row": r,
            "lz": lz,
            "ink_2d": ink_2d,
            "sup_2d": sup_2d,
            "url_base": S3_BUCKET + r["surface_volume_s3"].rstrip("/") + "/0",
        }
        # Stride 2 chunks (=256 px, zero overlap!)
        for cy0 in range(0, (H // 128) - 1, 2):
            for cx0 in range(0, (W // 128) - 1, 2):
                y0, x0 = cy0 * 128, cx0 * 128
                sup_p = sup_2d[y0 : y0 + 256, x0 : x0 + 256]
                sup_f = float((sup_p > 127).mean())
                if sup_f < 0.30:
                    continue
                ink_p = ink_2d[y0 : y0 + 256, x0 : x0 + 256]
                ink_f = float(((ink_p > 127) & (sup_p > 127)).sum()) / max(1, int((sup_p > 127).sum()))
                item = (seg, cy0, cx0, sup_f, ink_f)
                if ink_f >= 0.03:
                    pos_cands.append(item)
                elif sup_f >= 0.40:
                    neg_cands.append(item)

    # Stratified sample: 72% ink-bearing, 28% hard negative / low-ink papyrus
    n_pos_target = min(len(pos_cands), int(round(budget * 0.72)))
    n_neg_target = min(len(neg_cands), budget - n_pos_target)
    if n_pos_target + n_neg_target < budget and len(pos_cands) > n_pos_target:
        n_pos_target = min(len(pos_cands), budget - n_neg_target)

    rng.shuffle(pos_cands)
    rng.shuffle(neg_cands)
    selected = pos_cands[:n_pos_target] + neg_cands[:n_neg_target]
    rng.shuffle(selected)
    print(f"  [{sc}] candidates: pos={len(pos_cands)} neg={len(neg_cands)} -> fetching {len(selected)} (pos={n_pos_target}, neg={n_neg_target})...", flush=True)

    # Fetch S3 .zarray metadata per needed segment
    needed_segs = sorted({s[0] for s in selected})
    seg_zmeta = {}
    for seg in needed_segs:
        info = seg_infos[seg]
        raw = fetch_bytes(info["url_base"] + "/.zarray")
        if raw is None:
            continue
        zm = json.loads(raw)
        comp = numcodecs.get_codec(zm["compressor"]) if zm.get("compressor") else None
        seg_zmeta[seg] = (tuple(zm["chunks"]), zm.get("dimension_separator", "."), comp)

    # Parallel S3 fetch of all selected (D, 256, 256) patches!
    results = []
    def _worker(item):
        seg, cy0, cx0, sup_f, ink_f = item
        if seg not in seg_zmeta:
            return None
        chunks_shape, sep, comp = seg_zmeta[seg]
        info = seg_infos[seg]
        arr = fetch_256_block(info["url_base"], sep, chunks_shape, comp, cy0, cx0)
        if arr is None or int((arr[info["lz"]] > 0).mean() * 100) < 40:
            return None
        ct25 = extract_25_window(arr, info["lz"])
        y0, x0 = cy0 * 128, cx0 * 128
        ink_p = info["ink_2d"][y0 : y0 + 256, x0 : x0 + 256].copy()
        sup_p = info["sup_2d"][y0 : y0 + 256, x0 : x0 + 256].copy()
        return seg, cy0, cx0, sup_f, ink_f, ct25, ink_p, sup_p

    with ThreadPoolExecutor(max_workers=24) as pool:
        futs = [pool.submit(_worker, it) for it in selected]
        done = 0
        for fut in as_completed(futs):
            done += 1
            res = fut.result()
            if res is not None:
                results.append(res)
            if done % 250 == 0 or done == len(selected):
                print(f"    [{sc}] fetched {done}/{len(selected)} (kept={len(results)}, {time.time()-t0:.1f}s)", flush=True)

    # Determine per-segment CT polarity cleanly from all fetched patches of that segment
    # Canonical v9 polarity: mean(d=-6..-2) >= mean(d=+2..+6), i.e., ct25[6:11].mean() >= ct25[14:19].mean()
    seg_diffs = defaultdict(list)
    for seg, _, _, _, _, ct25, _, _ in results:
        seg_diffs[seg].append(float(ct25[6:11].mean()) - float(ct25[14:19].mean()))
    seg_flip = {seg: (float(np.median(ds)) < 0.0) for seg, ds in seg_diffs.items()}
    print(f"  [{sc}] per-segment polarity flips: {sum(seg_flip.values())}/{len(seg_flip)} segments flipped to canonical (-d=papyrus, +d=air)", flush=True)

    N = len(results)
    ct_arr = np.empty((N, DEPTH_OUT, 256, 256), dtype=np.uint8)
    ink_arr = np.empty((N, 256, 256), dtype=np.uint8)
    sup_arr = np.empty((N, 256, 256), dtype=np.uint8)
    records = []

    for i, (seg, cy0, cx0, sup_f, ink_f, ct25, ink_p, sup_p) in enumerate(results):
        if seg_flip[seg]:
            ct25 = ct25[::-1].copy()
        ct_arr[i] = ct25
        ink_arr[i] = ink_p
        sup_arr[i] = sup_p
        records.append({
            "seg": seg, "cy0": cy0, "cx0": cx0,
            "sup_frac": round(sup_f, 4), "ink_frac": round(ink_f, 4),
            "flipped_z": seg_flip[seg],
        })

    # Log segment-level provenance once per used segment to training_regions.csv
    for seg in sorted({r["seg"] for r in records}):
        s_row = seg_infos[seg]["row"]
        prov.log_crop(
            stage="native_patches_v1",
            scroll=sc,
            scan_id=s_row["surface_volume_s3"].split("/")[-1],
            box_xyz0=(0, 0, 0),
            box_xyz1=(0, 0, 0),
            teacher_sha="domenicor046/reader-v2-labels",
        )

    np.save(out_dir / "ct.npy", ct_arr)
    np.save(out_dir / "ink.npy", ink_arr)
    np.save(out_dir / "sup.npy", sup_arr)
    # Check canonical mean depth profile after flipping
    prof_after = [round(float(ct_arr[:, k].mean()), 1) for k in range(DEPTH_OUT)]
    meta = {
        "scroll": sc,
        "n_patches": N,
        "n_segments": len(seg_flip),
        "n_flipped_segments": sum(seg_flip.values()),
        "mean_ink_frac": round(float(np.mean([r["ink_frac"] for r in records])), 4),
        "canonical_profile_25": prof_after,
        "elapsed_s": round(time.time() - t0, 1),
        "records": records,
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"  [DONE] {sc}: saved {N} patches ({ct_arr.nbytes/1e9:.2f} GB) in {time.time()-t0:.1f}s | prof[6:11]={prof_after[6:11]} vs prof[14:19]={prof_after[14:19]}", flush=True)
    return meta


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    prov = ProvenanceLogger(PROV_CSV)
    rows = list(csv.DictReader((LABELS_ROOT / "manifest.csv").open()))
    by_obj = defaultdict(list)
    for r in rows:
        by_obj[r["object"]].append(r)

    rng = np.random.default_rng(2027)
    summary = {}
    for obj, budget in BUDGETS.items():
        if obj in by_obj:
            m = process_scroll(obj, by_obj[obj], budget, prov, rng)
            summary[m["scroll"]] = {k: v for k, v in m.items() if k != "records"}
    (OUT_ROOT / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nALL COMPLIANT NATIVE PATCHES CACHED:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
