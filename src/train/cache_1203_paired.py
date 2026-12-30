#!/usr/bin/env python3
"""Cache strictly compliant paired PHerc. 1203 (9.362um 1.2m CT <-> 2.403um 0.2m ScribblePU continuous target)
patches strictly inside Z9 = [8044, 11767] (884 vx safety margin below reserved Z = 12,651!).

Every single sheet is verified through compliance.py (assert_training_crop_safe) and logged to
$TRACKA_ROOT/training_regions.csv.

Output under $TRACKA_ROOT/data/paired_1203_v1/:
  - ct.npy     : (N, 25, 256, 256) uint8 canonical 9.362um 1.2m CT (-d=papyrus, +d=air)
  - target.npy : (N, 256, 256) uint8 continuous 0..255 ink probability from 2.403um 0.2m ScribblePU!
  - valid.npy  : (N, 256, 256) uint8 valid mask (0 or 255)
  - meta.json
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(os.environ.get("TRACKA_ROOT", str(Path(__file__).resolve().parent.parent)))
TRACKA = Path(os.environ.get("TRACKA_ROOT", str(Path(__file__).resolve().parent.parent)))
DOCKER = Path(
    os.environ.get("TRACKA_SRC_DIR", str(Path(__file__).resolve().parent.parent))
)
sys.path.insert(0, str(TRACKA))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(DOCKER))

from compliance import ProvenanceLogger, assert_training_crop_safe  # noqa: E402
from ct_io import ChunkStore, sample  # noqa: E402

MINE_DIR = Path(os.environ.get("TRACKA_1203_MINE_DIR", "data/pherc1203_2p4_mine"))
OUT_DIR = TRACKA / "data/paired_1203_v1"
PROV_CSV = TRACKA / "training_regions.csv"
CT_9UM_URL = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr/0"

# Top high-asym, clean ink-bearing sheets from PHerc. 1203 2.4um 0.2m scout
SELECTED_TAGS = ["C032", "U07", "U08", "L01", "C03", "C02", "C01", "U03", "U01", "W03", "L02", "U02"]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prov = ProvenanceLogger(PROV_CSV)
    summary = {r["tag"]: r for r in json.loads((MINE_DIR / "summary_1203_2p4.json").read_text())}
    ct9 = ChunkStore(CT_9UM_URL, workers=16, cache_bytes=6 * (1 << 30))

    all_ct, all_tgt, all_val, recs = [], [], [], []
    t0 = time.time()

    for tag in SELECTED_TAGS:
        gf = MINE_DIR / f"{tag}_g6.npy"
        pf = MINE_DIR / f"{tag}_pu.png"
        if not gf.exists() or not pf.exists():
            continue
        g_l2 = np.load(gf).astype(np.float32)  # (Hr, Wc, 3) in 2.4um L2 coords
        v = np.isfinite(g_l2[..., 0]) & (g_l2[..., 0] > 0)
        # Transform L2 -> official 9.362um 1.2m using verified r=0.9762 affine
        g9 = np.full_like(g_l2, np.nan)
        g9[v, 0] = -16.0 + 1.026704 * g_l2[v, 0]
        g9[v, 1] = 16.0 + 1.026704 * g_l2[v, 1]
        g9[v, 2] = 7941.3 + 1.026704 * g_l2[v, 2]

        x0, y0, z0 = float(np.nanmin(g9[..., 0])), float(np.nanmin(g9[..., 1])), float(np.nanmin(g9[..., 2]))
        x1, y1, z1 = float(np.nanmax(g9[..., 0])), float(np.nanmax(g9[..., 1])), float(np.nanmax(g9[..., 2]))
        assert_training_crop_safe("PHerc1203", z0, z1)

        # Sample 25 planes (band=12) from official 9.362um 1.2m CT!
        ts = time.time()
        arr25 = sample(ct9, g9, pitch=6, band=12, blur=11.6 / 6.0, workers=16)  # (25, H, W) uint8
        # Load 2.4um 0.2m ScribblePU PNG (stored inverted: black=ink, 215=invalid, 255=0-ink)
        pu_im = np.asarray(Image.open(pf).convert("L"))
        # Match shape cleanly (sample shape may differ by <6 px from png)
        H = min(arr25.shape[1], pu_im.shape[0])
        W = min(arr25.shape[2], pu_im.shape[1])
        arr25 = arr25[:, :H, :W]
        pu_im = pu_im[:H, :W]
        # Convert inverted PNG back to 0..255 probability (255=ink, 0=bg)
        tgt_u8 = (255 - pu_im).astype(np.uint8)
        val_2d = (arr25[12] > 0) & (pu_im != 215)

        # Canonicalize polarity using sheet median CT asymmetry (-d=papyrus, +d=air)
        diff = float(arr25[6:11, val_2d].mean()) - float(arr25[14:19, val_2d].mean())
        flipped = diff < 0.0
        if flipped:
            arr25 = arr25[::-1].copy()

        # Slice non-overlapping 256x256 patches with >=60% valid pixels
        n_kept = 0
        for ry in range(0, H - 255, 256):
            for rx in range(0, W - 255, 256):
                vm = val_2d[ry : ry + 256, rx : rx + 256]
                if vm.mean() < 0.60:
                    continue
                ct_p = arr25[:, ry : ry + 256, rx : rx + 256]
                tg_p = tgt_u8[ry : ry + 256, rx : rx + 256].copy()
                tg_p[~vm] = 0
                all_ct.append(ct_p)
                all_tgt.append(tg_p)
                all_val.append((vm.astype(np.uint8) * 255))
                n_kept += 1

        prov.log_crop(
            stage="paired_1203_v1",
            scroll="PHerc1203",
            scan_id="20250820131727-9.362um-1.2m-113keV",
            box_xyz0=(x0, y0, z0),
            box_xyz1=(x1, y1, z1),
            teacher_sha="PHerc1203_2.403um_0.2m_77keV_ScribblePU",
        )
        recs.append({
            "tag": tag, "z9_range": [round(z0, 1), round(z1, 1)],
            "margin_below_12651": round(12651.0 - z1, 1),
            "flipped": flipped, "n_patches": n_kept,
            "side_2p4": summary.get(tag, {}).get("side", "?"),
        })
        print(f"  [1203 {tag:4s}] Z9=[{z0:.0f},{z1:.0f}] margin={12651-z1:.0f}vx flipped={flipped} kept={n_kept} ({time.time()-ts:.1f}s)", flush=True)

    ct_stack = np.stack(all_ct, axis=0)
    tgt_stack = np.stack(all_tgt, axis=0)
    val_stack = np.stack(all_val, axis=0)
    np.save(OUT_DIR / "ct.npy", ct_stack)
    np.save(OUT_DIR / "target.npy", tgt_stack)
    np.save(OUT_DIR / "valid.npy", val_stack)
    meta = {
        "n_patches": len(all_ct),
        "shape_ct": list(ct_stack.shape),
        "mean_target": round(float(tgt_stack[val_stack > 0].mean() / 255.0), 4),
        "elapsed_s": round(time.time() - t0, 1),
        "sheets": recs,
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"DONE paired_1203_v1: {len(all_ct)} patches ({ct_stack.nbytes/1e9:.2f} GB) in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
