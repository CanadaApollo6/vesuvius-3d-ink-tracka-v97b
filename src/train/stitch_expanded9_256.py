#!/usr/bin/env python3
"""Pure-CPU stitcher: builds clean 256x256 (16-plane -> 17-plane padded) patches from strictly-masked
Expanded9 segments (71 segs across 10 NON-GP scrolls; 23 maskless donor-* segs strictly excluded!)
by joining exact contiguous 2x2 blocks of 128x128 Blosc tiles!

Why 256x256 instead of 128x128?
  - Matches Reader's InstanceNorm2d statistics (224..320 px at inference!) and gives Studio full 256x256
    receptive-field context when precomputing Dual-Studio (softloss + cpt) soft distillation targets!
  - Preserves exact per-segment tile coordinates for full competition provenance!
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numcodecs
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

TRACKA = Path(os.environ.get("TRACKA_ROOT", str(Path(__file__).resolve().parent.parent)))
sys.path.insert(0, str(TRACKA))
from compliance import GRAND_PRIZE_RESERVED, ProvenanceLogger, assert_training_crop_safe  # noqa: E402

BLOCKED = set(GRAND_PRIZE_RESERVED.keys()) | {"PHerc0841", "PHerc0306B", "PHerc1447", "PHerc0211"}
E9_ROOT = TRACKA / "data/expanded9_clean"
OUT_DIR = TRACKA / "data/expanded9_stitched256_v1"


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    segs_meta = json.loads((E9_ROOT / "clean_segments.json").read_text())
    codec = numcodecs.Blosc()
    rng = np.random.default_rng(2027)

    by_scroll: dict[str, list[dict]] = {}
    for s in segs_meta:
        sc = s["scroll"]
        if sc in BLOCKED:
            raise RuntimeError(f"COMPLIANCE STOP: blocked scroll {sc}")
        assert_training_crop_safe(sc, 0, 10000)
        sdir = E9_ROOT / "prepared" / s["id"]
        if not (sdir / "ct-tiles.blosc").exists() or not (sdir / "mask.png").exists():
            continue
        by_scroll.setdefault(sc, []).append(s)

    # Target ~3,600 balanced 256x256 patches across all 10 non-GP scrolls (max ~500/scroll, 75% ink-bearing)
    scrolls = sorted(by_scroll.keys())
    all_ct, all_lab, all_msk, prov_rows = [], [], [], []

    for sc in scrolls:
        pos_cands, bg_cands = [], []
        seg_cache = {}
        for s in by_scroll[sc]:
            sid = s["id"]
            sdir = E9_ROOT / "prepared" / sid
            tiles = np.load(sdir / "tiles.npy")
            offsets = np.load(sdir / "ct-tile-offsets.npy")
            coord_to_idx = {(int(r), int(c)): i for i, (r, c) in enumerate(tiles)}
            label = np.array(Image.open(sdir / "label.png"), dtype=np.uint8)
            mask = np.array(Image.open(sdir / "mask.png"), dtype=np.uint8)
            if label.ndim == 3:
                label = label[..., 0]
            if mask.ndim == 3:
                mask = mask[..., 0]
            H, W = label.shape
            seg_cache[sid] = (sdir, offsets, label, mask)

            # Find every valid contiguous 2x2 block of 128x128 tiles!
            for (r, c), i00 in coord_to_idx.items():
                if r % 256 != 0 or c % 256 != 0:
                    continue
                if r + 256 > H or c + 256 > W:
                    continue
                i01 = coord_to_idx.get((r, c + 128))
                i10 = coord_to_idx.get((r + 128, c))
                i11 = coord_to_idx.get((r + 128, c + 128))
                if i01 is None or i10 is None or i11 is None:
                    continue
                m = mask[r : r + 256, c : c + 256] > 127
                if m.mean() < 0.45:
                    continue
                lb = (label[r : r + 256, c : c + 256] > 127) & m
                ink_f = float(lb.sum()) / max(1, int(m.sum()))
                rec = (sid, r, c, (i00, i01, i10, i11), ink_f)
                if ink_f >= 0.02:
                    pos_cands.append(rec)
                else:
                    bg_cands.append(rec)

        rng.shuffle(pos_cands)
        rng.shuffle(bg_cands)
        cap = 450
        n_pos = min(len(pos_cands), int(cap * 0.78))
        n_bg = min(len(bg_cands), cap - n_pos)
        chosen = pos_cands[:n_pos] + bg_cands[:n_bg]
        # Group by segment so we only open each blosc file once
        by_sid: dict[str, list] = {}
        for rec in chosen:
            by_sid.setdefault(rec[0], []).append(rec)

        sc_cnt = 0
        for sid, recs in by_sid.items():
            sdir, offsets, label, mask = seg_cache[sid]
            with open(sdir / "ct-tiles.blosc", "rb") as fp:
                for _, r, c, (i00, i01, i10, i11), ink_f in recs:
                    block = np.empty((16, 256, 256), dtype=np.uint8)
                    for (dy, dx, idx) in ((0, 0, i00), (0, 128, i01), (128, 0, i10), (128, 128, i11)):
                        fp.seek(int(offsets[idx]))
                        raw = codec.decode(fp.read(int(offsets[idx + 1] - offsets[idx])))
                        tile = np.frombuffer(raw, dtype=np.uint8).reshape(128, 128, 16).transpose(2, 0, 1)
                        block[:, dy : dy + 128, dx : dx + 128] = tile
                    m = (mask[r : r + 256, c : c + 256] > 127).astype(np.uint8) * 255
                    lb = ((label[r : r + 256, c : c + 256] > 127) & (m > 127)).astype(np.uint8) * 255
                    all_ct.append(block)
                    all_lab.append(lb)
                    all_msk.append(m)
                    prov_rows.append({"scroll": sc, "seg_id": sid, "y0": r, "x0": c, "ink_frac": round(ink_f, 4)})
                    sc_cnt += 1
        print(f"  [stitch256] {sc:14s}: {sc_cnt:3d} patches (pos_avail={len(pos_cands):4d}, bg_avail={len(bg_cands):4d})", flush=True)

    ct_arr = np.stack(all_ct, axis=0)
    lab_arr = np.stack(all_lab, axis=0)
    msk_arr = np.stack(all_msk, axis=0)
    np.save(OUT_DIR / "ct16.npy", ct_arr)
    np.save(OUT_DIR / "label.npy", lab_arr)
    np.save(OUT_DIR / "mask.npy", msk_arr)
    (OUT_DIR / "meta.json").write_text(json.dumps({"n_patches": len(ct_arr), "scrolls": scrolls, "patches": prov_rows}, indent=2))
    print(f"\nDONE! Saved {len(ct_arr)} stitched 256x256 Expanded9 patches ({ct_arr.nbytes/1e9:.2f} GB) in {time.time()-t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
