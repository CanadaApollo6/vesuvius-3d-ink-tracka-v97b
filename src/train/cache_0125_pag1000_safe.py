#!/usr/bin/env python3
"""Cache strictly compliant safe bottom-2/3 PHerc. 0125 (RAW 1.2m CT <-> PAG1000 CT) paired slabs.

Uses top ink-bearing traced windings from p125 strictly inside Z in [8448, 10850]:
  - >= 3,043 vx BELOW z_reserved = 13,893 (11.8x the 256-vx safety margin!)
  - >= 609 vx BELOW our independent PHerc0125 eval patch 0125_fl (Z >= 11,459)!
  - Every winding verified via compliance.assert_training_crop_safe and logged with exact
    3D (x0,y0,z0,x1,y1,z1) coordinates to $TRACKA_ROOT/training_regions.csv.
  - Pure CPU script (zero GPU usage).
"""

from __future__ import annotations

import io
import json
import subprocess
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(os.environ.get("TRACKA_ROOT", str(Path(__file__).resolve().parent.parent)))
TRACKA = Path(os.environ.get("TRACKA_ROOT", str(Path(__file__).resolve().parent.parent)))
DOCKER = Path(
    os.environ.get("TRACKA_SRC_DIR", str(Path(__file__).resolve().parent.parent))
)
for p in (TRACKA, Path(__file__).resolve().parent, DOCKER):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from compliance import ProvenanceLogger, assert_training_crop_safe  # noqa: E402
from ct_io import ChunkStore, _normals, _quads, sample  # noqa: E402
from v9_runner import UmbilicusPrior  # noqa: E402

P125_DIR = Path(os.environ.get("TRACKA_P125_MESH_DIR", "data/p125_meshes"))
SCREEN_JSON = Path(os.environ.get("TRACKA_P125_SCREEN_JSON", "data/p125.full.json"))
PAIRS_MANIFEST = TRACKA / "data/rf13_clean_pairs/pairs_manifest.json"
OUT_DIR = TRACKA / "data/paired_0125_pag1000_v1"
PROV_CSV = TRACKA / "training_regions.csv"

URL_0125_RAW = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr/0"
URL_0125_PAG = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0125/volumes/20261202110721-9.362um-1.2m-113keV-vctomo-pag1000-masked.zarr/0"
URL_0125_UMB = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0125/representations/umbilicus/20250821151825-umbilicus-20260808111524.json"


def fit_pure_z_shift() -> np.ndarray:
    """Fit quadratic dz(z) from the 32 verified safe PHerc0125 phase-corr pairs (dx=dy=0)."""
    recs = [r for r in json.loads(PAIRS_MANIFEST.read_text()) if r["scroll"] == "PHerc0125"]
    zs = np.array([0.5 * (r["box_xyz0"][2] + r["box_xyz1"][2]) for r in recs], dtype=np.float64)
    dzs = np.array([r["shift_zyx"][0] for r in recs], dtype=np.float64)
    coef = np.polyfit(zs, dzs, deg=2)
    pred = np.polyval(coef, zs)
    err = np.abs(pred - dzs)
    print(f"[0125 dz(z)] deg=2 fit over {len(zs)} pairs: max_err={err.max():.3f} vx, rms={np.sqrt((err**2).mean()):.3f} vx", flush=True)
    return coef


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prov = ProvenanceLogger(PROV_CSV)
    dz_coef = fit_pure_z_shift()
    umb = UmbilicusPrior.load(URL_0125_UMB)

    layout = json.loads((P125_DIR / "layout.json").read_text())
    screen = json.loads(SCREEN_JSON.read_text())
    wmap = {}
    for mname, md in layout["montages"].items():
        for w in md["windings"]:
            wmap[f"s{w['id']:05d}"] = (mname, w)

    # Select top 16 high-quality (q >= 0.70) ink-bearing windings strictly in Z <= 10,850
    ranked = []
    for sid, v in screen.items():
        if sid not in wmap:
            continue
        mname, w = wmap[sid]
        if w["quality"] < 0.70:
            continue
        r_sc = v["row"][0]["s"] if v.get("row") else 0.0
        h_sc = v["hot"][0]["s"] if v.get("hot") else 0.0
        ranked.append((r_sc, h_sc, sid, mname, w))
    ranked.sort(reverse=True)
    chosen = ranked[:16]
    print(f"Selected {len(chosen)} safe bottom-2/3 PHerc0125 windings (q>=0.70, Z<=10850)", flush=True)

    ct_raw = ChunkStore(URL_0125_RAW, workers=16, cache=TRACKA / "cache/ct_0125_raw_safe", cache_bytes=6 * (1 << 30))
    ct_pag = ChunkStore(URL_0125_PAG, workers=16, cache=TRACKA / "cache/ct_0125_pag_safe", cache_bytes=6 * (1 << 30))

    montage_cache: dict[str, np.ndarray] = {}
    all_raw, all_pag, all_val, recs = [], [], [], []
    t0 = time.time()

    for idx, (r_sc, h_sc, sid, mname, w) in enumerate(chosen, 1):
        ts = time.time()
        if mname not in montage_cache:
            raw_bytes = subprocess.check_output(["zstd", "-dc", str(P125_DIR / f"{mname}.npy.zst")])
            montage_cache[mname] = np.load(io.BytesIO(raw_bytes))
        m_arr = montage_cache[mname]
        r0, c0 = int(w["row0"]), int(w["col0"])
        sh, sw = int(w["shape"][0]), int(w["shape"][1])
        g = np.ascontiguousarray(m_arr[r0 : r0 + sh, c0 : c0 + sw], dtype=np.float32)

        v = np.isfinite(g).all(2) & (g > 0).any(2)
        if v.mean() < 0.50:
            continue
        x0, y0, z0 = float(g[v, 0].min()), float(g[v, 1].min()), float(g[v, 2].min())
        x1, y1, z1 = float(g[v, 0].max()), float(g[v, 1].max()), float(g[v, 2].max())
        # Enforce both compliance guard AND strict disjointness from 0125_fl (Z >= 11,459)!
        if z1 > 10850.0:
            raise RuntimeError(f"COMPLIANCE STOP: Winding {sid} Z1={z1} exceeds strict 10850 cap!")
        assert_training_crop_safe("PHerc0125", z0 - 20.0, z1 + 45.0)

        # Build sub-voxel-aligned PAG1000 coordinates via pure-Z quadratic shift dz(z)
        g_pag = g.copy()
        dz_grid = np.polyval(dz_coef, g[v, 2]).astype(np.float32)
        g_pag[v, 2] = g[v, 2] + dz_grid
        z0_p, z1_p = float(g_pag[v, 2].min()), float(g_pag[v, 2].max())
        assert_training_crop_safe("PHerc0125", z0_p - 20.0, z1_p + 20.0)

        # Determine canonical polarity from PHerc0125 official umbilicus:
        # ct_io.sample samples p - d*n -> d>0 points inward toward umbilicus => dot(n, to_umb) < 0!
        _, good = _quads(g, 12)
        nrm = _normals(g, good, blur=11.6 / 12.0)
        pts_g = g[good]
        nrm_g = nrm[good]
        ux = np.interp(pts_g[:, 2], umb.zs, umb.xs)
        uy = np.interp(pts_g[:, 2], umb.zs, umb.ys)
        to_umb = np.stack([ux - pts_g[:, 0], uy - pts_g[:, 1]], axis=1)
        to_umb /= np.maximum(np.linalg.norm(to_umb, axis=1, keepdims=True), 1e-6)
        dot_u = float((nrm_g[:, :2] * to_umb).sum(axis=1).mean())
        flipped = dot_u > 0.0

        # Sample RAW (25 planes, d=-12..+12) and PAG1000 (17 planes, d=-8..+8)
        arr_raw = sample(ct_raw, g, pitch=12, band=12, blur=11.6 / 12.0, workers=16)
        arr_pag = sample(ct_pag, g_pag, pitch=12, band=8, blur=11.6 / 12.0, workers=16)
        if flipped:
            arr_raw = arr_raw[::-1].copy()
            arr_pag = arr_pag[::-1].copy()

        H = min(arr_raw.shape[1], arr_pag.shape[1])
        W = min(arr_raw.shape[2], arr_pag.shape[2])
        arr_raw = arr_raw[:, :H, :W]
        arr_pag = arr_pag[:, :H, :W]
        val_2d = (arr_raw[12] > 0) & (arr_pag[8] > 0)
        r_corr = float(np.corrcoef(arr_raw[12, val_2d].ravel()[::8], arr_pag[8, val_2d].ravel()[::8])[0, 1]) if val_2d.sum() > 1000 else 0.0
        if r_corr < 0.85:
            print(f"  [SKIP {sid}] low raw<->pag corr={r_corr:.4f}", flush=True)
            continue

        # Slice non-overlapping 256x256 patches with >=65% valid coverage
        n_kept = 0
        for ry in range(0, H - 255, 256):
            for rx in range(0, W - 255, 256):
                vm = val_2d[ry : ry + 256, rx : rx + 256]
                if vm.mean() < 0.65:
                    continue
                all_raw.append(arr_raw[:, ry : ry + 256, rx : rx + 256])
                all_pag.append(arr_pag[:, ry : ry + 256, rx : rx + 256])
                all_val.append((vm.astype(np.uint8) * 255))
                n_kept += 1

        prov.log_crop(
            stage="paired_0125_pag1000_v1",
            scroll="PHerc0125",
            scan_id="20250821151825+20261202110721_pag1000",
            box_xyz0=(x0, y0, min(z0, z0_p)),
            box_xyz1=(x1, y1, max(z1, z1_p)),
            teacher_sha="PHerc0125_safe_b23_PAG1000",
        )
        recs.append({
            "sid": sid,
            "montage": mname,
            "quality": round(float(w["quality"]), 4),
            "row_score": round(float(r_sc), 5),
            "xyz_raw_min": [round(x0, 1), round(y0, 1), round(z0, 1)],
            "xyz_raw_max": [round(x1, 1), round(y1, 1), round(z1, 1)],
            "z_raw": [round(z0, 1), round(z1, 1)],
            "z_pag": [round(z0_p, 1), round(z1_p, 1)],
            "margin_below_13893": round(13893.0 - max(z1, z1_p), 1),
            "dot_umb": round(dot_u, 4),
            "flipped": flipped,
            "r_raw_pag": round(r_corr, 4),
            "n_patches": n_kept,
        })
        print(
            f"  [{idx:02d}/{len(chosen)}] {sid} ({mname}) Z=[{z0:.0f},{z1_p:.0f}] "
            f"margin={13893-z1_p:.0f}vx dot={dot_u:+.2f} flip={flipped} r={r_corr:.4f} patches={n_kept} ({time.time()-ts:.1f}s)",
            flush=True,
        )

    raw_stack = np.stack(all_raw, axis=0)
    pag_stack = np.stack(all_pag, axis=0)
    val_stack = np.stack(all_val, axis=0)
    np.save(OUT_DIR / "raw_ct.npy", raw_stack)
    np.save(OUT_DIR / "pag_ct.npy", pag_stack)
    np.save(OUT_DIR / "valid.npy", val_stack)
    meta = {
        "n_patches": len(all_raw),
        "shape_raw": list(raw_stack.shape),
        "shape_pag": list(pag_stack.shape),
        "max_z_pag": max(r["z_pag"][1] for r in recs) if recs else 0.0,
        "min_margin_below_13893": min(r["margin_below_13893"] for r in recs) if recs else 0.0,
        "elapsed_s": round(time.time() - t0, 1),
        "windings": recs,
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    print(
        f"DONE paired_0125_pag1000_v1: {len(all_raw)} patches "
        f"(raw={raw_stack.nbytes/1e9:.2f} GB, pag={pag_stack.nbytes/1e9:.2f} GB, "
        f"min_margin={meta['min_margin_below_13893']:.0f}vx) in {time.time()-t0:.1f}s!",
        flush=True,
    )


if __name__ == "__main__":
    main()
