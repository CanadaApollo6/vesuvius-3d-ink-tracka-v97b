# Track A v9.7b: Single-cube 3D ink detection for Herculaneum scrolls

Direct 3D ink detection for the Vesuvius Challenge $150,000 3D Ink Detection Prize.
Every prediction call takes a single native `256^3` CT crop (`2.21` to `2.40 mm` per side at `8.64` to `9.362 um`, strictly `<= 2.5 mm`), uses zero external segmentation, meshes, or cross-cube context (only the optional official per-`z` umbilicus centerline and fixed Body-Centered Cubic overlap blending permitted by the official rules), and writes a resumable, SHA-256-receipted Zarr v2 3D ink probability volume.

**Preferred evaluation rendering slab:** `thin1` (`max` over `d ∈ {-1, 0, +1}` voxels along the evaluation surface normal; `±1 vx` = `±9 µm`).

---

## 1. Frozen Single-Model Configuration (Unchanged Across All Scrolls)

All defaults in `src/v9_runner.py` and `src/v9_predictor.py` lock the exact winning v9.7b model:

- **Input cube:** `256 × 256 × 256` uint8 CT voxels (`<= 2.40 mm` per side), evaluated independently.
- **Surface extraction (in-cube):** Official Vesuvius `m7` 3D nnUNet (`checkpoint_best.pth`, MIT) with 180° axial flip-TTA (`--m7-tta2`, default `True`), multi-frame curved-manifold normal clustering (`K <= 3`), GPU residual sheet growth (`max_sheets=84/40`), and stack-parallel inhomogeneous Poisson curvature bridging (`--relief-keep 0.30`).
- **Recto polarity orientation:**
  - When an official per-`z` umbilicus file is provided (and `r > 200 vx`, `|dot| > 0.25`), orient outward away from the umbilicus (`-d = papyrus`, `+d = air`).
  - When absent or near-tangential, fall back to our **v9.7b Polarity Consensus**: paired opposite-orientation real-`m7` `SnapNet v3` (`snapnet_v3_best.pth`, trained on 5 non-Grand-Prize scrolls) + multi-sheet CT depth asymmetry when `|sn_diff| >= 2.0`, falling back to a chirality-preserving (`det = +1`, zero letter mirroring) dual-side geometric-mean ink tiebreaker only when `|sn_diff| < 2.0`.
- **Cross-architecture ink readout (`--mode add_stu2_pu`, frozen default):**
  - `p_ink = clamp(0.55 * p_studio² + 0.45 * p_pu, 0, 1)`
  - `p_studio`: `v97_studio_decsharp.safetensors`, a decoder-only Brier-nnPU fine-tune (`31.85M` decoder params, frozen encoder and bottleneck) of public `studio-multiscroll-cpt-20261023-ema.safetensors` (`d in [-8, +7]`).
  - `p_pu`: Stock MIT `ScribblePU` pair (`reader-pu-bhand.pth` + `reader-pu-deconly-soup50.pth`, `d ∈ [-8, +8]`, 180° flip-TTA, 0.5-anchored stretch).
- **3D voxel splatting & tiling:** Order-independent signed normal-distance competitive Voronoi splatting (`flat_radius=0.95`, `max_radius=2.25`, `edge_ramp=0.55`, `mid_frac=0.46`) accumulated across a Body-Centered Cubic dual-grid (`stride=192`, lattice shifts `0` and `96`, `--bcc`) with quadratic support-weighted tent blending (`--blend supw`). Every 3D voxel is covered by `>= 2` independent cubes (`>= 32 vx` minimum border clearance even at worst-case octant corners).

---

## 2. Clean-Room Docker Quickstart

### Build the container
```bash
docker build -t tracka-v97b:cleanroom .
```

### Verify checksums, compliance, and unit tests inside the container (CPU-only)
```bash
docker run --rm --entrypoint sh tracka-v97b:cleanroom -c '
  sha256sum -c /app/SHA256SUMS.txt &&
  python /app/src/audit_compliance.py \
    --csv /app/training_regions.csv \
    --allowlist /app/provenance/weights_allowlist.json \
    --src-dir /app --skip-weights &&
  python /app/src/v9_runner.py --self-test
'
```

### Download, reconstruct, and SHA-256-verify all 8 active artifacts into a host weights volume
```bash
mkdir -p ./weights
docker run --rm \
  -v "$(pwd)/weights:/app/weights" \
  --entrypoint python tracka-v97b:cleanroom \
  /app/src/download_weights.py --weights-dir /app/weights
```
This defaults to our public pinned Hugging Face weights repository (`CanadaApollo6/vesuvius-3d-ink-tracka-v97b` at revision `7b19fcc8276d1954b558dc13554015eda1d31a77`) plus the pinned upstream public checkpoints. For offline artifacts, pass `--local-artifacts-dir /path/to/deltas`.

Verify all 8 active artifacts (`7` checkpoints + `studio_model.py`) against the positive SHA-256 allowlist:
```bash
docker run --rm \
  -v "$(pwd)/weights:/app/weights:ro" \
  --entrypoint python tracka-v97b:cleanroom \
  /app/src/audit_compliance.py \
    --csv /app/training_regions.csv \
    --allowlist /app/provenance/weights_allowlist.json \
    --weights-dir /app/weights
```

---

## 3. Running Inference (Whole Volume, z-ROI, or Multi-GPU Z-Shards)

### Inspect an execution plan (no GPU required)
```bash
docker run --rm tracka-v97b:cleanroom \
  --scroll PHerc0211 --z-range 12944 19416 --plan
```

### Single-GPU streaming inference (resumable Zarr v2 output)
```bash
mkdir -p ./out ./ct_cache
docker run --rm --gpus all \
  -v "$(pwd)/weights:/app/weights:ro" \
  -v "$(pwd)/out:/out" \
  -v "$(pwd)/ct_cache:/ct_cache" \
  tracka-v97b:cleanroom \
  --scroll PHerc0211 \
  --z-range 12944 19416 \
  --weights /app/weights \
  --cache-dir /ct_cache --cache-gib 16 \
  --strip-width 4 \
  --out /out/PHerc0211_top_third.zarr
```
- **Local Zarr input:** replace `--scroll PHerc0211` with `--level /data/scroll.zarr/0 --pixel-um 9.362` (and optionally `--umbilicus /data/umbilicus.json`).
- **Crash recovery:** re-run the exact same command; every completed `192³` chunk has a SHA-256 receipt in `.receipts.sqlite` and is skipped automatically (`0` redundant cube evaluations).
- **RAM bound:** `--strip-width 4` bounds host tile-cache RAM to `< 2 GiB` even on full-scroll Z layers.

### Multi-GPU parallel execution (bit-exact Z-sharding)
Because `v9_runner.py` guarantees bit-exact tile parity across whole-volume and `--z-range` runs, split any scroll along `stride=192` multiples across `N` GPUs and merge losslessly:
```bash
# GPU 0: Z in [12864, 16128)
docker run --rm --gpus '"device=0"' -v "$(pwd)/weights:/app/weights:ro" -v "$(pwd)/out:/out" \
  tracka-v97b:cleanroom --scroll PHerc0211 --z-range 12864 16128 --weights /app/weights --out /out/shard0.zarr

# GPU 1: Z in [16128, 19416)
docker run --rm --gpus '"device=1"' -v "$(pwd)/weights:/app/weights:ro" -v "$(pwd)/out:/out" \
  tracka-v97b:cleanroom --scroll PHerc0211 --z-range 16128 19416 --weights /app/weights --out /out/shard1.zarr

# Merge verified shards into one Zarr v2 volume (0/255 max diff vs single-GPU run)
docker run --rm -v "$(pwd)/out:/out" --entrypoint python tracka-v97b:cleanroom \
  /app/src/merge_zarr_shards.py --out /out/PHerc0211_merged.zarr /out/shard0.zarr /out/shard1.zarr
```

---

## 4. Compliance & Upstream Training Data Provenance

Zero training, fine-tuning, pseudo-labeling, distillation, or model selection touched the reserved top third (`Z >= floor(2 * Z_max / 3)`) of any of the 13 Grand Prize `8` to `9 um` scrolls (or any overlapping resolution scan).

| Component | Checkpoint | License | Training Corpus & Reserved-Region Status |
|---|---|---|---|
| Surface segmentation (`m7`) | `checkpoint_best.pth` | MIT | Official Vesuvius Challenge `surface_m7_nnunet` (`cd83ccf7`); explicitly permitted by `OFFICIAL_RULES.md`. |
| Polarity classifier (`SnapNet v3`) | `snapnet_v3_best.pth` | MIT | Trained from scratch by this submission (`src/train/train_snapnet.py`) on 5 non-GP scrolls (`PHerc0139`, `0009B`, `0500P2`, `0814`, `0343P`); `0` Grand Prize scrolls. |
| Ink reader (`ScribblePU`) | `reader-pu-bhand.pth`, `reader-pu-deconly-soup50.pth` | MIT | Public `domenicor046/scribble-pu` (`5990815f`), fine-tuned from official `reader-v3` on non-GP hand-labeled scrolls (`PHerc0139`, `0814`, `1667`, `Paris4`, `0172`); `0` GP scrolls per upstream card. |
| Ink reader base (`Studio-CPT`) | `studio-multiscroll-cpt-20261023-ema.safetensors` | CC BY-NC 4.0 | Public `priyankaranke/vesuvius-studio-multiscroll-cpt` (`studio-multiscroll-cpt-20261023`), trained on non-GP scrolls (`PHerc0814`, `0841`, `0009B`, `Expanded9`, `Reader v2`; `PHerc0211` held out) per upstream card. |
| Ink reader decoder delta (`v9.7b`) | `v97_studio_decsharp_decoder_only.safetensors` -> `v97_studio_decsharp.safetensors` | CC BY-NC 4.0 | Fine-tuned decoder (`31.85M` params, frozen encoder+bottleneck) via `src/train/train_v97_studio_decsharp.py` strictly on non-GP corpora plus safe bottom-2/3 regions of `PHerc1203` & `PHerc0125` (`>= 870.4 vx` below reserved cutoff). All 198 exact regions logged in `training_regions.csv`. |

### Exact `training_regions.csv` Schema & Coordinate Spaces (`198` rows)
- **Grand Prize scrolls (`is_gp_scroll=True`, `60` rows):** All coordinates are **native 3D volume XYZ voxel bounds** (`coord_space` = `native_9.362um_zyx_with_14vx_band` or `native_volume_xyz`) on the exact paired scans listed in `volume_id`:
  - `paired_1203_v1` (`12` sheets of `PHerc1203`, `Z ∈ [8030.3, 11780.6]`, `z_reserved = 12651`, min margin **`870.4 vx`**): used to train `v97_studio_decsharp`.
  - `paired_0125_pag1000_v1` (`16` sheets of `PHerc0125`, `Z ∈ [8877.5, 10850.0]`, `z_reserved = 13893`, min margin **`3043.0 vx`**): used to train `v97_studio_decsharp`.
  - `rf13_clean_pairs` (`32` cubes of `PHerc0125`, `Z ∈ [3200, 12234]`, `z_reserved = 13893`, min margin **`1659.0 vx`**): exploratory compliant CT-to-CT restoration dataset (`lineage=ct_to_ct_restore_no_ink_labels`) logged for audit completeness; **not used** by any shipped v9.7b weight.
- **Non-Grand-Prize scrolls (`is_gp_scroll=False`, `138` rows; no reserved third exists):**
  - `native_patches_v1_*` (`70` segments across `PHerc0009B`, `PHerc0139`, `PHerc0172`, `PHerc0343P`, `PHerc0500P2`, `PHerc0814`): coordinates are 2D segment canvas pixel bounds (`segment_surface_volume_canvas_px`) on the exact public Vesuvius surface-volume Zarr paths listed in `volume_id`; used for `v97_studio_decsharp` (`52` rows) and `SnapNet v3` (`66` rows).
  - `expanded9_stitched256_v1` (`68` stitched training patches across 10 non-GP scrolls: `PHerc0051`, `PHerc0139`, `PHerc0172`, `PHerc0500P2`, `PHerc0814`, `PHerc1667`, `PHercMAN5`, `PHercParis1`, `PHercParis2`, `PHercParis4`): coordinates are 2D segment canvas pixel bounds (`segment_canvas_px_16planes`), and `volume_id` identifies the upstream public bucket (`official_exposed_fragment`, `official_ink9`, `official_ink_bucket`, `vesuvius-reproduction`); used to train `v97_studio_decsharp`.

---

## 5. Reproducing Training From Scratch

All compliant pre-built training corpora (`distill_v1`, `expanded9_stitched256_v1`, `paired_0125_pag1000_v1`, `paired_1203_v1`, `native_patches_v1`, and the non-GP `PHerc0306B` validation gate `oracle_306b`) are publicly hosted at `https://huggingface.co/datasets/CanadaApollo6/vesuvius-3d-ink-tracka-v97b-data` (CC BY-NC 4.0).
All dataset-builder and training scripts are included under `src/train/`:
1. **SnapNet v3:** `python src/train/train_snapnet.py`
2. **Compliant training corpora:** `cache_compliant_patches.py`, `cache_1203_paired.py`, `cache_0125_pag1000_safe.py`, `stitch_expanded9_256.py`, `distill_teachers_cache.py`, `score_0125_pag1000_teachers.py` (every crop validated through `compliance.assert_training_crop_safe` with mandatory `>= 256 vx` margin below `z_reserved`).
3. **v9.7b Studio decoder fine-tune & lossless delta extraction:**
   ```bash
   python src/train/train_v97_studio_decsharp.py ...
   python src/extract_studio_delta.py \
     --base weights/studio-multiscroll-cpt-20261023-ema.safetensors \
     --finetuned runs/v97_studio_decsharp/best_ema.safetensors \
     --out weights/v97_studio_decsharp_decoder_only.safetensors
   ```

See `NOTICE.md` and `provenance/weights_allowlist.json` for full SHA-256 digests and attributions.
