# Track A v9.7b: Single-cube 3D ink detection for Herculaneum scrolls

Direct 3D ink detection for the Vesuvius Challenge $150,000 3D Ink Detection Prize.
Every prediction call takes a single native `256^3` CT crop (`2.21` to `2.40 mm` per side at `8.64` to `9.362 um`, strictly `<= 2.5 mm`), uses zero external segmentation, meshes, or cross-cube context (only the optional official per-`z` umbilicus centerline and fixed Body-Centered Cubic overlap blending permitted by the official rules), and writes a resumable, SHA-256-receipted Zarr v2 3D ink probability volume.

**Preferred evaluation rendering slab:** `thin1` (`max` over `d in {-1, 0, +1}` voxels along the evaluation surface normal; `+-1 vx` = `+-9 um`).

---

## 1. Frozen single-model configuration (unchanged across all scrolls)

All defaults in `src/v9_runner.py` and `src/v9_predictor.py` lock the frozen v9.7b configuration:

- **Input cube:** `256 x 256 x 256` uint8 CT voxels (`<= 2.40 mm` per side), evaluated independently.
- **Surface extraction (in-cube):** Official Vesuvius `m7` 3D nnUNet (`checkpoint_best.pth`, Apache-2.0) with 180-degree axial flip-TTA (`--m7-tta2`, default `True`), multi-frame curved-manifold normal clustering (`K <= 3`), GPU residual sheet growth (`max_sheets=84/40`), and stack-parallel inhomogeneous Poisson curvature bridging (`--relief-keep 0.30`).
- **Recto polarity orientation:**
  - When an official per-`z` umbilicus file is provided (and `r > 200 vx`, `|dot| > 0.25`), orient outward away from the umbilicus (`-d = papyrus`, `+d = air`).
  - When absent or near-tangential, fall back to our v9.7b polarity consensus: paired opposite-orientation real-`m7` `SnapNet v3` (`snapnet_v3_best.pth`, trained on 5 non-Grand-Prize scrolls) plus multi-sheet CT depth asymmetry when `|sn_diff| >= 2.0`, falling back to a chirality-preserving (`det = +1`, zero letter mirroring) dual-side geometric-mean ink tiebreaker only when `|sn_diff| < 2.0`.
- **Cross-architecture ink readout (`--mode add_stu2_pu`, frozen default):**
  - `p_ink = clamp(0.55 * p_studio^2 + 0.45 * p_pu, 0, 1)`
  - `p_studio`: `v97_studio_decsharp.safetensors`, a decoder-only Brier-nnPU fine-tune (`31.85M` decoder params, frozen encoder and bottleneck) of public `studio-multiscroll-cpt-20261023-ema.safetensors` (`d in [-8, +7]`).
  - `p_pu`: Stock MIT `ScribblePU` pair (`reader-pu-bhand.pth` and `reader-pu-deconly-soup50.pth`, `d in [-8, +8]`, 180-degree flip-TTA, linear contrast rescale `clamp((p - 0.24) / 0.61, 0, 1)`).
- **3D voxel splatting and tiling:** Order-independent signed normal-distance competitive Voronoi splatting (`flat_radius=0.95`, `max_radius=2.25`, `edge_ramp=0.55`, `mid_frac=0.46`) accumulated across a Body-Centered Cubic dual-grid (`stride=192`, lattice shifts `0` and `96`, `--bcc`) with quadratic support-weighted tent blending (`--blend supw`). Every 3D voxel is covered by `>= 2` independent cubes (`>= 32 vx` minimum border clearance even at worst-case octant corners).

---

## 2. Clean-room Docker quickstart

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
  python /app/src/v9_runner.py --self-test &&
  python /app/src/merge_zarr_shards.py --self-test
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
This defaults to our public pinned Hugging Face weights repository (`CanadaApollo6/vesuvius-3d-ink-tracka-v97b` at revision `423873e6861706419579d2a7b6abbaff73aa53b4`) plus the pinned upstream public checkpoints. For offline artifacts, pass `--local-artifacts-dir /path/to/deltas`.

Verify all 8 active artifacts (`7` checkpoints plus `studio_model.py`) against the positive SHA-256 allowlist:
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

## 3. Running inference (whole volume, z-ROI, or multi-GPU Z-shards)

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
- **Local Zarr input:** add `-v /path/to/local/data:/data:ro` to `docker run`, and replace `--scroll PHerc0211` with `--level /data/scroll.zarr/0 --pixel-um 9.362` (and optionally `--umbilicus /data/umbilicus.json`).
- **Crash recovery:** re-run the identical command; every completed `192^3` chunk has a SHA-256 receipt in `.receipts.sqlite` and is skipped automatically (`0` redundant cube evaluations).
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

# Merge verified contiguous shards into one Zarr v2 volume (0/255 max diff vs single-GPU run)
docker run --rm -v "$(pwd)/out:/out" --entrypoint python tracka-v97b:cleanroom \
  /app/src/merge_zarr_shards.py --out /out/PHerc0211_merged.zarr /out/shard0.zarr /out/shard1.zarr
```
`merge_zarr_shards.py` verifies every chunk receipt SHA-256 and requires contiguous coverage across the merged bounding box before setting `complete=True`.

---

## 4. Compliance and upstream training data provenance

No training, fine-tuning, distillation, pseudo-labeling, or training checkpoint selection touched the reserved top third (`Z >= floor(2 * Z_max / 3)`) of any of the 13 Grand Prize `8` to `9 um` scrolls (or any overlapping resolution scan).
Read-only inspection of frozen predictions on reserved strips was used to choose the final readout combination (`add_stu2_pu`), as permitted by the official rules.

| Component | Checkpoint | License | Training corpus and reserved-region status |
|---|---|---|---|
| Surface segmentation (`m7`) | `checkpoint_best.pth` | Apache-2.0 | Official Vesuvius Challenge `scrollprize/surface_m7_nnunet` (`cd83ccf7`); explicitly permitted by `OFFICIAL_RULES.md`. |
| Polarity classifier (`SnapNet v3`) | `snapnet_v3_best.pth` | MIT | Trained from scratch by this submission (`src/train/train_snapnet.py`) on 5 non-GP scrolls (`PHerc0139`, `0009B`, `0500P2`, `0814`, `0343P`); `0` Grand Prize scrolls. |
| Ink reader (`ScribblePU`) | `reader-pu-bhand.pth`, `reader-pu-deconly-soup50.pth` | MIT | Public `domenicor046/scribble-pu` (`5990815f`), fine-tuned from official `reader-v3` on non-GP hand-labeled scrolls (`PHerc0139`, `0814`, `1667`, `Paris4`, `0172`); `0` GP scrolls per upstream card. |
| Ink reader base (`Studio-CPT`) | `studio-multiscroll-cpt-20261023-ema.safetensors` (`studio_model.py` MIT) | CC BY-NC 4.0 (weights) / MIT (code) | Public `priyankaranke/vesuvius-studio-multiscroll-cpt` (`studio-multiscroll-cpt-20261023`, `bf66f753`), trained on non-GP scrolls (`PHerc0814`, `0841`, `0009B`, `Expanded9`, `Reader v2`; `PHerc0211` held out) per upstream card. |
| Ink reader decoder delta (`v9.7b`) | `v97_studio_decsharp_decoder_only.safetensors` to `v97_studio_decsharp.safetensors` | CC BY-NC 4.0 | Fine-tuned decoder (`31.85M` params, frozen encoder and bottleneck) via `src/train/train_v97_studio_decsharp.py` strictly on non-GP corpora plus safe bottom two-thirds regions of `PHerc1203` and `PHerc0125` (`>= 870.4 vx` below reserved cutoff). All 198 exact regions logged in `training_regions.csv`. |

### Exact `training_regions.csv` schema and coordinate spaces (`198` rows)
- **Grand Prize scrolls (`is_gp_scroll=True`, `60` rows):** All coordinates are native 3D volume XYZ voxel bounds (`coord_space` = `native_9.362um_zyx_with_14vx_band` or `native_volume_xyz`) on the exact paired scans listed in `volume_id`:
  - `paired_1203_v1` (`12` sheets of `PHerc1203`, `Z in [8030.3, 11780.6]`, `z_reserved = 12651`, min margin **`870.4 vx`**): used to train `v97_studio_decsharp`.
  - `paired_0125_pag1000_v1` (`16` sheets of `PHerc0125`, `Z in [8593.3, 10748.4]`, `z_reserved = 13893`, min margin **`3144.6 vx`**): used to train `v97_studio_decsharp`.
  - `rf13_clean_pairs` (`32` cubes of `PHerc0125`, `Z in [3200, 12234]`, `z_reserved = 13893`, min margin **`1659.0 vx`**): exploratory compliant CT-to-CT restoration dataset (`lineage=ct_to_ct_restore_no_ink_labels`) logged for audit completeness; not used by any shipped v9.7b weight.
- **Non-Grand-Prize scrolls (`is_gp_scroll=False`, `138` rows; no reserved third exists):**
  - `native_patches_v1_*` (`70` segments across `PHerc0009B`, `PHerc0139`, `PHerc0172`, `PHerc0343P`, `PHerc0500P2`, `PHerc0814`): coordinates are 2D segment canvas pixel bounds (`segment_surface_volume_canvas_px`) on the exact public Vesuvius surface-volume Zarr paths listed in `volume_id`; used for `v97_studio_decsharp` (`52` rows) and `SnapNet v3` (`66` rows).
  - `expanded9_stitched256_v1` (`68` region groups totaling `2,434` patches across 10 non-GP scrolls: `PHerc0051`, `PHerc0139`, `PHerc0172`, `PHerc0500P2`, `PHerc0814`, `PHerc1667`, `PHercMAN5`, `PHercParis1`, `PHercParis2`, `PHercParis4`): coordinates are 2D segment canvas pixel bounds (`segment_canvas_px_16planes`), and `volume_id` identifies the upstream public bucket (`official_exposed_fragment`, `official_ink9`, `official_ink_bucket`, `vesuvius-reproduction`); used to train `v97_studio_decsharp`.

---

## 5. Reproducing training from scratch

All compliant training corpora (`data/distill_v1`, `data/expanded9_stitched256_v1`, `data/paired_0125_pag1000_v1`, `data/paired_1203_v1`, `data/native_patches_v1`) and the non-GP `PHerc0306B` validation gate (`oracle_306b`) are publicly hosted at `https://huggingface.co/datasets/CanadaApollo6/vesuvius-3d-ink-tracka-v97b-data` (pinned revision `5de418ebc63356d0a273446552a6f0ea57f02cfa`, CC BY-NC 4.0).
All dataset-builder and training scripts are included under `src/train/` (with `src/ct_io.py` bundled for the paired builders).

1. **Download the compliant training dataset and upstream base weights:**
   ```bash
   huggingface-cli download CanadaApollo6/vesuvius-3d-ink-tracka-v97b-data \
     --repo-type dataset --revision 5de418ebc63356d0a273446552a6f0ea57f02cfa \
     --local-dir ./train_bundle
   python src/download_weights.py --weights-dir ./weights
   ```
2. **Train `SnapNet v3` (from scratch on 5 non-GP scrolls):**
   ```bash
   python src/train/train_snapnet.py \
     --data-root ./train_bundle/data/native_patches_v1 \
     --oracle ./train_bundle/oracle_306b/306b_oracle_slab25.npy \
     --out ./outputs/snapnet_v3
   ```
3. **Generate `PHerc0125` safe bottom two-thirds teacher pseudo-labels (`pag_stu.npy` and `pag_pu.npy`):**
   *(Prerequisite required before Step 4 because the hosted `paired_0125_pag1000_v1` directory stores the source `raw_ct.npy`, `pag_ct.npy`, `valid.npy`, and `meta.json` arrays.)*
   ```bash
   python src/train/score_0125_pag1000_teachers.py \
     --pairs-dir ./train_bundle/data/paired_0125_pag1000_v1 \
     --weights-dir ./weights
   ```
4. **Fine-tune `v97_studio_decsharp` (decoder-only Brier-nnPU, gated on unseen non-GP `PHerc0306B`) and extract the lossless 125-tensor delta:**
   ```bash
   python src/train/train_v97_studio_decsharp.py \
     --data-root ./train_bundle/data \
     --oracle-dir ./train_bundle/oracle_306b \
     --weights-dir ./weights \
     --out ./outputs/v97_studio_decsharp \
     --epochs 6 --steps-per-epoch 100 --batch-size 16 --grad-accum 1 --crop-xy 256 --lr 3e-6 --ema-decay 0.992 --seed 2027

   python src/extract_studio_delta.py \
     --base ./weights/studio-multiscroll-cpt-20261023-ema.safetensors \
     --finetuned ./outputs/v97_studio_decsharp/best_ema.safetensors \
     --out ./outputs/v97_studio_decsharp/v97_studio_decsharp_decoder_only.safetensors \
     --tol 0.0
   ```
   *(On 40 GB GPUs, use `--batch-size 8 --grad-accum 2` for the same effective batch size of 16.)*

See `SUBMISSION_WRITEUP.md`, `NOTICE.md`, `provenance/weights_allowlist.json`, and `provenance/v97b_final_gates_report.json` for full SHA-256 digests, benchmark measurements, and third-party attributions.
