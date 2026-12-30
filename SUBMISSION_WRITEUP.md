# Track A v9.7b: Single-cube 3D ink detection for Herculaneum scrolls

This document describes our submission for the Vesuvius Challenge $150,000 3D Ink Detection Prize.
Track A v9.7b predicts 3D ink probability directly from independent `256 x 256 x 256` CT crops (`2.21` to `2.40 mm` per side at `8.64` to `9.362 um` voxel size, strictly under the `2.5 mm` limit).
The pipeline uses no external segmentation, no external surface meshes, no cross-cube state, and no per-scroll tuning.
One frozen model and one frozen configuration run unchanged across all scrolls.

**Preferred evaluation rendering slab.** Sample the output 3D Zarr volume with `thin1`: take the maximum ink probability across `d in {-1, 0, +1}` voxels (`+-9 um`) along the evaluation surface normal.

## 1. Method overview

Pure 3D voxel ink classifiers underperform 2D surface readers on crowded wraps because wrap orientation varies continuously in 3D while papyrus-to-air contrast and letter geometry live in the tangent plane of each wrap.
Track A v9.7b resolves this inside each independent `256^3` crop in six stages.

1. **In-cube papyrus segmentation (`m7`).** Run the official Vesuvius Challenge `m7` 3D nnUNet (`checkpoint_best.pth`, Apache-2.0) directly on the full `256^3` crop in FP16 with 180-degree axial flip-TTA (`--m7-tta2`, enabled by default).
2. **Multi-frame curved-manifold atlas.** Cluster local surface normals into up to `K = 3` canonical local coordinate frames (`extract_frames`) so sharply curved wraps do not squash into one plane.
3. **Sheet growth and curvature bridging.** Grow distinct wrap profiles per frame on GPU (`residual_grow_fast_guided`, up to 84 sheets in frame 0 and 40 in secondary frames). Bridge local gaps and tears with a stack-parallel inhomogeneous Poisson solver (`poisson_stack_bridge_and_cut`), keeping 30% of local micro-relief (`--relief-keep 0.30`).
4. **Recto polarity orientation.** Align each local frame so `-d` points into papyrus and `+d` points into air:
   - When an official per-`z` umbilicus file is supplied (permitted by the prize rules) and the crop center lies more than `200 vx` from the umbilicus with `|dot| > 0.25`, orient outward away from the umbilicus.
   - When no umbilicus file is present or the frame is near-tangential, run our v9.7b polarity consensus. First evaluate `SnapNet v3` (`snapnet_v3_best.pth`, trained from scratch on five non-Grand-Prize scrolls) on paired opposite orientations plus multi-sheet 1D CT depth asymmetry. Accept the geometric consensus whenever `|sn_diff| >= 2.0`. When `|sn_diff| < 2.0`, resolve orientation with a chirality-preserving (`det = +1`, no mirroring) dual-side ink tiebreaker.
5. **Cross-architecture tangent-plane readout (`--mode add_stu2_pu`).** Sample thin tangent-plane slabs around each grown sheet, run two distinct reader architectures, and combine them per pixel:
   `p_ink = clamp(0.55 * p_studio^2 + 0.45 * p_pu, 0.0, 1.0)`.
   - `p_studio` uses `v97_studio_decsharp.safetensors` over 16 planes (`d in [-8, +7]`). It is a decoder-only Brier-nnPU fine-tune (`31.85M` trainable decoder parameters, frozen encoder and bottleneck) of the public `studio-multiscroll-cpt-20261023-ema.safetensors` checkpoint.
   - `p_pu` averages the two public MIT ScribblePU checkpoints (`reader-pu-bhand.pth` and `reader-pu-deconly-soup50.pth`) over 17 planes (`d in [-8, +8]`) with 180-degree flip-TTA and fixed linear contrast rescaling `clamp((p - 0.24) / 0.61, 0.0, 1.0)` (mapping `p = 0.50` to `0.4262`).
6. **Competitive Voronoi 3D splatting and BCC tiling.** Splat each sheet's 2D ink map back into the `256^3` cube with signed normal-distance competitive Voronoi weighting (`v9_splat_v2`, `flat_radius=0.95`, `max_radius=2.25`, `edge_ramp=0.55`, `mid_frac=0.46`). Merge same-sheet duplicates by confidence and truncate strictly at the midpoint between adjacent wraps to prevent cross-wrap ink bleeding. Accumulate overlapping cubes across a Body-Centered Cubic (BCC) dual-grid (`cube_size=256`, `stride=192`, lattice shifts `0` and `96`, `--bcc`) with quadratic support-weighted tent blending (`--blend supw`). Every 3D voxel receives votes from at least two independent cubes with at least `32 vx` of minimum cube-border clearance.

## 2. Decoder-only Brier-nnPU training (`v97_studio_decsharp`)

Stock `studio-multiscroll-cpt` achieves strong multi-scroll recall, but produces broad stroke halos (`sigma ~ 22 px`) and elevated background haze on low-contrast scrolls such as `PHerc0257`.
Full-model fine-tuning hurt unseen scroll generalization in earlier pilots.
Freezing the stem, all five encoder stages, and the bottleneck, while fine-tuning only the decoder (`up`, `fuse`, `dec`, `head`, `depth_logits`, `31.85M` parameters) with Non-Negative PU Brier loss (`BrierNNPULoss` in `src/train/v97_common.py`) solved both problems:

- Positive zone (`zone == 3`): 1 to 3 px medial-axis centerlines plus sharp local peaks (`prob >= 0.82`).
- Certain-blank zone (`zone == 1`): valid papyrus with Euclidean distance at least `16 px` from any teacher or ground-truth trace (`prob < 0.08`), anchored to `0.0`.
- Unlabeled halo zone (`zone == 2`): pixels within `1` to `15 px` of strokes, supervised by Kiryo et al. non-negative PU risk so stroke borders sharpen without erasing faint ink.
- Chirality preservation: training augmentation applies cardinal rotations, `+-18` degree tilt, scale `[0.90, 1.12]`, smooth 2D peel warp, and mild depth-axis phase-contrast jitter, with zero mirroring.
- Training corpus: 14 compliant scrolls (12 non-Grand-Prize scrolls plus safe bottom two-thirds of `PHerc1203` at `Z in [8030.3, 11780.6]` and `PHerc0125` RAW-to-PAG1000 at `Z in [8593.3, 10748.4]`, at least `870.4 vx` below any reserved evaluation boundary).

We gated training every 100 steps on the unseen non-Grand-Prize canonical `PHerc0306B` oracle (`600` steps total, `lr = 3e-6`, `EMA = 0.992`).
Stock `studio-multiscroll-cpt` scores `0.8598` clean AP and `0.8454` `+-1.5 vx` depth-warped AP on this gate (`0.8526` combined).
The trainer's strict improvement selector (`score > best_score`) selected **step 400 (epoch 4)** at combined gate score `0.8539` (step 500 tied at `0.8539`): unseen `PHerc0306B` clean AP rose to `0.8614` (`+0.0016`, `AUC 0.9004`, `bg_med = 0.0201`, sharpness `>0.50 / >0.20 = 0.710`) and `+-1.5 vx` depth-warped AP rose to `0.8464` (`+0.0010`, `AUC 0.8831`, `bg_med = 0.0251`, sharpness `0.727`).
While the raw AP gain on clean `PHerc0306B` is modest, the decoder fine-tune lowers background haze and tightens stroke borders across unseen scrolls.
We distribute only the `127.5 MB` changed-tensor delta (`v97_studio_decsharp_decoder_only.safetensors`, 125 tensors extracted from `best_ema.safetensors` with `--tol 1e-6`, filtering sub-`1e-6` float32 EMA drift on untouched frozen encoder tensors), which reconstructs the exact released `v97_studio_decsharp.safetensors` model (`sha256: 8036d2b2...`) on top of the public base checkpoint via `src/reconstruct_studio_v97.py`.

## 3. Quantitative evaluation

### 3.1 Controlled ablation on curated patches (`0211_rc`, `0125_fl`, `0257_fl`)

All metrics below are computed strictly over valid mesh pixels (matching oracle positive area over valid pixels only, excluding invalid border fill) comparing 3D `thin1` renders against 2D surface-rendered references.
`0211_rc` and `0125_fl` lie outside the top-third reserved regions; `0257_fl` spans `Z = 11965..14667` (`79.40%` of valid pixels inside `PHerc0257`'s `Z >= 12581` reserved third, evaluated strictly read-only with zero training).
Because the 2D reference renders use Studio-family and ScribblePU readers, Pearson `r` measures how faithfully our single-cube 3D pipeline recovers a known-mesh 2D surface readout rather than independent papyrological ground truth.

| Target (valid mesh %) | Arm | Pearson r | Matched-area Dice | Pinholes | Drop-to-zero % | thin1 / nbr5 |
|---|---|---:|---:|---:|---:|---:|
| `0211_rc` (`86.89%`) | v9.6 `add` (stock Studio + stock PU) | 0.8558 | 0.7762 | 3045 | 2.94% | 14.57x |
| `0211_rc` (`86.89%`) | v9.7b `geom_stu2_pu` | 0.8558 | 0.7619 | 2937 | 3.21% | 12.46x |
| `0211_rc` (`86.89%`) | **v9.7b `add_stu2_pu` (frozen)** | **0.8714** | **0.7881** | **2757** | **2.95%** | **14.33x** |
| `0125_fl` (`100.0%`) | v9.6 `add` (stock Studio + stock PU) | 0.8492 | 0.8324 | 2258 | 1.25% | 12.79x |
| `0125_fl` (`100.0%`) | v9.7b `geom_stu2_pu` | 0.7725 | 0.8369 | 2186 | 6.48% | 15.80x |
| `0125_fl` (`100.0%`) | **v9.7b `add_stu2_pu` (frozen)** | 0.8198 | 0.8127 | 2262 | **1.41%** | 13.96x |
| `0257_fl` (`92.89%`) | v9.6 `add` (stock Studio + stock PU) | 0.8376 | 0.7645 | 2903 | 2.80% | 9.05x |
| `0257_fl` (`92.89%`) | v9.7b `geom_stu2_pu` | 0.8585 | 0.7668 | 2479 | 3.97% | 9.94x |
| `0257_fl` (`92.89%`) | **v9.7b `add_stu2_pu` (frozen)** | **0.8605** | **0.7695** | 2715 | **2.81%** | 9.44x |

`v9.7b add_stu2_pu` improves both correlation and matched-area Dice over v9.6 stock on `0211_rc` and `0257_fl`, cuts strong-ink holes on `0125_fl` by `4.6x` relative to `geom_stu2_pu`, and keeps `0257_fl` ink density tighter (`12.80%` above `0.50` vs `15.79%` in v9.6).

### 3.2 Read-only evaluation across eight wide 100%-reserved Grand Prize strips

We ran the frozen v9.7b pipeline read-only on eight wide strips (`24.4` to `30.6 mm` wide, `399` to `612` BCC cubes each) located 100% inside the reserved top third (`Z >= z_reserved`) of eight Grand Prize scrolls (`PHerc0813`, `0800`, `0826`, `0125`, `0257`, `0211`, `0191`, `1203`).
Two scrolls (`PHerc0257` and `PHerc0191`) have no official umbilicus file and ran 100% on our in-cube v9.7b polarity consensus.
Correlations and hole rates are computed directly from the per-strip `per_reader_<target>_v97b_wide_res8_rk030.npz` `valid` mask and `thin1` arrays against the pixel-matched pre-existing 2D Studio surface render slice (`s64.tif[r0*8:(r1-1)*8, c0*8:(c1-1)*8]`).
Because those 2D renders share encoder lineage with our Studio-CPT base, they serve as a geometry-and-readout fidelity check, not independent human ground truth.

| Scroll strip (100% reserved) | Size (mm) | Z range (cutoff) | Umbilicus | `add` r (full / best third) | `geom` r (full / best third) | `add` holes @ora>0.5 | `geom` holes @ora>0.5 | `add` thin1 / nbr5 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `PHerc0813` (`0813_res_wide`) | 27.9 x 16.4 | 11382..13185 (11328) | Yes | **0.815 / 0.868** | 0.777 / 0.829 | **3.3%** | 5.2% | 3.88x |
| `PHerc0800` (`0800_res_wide`) | 24.4 x 14.6 | 18059..20134 (16198) | Yes | **0.806 / 0.847** | 0.782 / 0.817 | **1.5%** | 9.0% | 5.77x |
| `PHerc0826` (`0826_res_wide`) | 29.6 x 10.9 | 11280..12624 (11280) | Yes | **0.786 / 0.838** | 0.773 / 0.832 | **2.7%** | 6.0% | 2.38x |
| `PHerc0125` (`0125_res_wide`) | 30.6 x 17.9 | 14643..16538 (13893) | Yes | **0.771 / 0.803** | 0.732 / 0.762 | **2.5%** | 11.2% | 3.09x |
| `PHerc0257` (`0257_res_wide`) | 26.3 x 17.6 | 12832..14656 (12581) | No | **0.706 / 0.789** | 0.645 / 0.714 | **6.0%** | 18.0% | 1.98x |
| `PHerc0211` (`0211_res_wide`) | 28.4 x 17.6 | 13870..15937 (12944) | Yes | **0.652 / 0.790** | 0.628 / 0.772 | **2.3%** | 23.0% | 3.03x |
| `PHerc0191` (`0191_res_wide`) | 25.2 x 17.6 | 13674..15513 (12651) | No | **0.635 / 0.733** | 0.602 / 0.712 | **4.6%** | 29.4% | 1.96x |
| `PHerc1203` (`1203_res_wide`) | 26.2 x 17.2 | 13613..15630 (12651) | Yes | **0.588 / 0.735** | 0.573 / 0.716 | **4.3%** | 32.7% | 1.81x |

Across all 8 reserved scrolls, `add_stu2_pu` outperforms `geom_stu2_pu` in full-frame correlation (`0.588` to `0.815` vs `0.573` to `0.782`), best-third correlation (`0.733` to `0.868` vs `0.712` to `0.832`), and stroke continuity (`1.5%` to `6.0%` drop-to-zero holes vs `5.2%` to `32.7%`).
Matched-area analysis on `0257_res_wide` (`npz["valid"]` mask) confirmed that `geom`'s higher raw `thin1 / nbr5` mean ratio is a tone-curve effect rather than lower cross-wrap leakage: at matched `6%` `thin1` ink area, neighbor-sheet `+-5 vx` area is virtually identical (`1.94%` for `add` vs `1.99%` for `geom`).

### 3.3 Independent A/B visual audit of readout formulas

Before freezing `add_stu2_pu`, two independent model auditors (Opus 5.6 and GPT-6.3 Astra) evaluated 28 stripped, balanced-randomized A/B PNGs covering six 100%-reserved wide strips (`P1` through `P6`) plus the `79.40%`-reserved `0257_fl` patch (`P7`), locking SHA-256 phase-1 reports prior to unblinding.

| Audit criterion (7 panels) | Opus 5.6 | GPT-6.3 Astra |
|---|---|---|
| Legibility | `add` 5, `geom` 0, tie 2 | `add` 5, `geom` 0, tie 2 |
| Overall prize suitability | `geom` 4, `add` 2, tie 1 | `add` 4, `geom` 3, tie 0 |
| Neighbor-sheet visual cleanliness | `geom` 7, `add` 0 | `geom` 7, `add` 0 |

- **Blinding caveat:** Opus 5.6 noted before unblinding that the darker background tone curve of `geom` made formula identity visually inferable, so Opus's votes are style-aware rather than strictly blind. Because the matched-area measurement above showed equivalent neighbor-sheet area at matched ink density, we locked `add_stu2_pu` for its `10-0` combined legibility preference and `1.6x` to `10x` lower drop-to-zero hole rate.
- **Honest legibility status:** Neither auditor found a clear 10-consecutive-letter run on the sampled strips (longest run was `2` to `3` adjacent secure or probable letters, with higher-signal lines visible on `PHerc0211`, `0125`, and `0257`). We report this directly rather than overclaiming full-bar legibility.

## 4. Production runtime, determinism, parity, and polarity verification

All Gate A and Gate C measurements below come directly from the exact release runner (`src/v9_runner.py` and `src/merge_zarr_shards.py`) on a single NVIDIA A100-SXM4-40GB GPU and are included verbatim in `provenance/v97b_final_gates_report.json`:

- **Per-cube stage profile (`cudnn_benchmark=False`, deterministic default):** `5,338.7 ms` median GPU time per `256^3` cube (`m7_tta2` `1,234.0 ms`, geometry and Poisson bridging `719.2 ms`, `v97_studio_decsharp` `2,518.7 ms`, `2x ScribblePU` `528.3 ms`, Voronoi splat `361.9 ms`, cached CT fetch `32.2 ms`).
- **Determinism cost:** `cudnn_benchmark=False` matches `cudnn_benchmark=True` to `0 / 255` maximum voxel difference while running `0.6%` faster (`5,338.7 ms` vs `5,369.2 ms`).
- **End-to-end streaming CLI and resume parity (`PHerc0211`, 2-tile vertical box `[3264..3456, 3264..3456, 7488..7872]`):**
  - Default `--plan` verified `mode=add_stu2_pu`, `studio=v97_studio_decsharp.safetensors`, `bcc=True`, `blend=supw`.
  - Full 2-tile run computed `24` BCC cubes in `151.01 s` (`6.29 s/cube` steady-state wall clock), producing `max_val=244`, `33.59%` non-zero voxels.
  - Re-running the identical command executed `0` crops (`verified=2/2` SHA-256 receipts in `0.01 s`).
- **Multi-GPU Z-shard merge parity (`merge_zarr_shards.py`):** Splitting the same box into two disjoint `192`-voxel Z-shards and merging with `merge_zarr_shards.py` matched the single-GPU full run with **`0 / 255` maximum voxel difference** across all `14,155,776` voxels (measured prior to adding the post-gate partial-chunk gap-rejection guard, using the same chunk-copy merge logic).
- **Five-scroll zero-umbilicus polarity accuracy (`25` sampled cubes per scroll, `142` oriented frames; umbilicus hidden at inference and used strictly as ground truth):**
  - Overall accuracy: **`121 / 142` (`85.21%`)** (branch breakdown: `geom_fwd` `115/134 = 85.8%`, `geom_rev` `1/1 = 100.0%`, `ink_fwd` `4/4 = 100.0%`, `ink_rev` `1/3 = 33.3%`).
  - Per-scroll breakdown (cube correlations sampled on all disagreeing cubes plus the first qualifying cubes up to 10 per scroll, restricted to non-zero prediction support): `PHerc1203` **`30/30` (`100.0%`, `r=1.0000`)**, `PHerc0800` **`31/32` (`96.9%`, `r=0.9981`)**, `PHerc0826` **`21/22` (`95.5%`, `r=0.9259`; 1 of 25 sampled cube origins starts below `z_reserved=11280` due to 192-stride alignment)**, `PHerc0125` **`21/26` (`80.8%`, `r=0.7526`)**, `PHerc0211` **`18/32` (`56.2%`, `r=0.5668`)**.
  - Operational takeaway: whenever an official umbilicus file exists (Exception 1 of the official rules), always pass `--umbilicus` (automatic with `--scroll`). Tightly delaminated regions on `PHerc0211` and `PHerc0125` can have a wider air gap on the verso side than on the recto side, causing local 1D CT/SnapNet symmetry to disagree with umbilicus polarity (`disagree_cube_corrs` spans `0.0957` to `0.9792` across 19 disagreeing cubes, with 15 of 19 cubes in `0.0957` to `0.4789`), whereas clean scrolls reach `95.5%` to `100.0%` without any umbilicus.
- **Bounded `tta2_studio=True` ablation (`0211_rc`, `371` BCC cubes):** Enabling 180-degree flip-TTA on the Studio reader moved `0211_rc` from `r=0.8714 / Dice=0.7881 / 2757 pinholes` (`med = 6.21 s/cube` in showdown harness) to `r=0.8771 / Dice=0.7968 / 2776 pinholes` (`med = 8.36 s/cube`, `mean_abs_diff = 2.46 / 255`). Note a small confound between runs: the baseline run used `pol_pu=v97` (`7` flipped frames) while the `tta2_studio=True` run used `pol_pu=stock` (`5` flipped frames), so the `+0.0057` Pearson `r` delta includes both `tta2_studio` and `2` polarity frames. Zoomed visual comparison showed no newly recovered letter strokes. We keep `tta2_studio=False` as the frozen default and expose `--tta2-studio` as an optional CLI flag.

## 5. Compliance and training data provenance

No training, fine-tuning, distillation, pseudo-labeling, or training checkpoint selection touched the reserved top third (`Z >= floor(2 * Z_max / 3)`) of any of the 13 Grand Prize `8` to `9 um` scrolls or any overlapping scan.
Read-only evaluation of frozen predictions on reserved strips was used to select the final readout formula (`add_stu2_pu`), as allowed by `OFFICIAL_RULES.md`.
`src/compliance.py` enforces a mandatory `>= 256 vx` safety buffer below every reserved cutoff and checks every weight against the positive SHA-256 allowlist in `provenance/weights_allowlist.json` (`0` quarantined weights, `0` unlisted weights).

`training_regions.csv` logs `198` exact regions with zero placeholders:
- `60` rows on Grand Prize scrolls (`PHerc1203` `paired_1203_v1`: 12 sheets, `Z in [8030.3, 11780.6]`, min margin `870.4 vx`; `PHerc0125` `paired_0125_pag1000_v1`: 16 sheets, `Z in [8593.3, 10748.4]`, min margin `3144.6 vx`; plus `32` bottom-two-thirds `PHerc0125` `rf13_clean_pairs` cubes at `Z in [3200, 12234]`, logged for audit completeness and not used by any shipped weight). Every GP row gives native 3D volume XYZ voxel bounds.
- `138` rows on non-Grand-Prize scrolls (`70` `native_patches_v1` segment canvases and `68` `expanded9_stitched256_v1` region groups covering `2,434` stitched patches across 12 non-GP scrolls), which have no reserved region.

## 6. Clean-room reproduction and public release links

- **Code repository (MIT):** `https://github.com/CanadaApollo6/vesuvius-3d-ink-tracka-v97b`
- **Model weights repository (`snapnet_v3_best.pth` MIT, `v97_studio_decsharp_decoder_only.safetensors` CC BY-NC 4.0):** `https://huggingface.co/CanadaApollo6/vesuvius-3d-ink-tracka-v97b` (pinned revision `423873e6861706419579d2a7b6abbaff73aa53b4`)
- **Compliant training data repository (CC BY-NC 4.0):** `https://huggingface.co/datasets/CanadaApollo6/vesuvius-3d-ink-tracka-v97b-data` (pinned revision `5de418ebc63356d0a273446552a6f0ea57f02cfa`)

The pinned Docker image (`Dockerfile`, base `pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime@sha256:77f17f84...`, `zarr>=2.18,<3.0`, `numcodecs>=0.13,<0.16`) runs full checksum verification, compliance auditing, synthetic parity and shard-merge self-tests, zero-flag weight downloading from public URLs, deterministic single-GPU inference, crash recovery, and lossless multi-GPU Z-shard merging.
See `README.md` for exact commands and `NOTICE.md` for MIT, Apache-2.0, and CC BY-NC 4.0 licenses.

## 7. Known limitations

1. **Reader ceiling on tight or faint wraps.** Even on known ground-truth 2D meshes, current 9 um readers leave fragmentary strokes on low-contrast regions of `PHerc0257`, `PHerc0191`, and `PHerc1203`. Our 3D pipeline tracks the 2D surface readout closely (`r = 0.588` to `0.871`) without yet surpassing it.
2. **Whole-scroll runtime.** At `~6.3 s` per active BCC cube on one A100-40GB, `PHerc0211`'s top third (`61,740` tiles) schedules `202,248` BCC crops at the default `--strip-width 4` (`~354` single-A100 GPU hours before empty-air skipping, or `133,128` crops / `~233` hours with full-layer caching), and is intended to run across multi-GPU Z-shards merged with `merge_zarr_shards.py`.
3. **Zero-umbilicus edge cases.** Six of the 13 Grand Prize scrolls currently lack an official umbilicus file on S3 (`PHerc0191`, `0257`, `0268`, `1218`, `1447`, `1545`). On scrolls without an umbilicus file, tightly delaminated wraps can fool local 1D CT/SnapNet polarity (`85.21%` accuracy across five tested scrolls, ranging from `56.25%` on `PHerc0211` to `100.0%` on `PHerc1203`).
