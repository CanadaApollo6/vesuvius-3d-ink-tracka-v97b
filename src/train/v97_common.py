#!/usr/bin/env python3
"""Shared Track A v9.7 Brier-nnPU Centerline Sharpening, Compliant Corpus Loader & 306B Gate.

Portable (zero hardcoded host paths; reads TRACKA_ROOT env var) and 100% compliant:
  - ZERO reserved evaluation regions (enforces compliance.assert_training_crop_safe on every scroll)
  - ZERO held-out eval scrolls (PHerc0306B, PHerc0841, PHerc0211, PHerc1447)
  - ZERO mirroring (preserves Greek letter chirality!)
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import binary_dilation, distance_transform_edt, maximum_filter
from sklearn.metrics import average_precision_score, roc_auc_score

from skimage.morphology import skeletonize as _skeletonize

TRACKA = Path(os.environ.get("TRACKA_ROOT", str(Path(__file__).resolve().parent.parent)))
for p in (TRACKA, TRACKA / "src"):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from compliance import GRAND_PRIZE_RESERVED, assert_training_crop_safe  # noqa: E402

# Only PHerc1203 (Z<=11767 < 12651) and PHerc0125 (Z<=10850 < 13893, disjoint from 0125_fl Z>=11459)
# are permitted from GP scrolls, strictly in their safe bottom two-thirds!
BLOCKED_SCROLLS = (
    (set(GRAND_PRIZE_RESERVED.keys()) - {"PHerc1203", "PHerc0125"})
    | {"PHerc0306B", "PHerc0841", "PHerc0211", "PHerc1447"}
)

# Balanced 14-scroll corpus weights (sum = 1.0):
#   - 42% 25-slice distill_v1 (5 non-GP + safe PHerc1203 9.36um->2.4um)
#   - 16% 25-slice safe PHerc0125 RAW->PAG1000 (Z<=10850, >=3043 vx below z_reserved!)
#   - 42% 16-slice Expanded9 (10 strictly masked non-GP scrolls)
D1_WEIGHTS = {
    "PHerc0009B": 0.095,
    "PHerc0139": 0.085,
    "PHerc1203_paired": 0.110,
    "PHerc0814": 0.060,
    "PHerc0343P": 0.045,
    "PHerc0172": 0.025,
}

P0125_WEIGHT = 0.160

E9_WEIGHTS = {
    "PHercParis4": 0.060,
    "PHerc1667": 0.060,
    "PHerc0139": 0.055,
    "PHercParis2": 0.050,
    "PHerc0172": 0.045,
    "PHercParis1": 0.045,
    "PHerc0500P2": 0.040,
    "PHerc0051": 0.025,
    "PHercMAN5": 0.025,
    "PHerc0814": 0.015,
}

_CROSS3 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)


def _thin_centerline(mask: np.ndarray, prob: np.ndarray) -> np.ndarray:
    """Extract crisp 1-3 px medial-axis centerline + local ridge peaks from a stroke mask (pinned scikit-image)."""
    if not mask.any():
        return np.zeros_like(mask, dtype=bool)
    sk = _skeletonize(mask)
    core = binary_dilation(sk, structure=_CROSS3) & mask
    # Also retain razor-sharp local probability peaks (>=0.82 within 0.06 of 7x7 max)
    p_lmax = maximum_filter(prob, size=7)
    peaks = mask & (prob >= 0.82) & (prob >= p_lmax - 0.06)
    return core | peaks


def build_pu_zones_batch(
    sharp_prob: np.ndarray,      # (N, H, W) float32 in [0, 1] (crisp consensus ink)
    any_trace_prob: np.ndarray,  # (N, H, W) float32 in [0, 1] (max across all teachers/GT for blank safety!)
    valid_mask: np.ndarray,      # (N, H, W) bool
    *,
    pos_thresh: float = 0.55,
    blank_edt_px: float = 16.0,
    blank_max_prob: float = 0.08,
) -> np.ndarray:
    """Construct uint8 PU supervision zones:
      0 = invalid / ignore
      1 = certain blank (EDT(any_trace >= 0.20) >= blank_edt_px AND any_trace < blank_max_prob)
      2 = unlabeled / halo zone (1..15 px around strokes or faint ink)
      3 = positive stroke centerline (thin 3-px medial axis + local peak core)
    """
    from concurrent.futures import ThreadPoolExecutor

    N, H, W = sharp_prob.shape
    zones = np.zeros((N, H, W), dtype=np.uint8)

    def _one(i: int) -> None:
        v = valid_mask[i]
        if not v.any():
            return
        sp = sharp_prob[i]
        at = any_trace_prob[i]
        zi = np.where(v, 2, 0).astype(np.uint8)
        trace = (at >= 0.20) & v
        if trace.any():
            edt = distance_transform_edt(~trace)
            blank = v & (edt >= blank_edt_px) & (at < blank_max_prob)
        else:
            blank = v & (at < blank_max_prob)
        zi[blank] = 1
        pos_raw = v & (sp >= pos_thresh)
        if pos_raw.any():
            pos_cl = _thin_centerline(pos_raw, sp)
            zi[pos_cl] = 3
        zones[i] = zi

    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        list(ex.map(_one, range(N)))
    return zones


class BrierNNPULoss(nn.Module):
    """Non-Negative PU Brier Loss (Kiryo et al. 2017) + Certain-Blank Anchor + Sharp Core Calibration.

    Eliminates both Studio's 22-px halo blur (halos stay in Unlabeled zone U!) and scroll-dependent
    background haze (Certain-Blank zone N with EDT >= 16 px is anchored strictly to 0.0!).
    """

    def __init__(
        self,
        *,
        w_pos: float = 1.0,
        w_nnpu: float = 1.0,
        w_neg: float = 1.25,
        w_core: float = 0.20,
        beta: float = 0.0,
        gamma: float = 1.0,
        pi_min: float = 0.04,
        pi_max: float = 0.22,
    ):
        super().__init__()
        self.w_pos = w_pos
        self.w_nnpu = w_nnpu
        self.w_neg = w_neg
        self.w_core = w_core
        self.beta = beta
        self.gamma = gamma
        self.pi_min = pi_min
        self.pi_max = pi_max

    def forward(self, logits: torch.Tensor, zones: torch.Tensor, tgt_sharp: torch.Tensor) -> tuple[torch.Tensor, dict]:
        # logits: (B, 1, H, W), zones: (B, 1, H, W) int/long in {0,1,2,3}, tgt_sharp: (B, 1, H, W) float [0,1]
        p = logits.float().sigmoid()
        m_neg = zones == 1
        m_unl = zones == 2
        m_pos = zones == 3

        n_pos = m_pos.sum()
        n_neg = m_neg.sum()
        n_unl = m_unl.sum()

        loss = logits.new_zeros((), dtype=torch.float32)
        r_pos_val = 0.0
        r_neg_val = 0.0
        r_nnpu_val = 0.0

        if n_pos > 0:
            r_p_pos = ((1.0 - p[m_pos]) ** 2).mean()
            r_p_neg = (p[m_pos] ** 2).mean()
            loss = loss + self.w_pos * r_p_pos
            r_pos_val = float(r_p_pos.detach())
        else:
            r_p_pos = None
            r_p_neg = None

        if n_neg > 0:
            r_neg = (p[m_neg] ** 2).mean()
            loss = loss + self.w_neg * r_neg
            r_neg_val = float(r_neg.detach())

        if n_unl > 0 and r_p_pos is not None and r_p_neg is not None:
            # Dynamic batch prior pi_u from sharp target mean in the unlabeled halo band
            pi_u = float(tgt_sharp[m_unl].mean().clamp(self.pi_min, self.pi_max).detach())
            r_u_neg = (p[m_unl] ** 2).mean()
            neg_risk = r_u_neg - pi_u * r_p_neg
            if float(neg_risk.detach()) < -self.beta:
                # Kiryo et al. non-negative gradient-ascent correction
                loss = loss + self.w_nnpu * (-self.gamma * neg_risk)
                r_nnpu_val = float((pi_u * r_p_pos).detach())
            else:
                r_nnpu = pi_u * r_p_pos + neg_risk
                loss = loss + self.w_nnpu * r_nnpu
                r_nnpu_val = float(r_nnpu.detach())
        elif n_unl > 0:
            # Pure-blank batch (no positives in batch): gently push unlabeled pixels toward sharp target
            r_u_bg = ((p[m_unl] - tgt_sharp[m_unl]) ** 2).mean()
            loss = loss + 0.5 * self.w_neg * r_u_bg

        # Subtle calibration anchor on confident positives + certain negatives (keeps dynamic range [0.01, 0.96])
        if self.w_core > 0.0:
            m_cal = m_pos | m_neg
            if m_cal.any():
                l_cal = F.binary_cross_entropy_with_logits(logits.float()[m_cal], tgt_sharp[m_cal])
                loss = loss + self.w_core * l_cal

        return loss, {
            "r_pos": r_pos_val,
            "r_neg": r_neg_val,
            "r_nnpu": r_nnpu_val,
            "n_pos": int(n_pos),
            "n_neg": int(n_neg),
            "n_unl": int(n_unl),
        }


def load_v97_corpus_ram(
    data_root: Path,
    *,
    use_0125_pag: bool = True,
    require_expanded9: bool = True,
    max_patches_per_pool: int = 0,
):
    """Load strictly compliant 14-scroll corpus with Brier-nnPU centerline zones."""
    pools = []  # (label, is_25, ct_u8, zones_u8, tgt_sharp_u8)
    weights = []

    distill_dir = data_root / "distill_v1"
    e9_dir = data_root / "expanded9_stitched256_v1"
    p125_dir = data_root / "paired_0125_pag1000_v1"

    print("=== [v9.7] Loading 25-slice distill_v1 (Centerline PU Zones) ===", flush=True)
    for name, w in D1_WEIGHTS.items():
        sc = "PHerc1203" if name == "PHerc1203_paired" else name
        if sc in BLOCKED_SCROLLS:
            raise RuntimeError(f"COMPLIANCE STOP: blocked scroll {sc}")
        if sc == "PHerc1203":
            meta1203_p = data_root / "paired_1203_v1/meta.json"
            if not meta1203_p.exists():
                meta1203_p = distill_dir / "PHerc1203_paired/meta.json"
            if not meta1203_p.exists():
                raise FileNotFoundError(
                    f"Missing required PHerc1203 z-bounds provenance metadata: expected {data_root / 'paired_1203_v1/meta.json'}"
                )
            m1203 = json.loads(meta1203_p.read_text())
            sheets = m1203.get("sheets") or []
            if not sheets:
                raise ValueError(f"PHerc1203 provenance metadata {meta1203_p} contains no sheets")
            band_pad = 14.0  # +-14 vx extraction band around each sheet centerline
            for si, sh in enumerate(sheets):
                zr = sh.get("z9_range") if "z9_range" in sh else sh.get("z_range")
                if not isinstance(zr, (list, tuple)) or len(zr) != 2:
                    raise ValueError(f"PHerc1203 sheet[{si}] ({sh.get('tag', '?')}) missing 2-element z9_range/z_range in {meta1203_p}")
                z0_s, z1_s = float(zr[0]), float(zr[1])
                if not (math.isfinite(z0_s) and math.isfinite(z1_s)) or z1_s < z0_s:
                    raise ValueError(f"PHerc1203 sheet[{si}] has invalid bounds {zr} in {meta1203_p}")
                assert_training_crop_safe("PHerc1203", z0_s - band_pad, z1_s + band_pad)
        else:
            assert_training_crop_safe(sc, 0, 10000)
        sd = distill_dir / name
        if not sd.exists():
            raise FileNotFoundError(f"Missing required distill_v1 corpus directory: {sd}")

        ct_np = np.load(sd / "ct.npy")
        stu_c = np.load(sd / "stu_cpt.npy").astype(np.float32) / 255.0
        pu = np.load(sd / "pu_soft.npy").astype(np.float32) / 255.0
        gt = np.load(sd / "gt_ink.npy").astype(np.float32) / 255.0
        sup = np.load(sd / "gt_sup.npy")
        if max_patches_per_pool > 0:
            ct_np = ct_np[:max_patches_per_pool]
            stu_c = stu_c[:max_patches_per_pool]
            pu = pu[:max_patches_per_pool]
            gt = gt[:max_patches_per_pool]
            sup = sup[:max_patches_per_pool]

        valid_ct = ct_np[:, 12] > 0
        sup_m = sup > 127
        if name == "PHerc1203_paired":
            # High-res 2.403um 0.2m ScribblePU GT where supervised, crisp geom(stu^0.8, pu^0.6) elsewhere!
            geom = np.power(np.clip(stu_c, 0.0, 1.0), 0.80) * np.power(np.clip(pu, 0.0, 1.0), 0.60)
            sharp = np.where(sup_m, np.clip(0.70 * gt + 0.30 * geom, 0.0, 1.0), geom)
            any_tr = np.maximum(np.where(sup_m, gt, 0.0), np.maximum(stu_c, pu))
        else:
            # Power-sharpened consensus: kills Studio haze while keeping sharp PU strokes + real GT!
            geom = np.power(np.clip(stu_c, 0.0, 1.0), 0.80) * np.power(np.clip(pu, 0.0, 1.0), 0.60)
            sharp = np.where(sup_m, np.clip(0.50 * geom + 0.30 * pu + 0.20 * gt, 0.0, 1.0), np.clip(0.60 * geom + 0.40 * pu, 0.0, 1.0))
            any_tr = np.maximum(np.maximum(stu_c, pu), np.where(sup_m, gt, 0.0))

        zones = build_pu_zones_batch(sharp, any_tr, valid_ct, pos_thresh=0.52)
        sharp_u8 = torch.from_numpy(np.clip(np.rint(sharp * 255.0), 0, 255).astype(np.uint8))
        pools.append((f"d1:{name}", True, torch.from_numpy(ct_np), torch.from_numpy(zones), sharp_u8))
        weights.append(w)
        print(
            f"  [d1] {name:18s}: {len(ct_np):4d} patches | pos={(zones==3).mean()*100:4.2f}% "
            f"unl={(zones==2).mean()*100:4.1f}% blank={(zones==1).mean()*100:4.1f}% w={w:.3f}",
            flush=True,
        )

    if use_0125_pag:
        if not (p125_dir / "pag_stu.npy").exists() or not (p125_dir / "pag_pu.npy").exists():
            raise FileNotFoundError(
                f"use_0125_pag=True requires {p125_dir}/pag_stu.npy and pag_pu.npy; "
                "run train/score_0125_pag1000_teachers.py first or pass --no-0125-pag explicitly!"
            )
        print("=== [v9.7] Loading safe bottom-2/3 PHerc0125 RAW->PAG1000 (Z<=10850!) ===", flush=True)
        meta125 = json.loads((p125_dir / "meta.json").read_text())
        if float(meta125["max_z_pag"]) > 10850.0:
            raise RuntimeError(f"COMPLIANCE STOP: PHerc0125 max_z={meta125['max_z_pag']} exceeds safe cap 10850.0")
        assert_training_crop_safe("PHerc0125", 8000, meta125["max_z_pag"])
        raw_ct = np.load(p125_dir / "raw_ct.npy")
        val125 = np.load(p125_dir / "valid.npy") > 127
        pag_stu = np.load(p125_dir / "pag_stu.npy").astype(np.float32) / 255.0
        pag_pu = np.load(p125_dir / "pag_pu.npy").astype(np.float32) / 255.0
        if max_patches_per_pool > 0:
            raw_ct = raw_ct[:max_patches_per_pool]
            val125 = val125[:max_patches_per_pool]
            pag_stu = pag_stu[:max_patches_per_pool]
            pag_pu = pag_pu[:max_patches_per_pool]
        # On PHerc0125 PAG1000, Studio-CPT is super strong and PAG1000 restores PU too:
        # combine 0.60*pag_stu^1.5 + 0.40*pag_pu so faint strokes rescued by PAG1000 become sharp centerlines!
        sharp125 = np.clip(0.60 * np.power(pag_stu, 1.4) + 0.40 * pag_pu, 0.0, 1.0)
        any125 = np.maximum(pag_stu, pag_pu)
        # Keep ink-bearing patches + 25% blank patches so 0125 teaches BOTH ink recovery AND clean blanks!
        ink_frac = (sharp125 > 0.45).mean(axis=(1, 2))
        has_ink = np.nonzero(ink_frac >= 0.004)[0]
        no_ink = np.nonzero(ink_frac < 0.004)[0]
        if len(has_ink) > 0:
            keep_no = no_ink[:: max(1, len(no_ink) // max(1, len(has_ink) // 3))] if len(no_ink) > 0 else no_ink
            sel = np.sort(np.concatenate([has_ink, keep_no]))
            raw_ct, val125, sharp125, any125 = raw_ct[sel], val125[sel], sharp125[sel], any125[sel]
        zones125 = build_pu_zones_batch(sharp125, any125, val125, pos_thresh=0.50)
        sharp125_u8 = torch.from_numpy(np.clip(np.rint(sharp125 * 255.0), 0, 255).astype(np.uint8))
        pools.append(("p125:RAW->PAG1000", True, torch.from_numpy(np.ascontiguousarray(raw_ct)), torch.from_numpy(zones125), sharp125_u8))
        weights.append(P0125_WEIGHT)
        print(
            f"  [p125] RAW->PAG1000     : {len(raw_ct):4d} patches (Z<={meta125['max_z_pag']:.0f}, margin>={meta125['min_margin_below_13893']:.0f}vx) "
            f"| pos={(zones125==3).mean()*100:4.2f}% blank={(zones125==1).mean()*100:4.1f}% w={P0125_WEIGHT:.3f}",
            flush=True,
        )

    if not e9_dir.exists():
        if require_expanded9:
            raise FileNotFoundError(
                f"Missing required Expanded9 corpus directory: {e9_dir} "
                "(pass --allow-missing-expanded9 explicitly to omit it)."
            )
    if e9_dir.exists():
        print("=== [v9.7] Loading 16-slice Expanded9 256x256 (10 non-GP scrolls) ===", flush=True)
        e9_ct = np.load(e9_dir / "ct16.npy")
        e9_lab = np.load(e9_dir / "label.npy").astype(np.float32) / 255.0
        e9_msk = np.load(e9_dir / "mask.npy")
        e9_cpt = np.load(e9_dir / "stu_cpt.npy").astype(np.float32) / 255.0
        e9_pu = np.load(e9_dir / "pu_soft.npy").astype(np.float32) / 255.0
        meta = json.loads((e9_dir / "meta.json").read_text())

        for sc, w in E9_WEIGHTS.items():
            if sc in BLOCKED_SCROLLS:
                raise RuntimeError(f"COMPLIANCE STOP: blocked scroll {sc}")
            assert_training_crop_safe(sc, 0, 10000)
            idx = [i for i, r in enumerate(meta["patches"]) if r["scroll"] == sc]
            if not idx:
                raise ValueError(f"Expanded9 metadata contains 0 patches for required scroll {sc}")
            if max_patches_per_pool > 0:
                idx = idx[:max_patches_per_pool]
            ct_s = np.ascontiguousarray(e9_ct[idx])
            c_sub, p_sub, l_sub = e9_cpt[idx], e9_pu[idx], e9_lab[idx]
            base_m = (e9_msk[idx] > 127) & (ct_s[:, 7] > 0)
            clash = (np.abs(c_sub - l_sub) > 0.65) & (np.abs(p_sub - l_sub) > 0.65)
            val_m = base_m & (~clash)
            geom = np.power(np.clip(c_sub, 0.0, 1.0), 0.80) * np.power(np.clip(p_sub, 0.0, 1.0), 0.60)
            sharp = np.clip(0.45 * geom + 0.25 * p_sub + 0.30 * l_sub, 0.0, 1.0)
            any_tr = np.maximum(np.maximum(c_sub, p_sub), l_sub)
            zones = build_pu_zones_batch(sharp, any_tr, val_m, pos_thresh=0.52)
            sharp_u8 = torch.from_numpy(np.clip(np.rint(sharp * 255.0), 0, 255).astype(np.uint8))
            pools.append((f"e9:{sc}", False, torch.from_numpy(ct_s), torch.from_numpy(zones), sharp_u8))
            weights.append(w)
            print(
                f"  [e9] {sc:18s}: {len(idx):4d} patches | pos={(zones==3).mean()*100:4.2f}% "
                f"blank={(zones==1).mean()*100:4.1f}% w={w:.3f}",
                flush=True,
            )

    probs = np.asarray(weights, dtype=np.float64)
    probs /= probs.sum()
    return pools, probs


@torch.no_grad()
def sample_v97_batch_gpu(
    pools,
    probs: np.ndarray,
    bs: int,
    crop_xy: int,
    device: str,
    rng: np.random.Generator,
    *,
    arch: str,  # 'reader' (17 planes d=-8..+8, MAD norm) or 'studio' (16 planes d=-8..+7, clamp200/255)
    warp25_max: float = 1.8,
    warp16_max: float = 0.70,
    phase_aug_prob: float = 0.25,
):
    """Chirality-preserving (ZERO mirroring!) peel-jittered batch sampler."""
    assert arch in ("reader", "studio")
    n_planes = 17 if arch == "reader" else 16
    choices = rng.choice(len(pools), size=bs, p=probs)

    ct_out = torch.empty((bs, n_planes, 256, 256), device=device, dtype=torch.float32)
    zn_out = torch.empty((bs, 256, 256), device=device, dtype=torch.float32)
    tg_out = torch.empty((bs, 256, 256), device=device, dtype=torch.float32)

    for bi, si in enumerate(choices):
        _, is_25, ct_t, zn_t, tg_t = pools[int(si)]
        pi = int(rng.integers(0, len(ct_t)))
        ct_p = ct_t[pi].to(device, dtype=torch.float32, non_blocking=True)
        zn_out[bi] = zn_t[pi].to(device, dtype=torch.float32, non_blocking=True)
        tg_out[bi] = tg_t[pi].to(device, dtype=torch.float32, non_blocking=True) / 255.0

        D = ct_p.shape[0]
        # Smooth 2D peel jitter on INPUT ONLY (target stays cleanly at d=0!)
        wmax = warp25_max if is_25 else warp16_max
        if float(rng.random()) < 0.80:
            g_lo = torch.empty((1, 1, 4, 4), device=device).uniform_(-1.0, 1.0)
            undul = F.interpolate(g_lo, size=(256, 256), mode="bicubic", align_corners=True)[0, 0]
            bias = float(rng.normal(0.0, 0.60 if is_25 else 0.25))
            amp = float(rng.uniform(0.0, 1.10 if is_25 else 0.45))
            delta = (bias + amp * undul).clamp(-wmax, wmax)
        else:
            delta = torch.zeros((256, 256), device=device)

        if is_25:
            # 25-slice arrays have d=0 at index 12 -> d=-8..+8 is [4..20] (17), d=-8..+7 is [4..19] (16)!
            start = 4.0
        else:
            # 16-slice Expanded9 has d=-8..+7 at indices [0..15]: reader pads d=+8 by edge clamp
            start = 0.0

        base = torch.arange(n_planes, device=device, dtype=torch.float32).view(n_planes, 1, 1) + start + delta[None]
        zc = base.clamp(0.0, float(D) - 1.001)
        z0 = zc.long()
        a = zc - z0.float()
        ct_out[bi] = (1.0 - a) * torch.gather(ct_p, 0, z0) + a * torch.gather(ct_p, 0, (z0 + 1).clamp_max(D - 1))

    # ZERO MIRRORING! Only proper rotations (cardinal 0/90/180/270 + +-18 deg tilt) + scale [0.90, 1.12]
    cardinal = torch.from_numpy(rng.integers(0, 4, size=bs) * (math.pi / 2.0)).to(device=device, dtype=torch.float32)
    tilt = torch.empty(bs, device=device).uniform_(-0.31, 0.31)  # +-18 deg
    ang = cardinal + tilt
    sc = torch.empty(bs, device=device).uniform_(0.90, 1.12)
    zoom = crop_xy / 256.0
    ca = torch.cos(ang) / sc * zoom
    sa = torch.sin(ang) / sc * zoom
    tx = torch.empty(bs, device=device).uniform_(-0.12, 0.12)
    ty = torch.empty(bs, device=device).uniform_(-0.12, 0.12)
    theta = torch.zeros((bs, 2, 3), device=device, dtype=torch.float32)
    theta[:, 0, 0] = ca
    theta[:, 0, 1] = -sa
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sa
    theta[:, 1, 1] = ca
    theta[:, 1, 2] = ty

    grid = F.affine_grid(theta, size=(bs, n_planes + 1, crop_xy, crop_xy), align_corners=False)
    ct_tg = torch.cat([ct_out, tg_out[:, None]], dim=1)
    warped_ct_tg = F.grid_sample(ct_tg, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    # Nearest-neighbor warp for discrete PU zones (0, 1, 2, 3) so zone labels NEVER blur!
    zn_c = F.grid_sample(zn_out[:, None], grid, mode="nearest", padding_mode="zeros", align_corners=False).long()
    ct_c = warped_ct_tg[:, :n_planes]
    tg_c = warped_ct_tg[:, n_planes : n_planes + 1].clamp(0.0, 1.0)

    # Mild depth-axis propagation-phase edge-ringing augmentation (simulates 1.2m vs 0.2m phase contrast)
    if phase_aug_prob > 0.0:
        do_ph = torch.rand((bs, 1, 1, 1), device=device) < phase_aug_prob
        if do_ph.any():
            pad_z = F.pad(ct_c, (0, 0, 0, 0, 1, 1), mode="replicate")
            lap_z = pad_z[:, :-2] + pad_z[:, 2:] - 2.0 * ct_c
            alpha = torch.empty((bs, 1, 1, 1), device=device).uniform_(-0.16, 0.20)
            ct_c = torch.where(do_ph, (ct_c + alpha * lap_z).clamp(0.0, 255.0), ct_c)

    # Photometric gain + slight sensor noise
    gain = torch.empty((bs, 1, 1, 1), device=device).uniform_(0.90, 1.10)
    bias_ct = torch.empty((bs, 1, 1, 1), device=device).uniform_(-6.0, 6.0)
    ct_c = (ct_c * gain + bias_ct + torch.randn_like(ct_c) * 1.5).clamp(0.0, 255.0)

    if arch == "studio":
        # Exact Studio-CPT normalization: clamp(0, 200) / 255.0
        x = ct_c.clamp(0.0, 200.0) / 255.0
    else:
        # Exact v9_predictor.read_hybrid_whole_sheet normalization: valid-interior MAD (clamp >= 4.0)
        x = torch.zeros_like(ct_c)
        valid_xy = zn_c[:, 0] > 0
        for bi in range(bs):
            m = valid_xy[bi]
            v = ct_c[bi][:, m] if int(m.sum()) > 64 else ct_c[bi].reshape(-1)
            med = v.median()
            mad = (v - med).abs().median().clamp_min(4.0)
            x[bi] = ((ct_c[bi] - med) / (1.4826 * mad)).clamp(-4.0, 4.0)

    return x[:, None], zn_c, tg_c


def load_306b_oracle(oracle_dir: Path):
    """Load 100%-unseen canonical PHerc0306B Oracle (clean + deterministic +-1.5 vx warped slabs)."""
    slab25 = np.load(oracle_dir / "306b_oracle_slab25.npy")[::-1].copy()
    lab = np.load(oracle_dir / "306-labels.npz")
    keep = lab["group"].ravel() > 0
    yk = lab["label"].ravel().astype(int)[keep]

    H, W = slab25.shape[1:]
    rng_val = np.random.default_rng(777)
    g3 = rng_val.uniform(-1.5, 1.5, size=(1, 1, 8, 12)).astype(np.float32)
    warp3 = F.interpolate(torch.from_numpy(g3), size=(H, W), mode="bicubic", align_corners=True)[0, 0].numpy()

    def _slice_pair(start_idx: int, n_planes: int):
        clean = slab25[start_idx : start_idx + n_planes].astype(np.float32)
        base = np.arange(start_idx, start_idx + n_planes, dtype=np.float32)[:, None, None] + warp3[None]
        zc = np.clip(base, 0.0, 23.999)
        z0 = np.floor(zc).astype(np.int32)
        a = zc - z0
        yy = np.arange(H, dtype=np.int32)[None, :, None]
        xx = np.arange(W, dtype=np.int32)[None, None, :]
        warped = ((1.0 - a) * slab25[z0, yy, xx] + a * slab25[np.minimum(z0 + 1, 24), yy, xx]).astype(np.float32)
        return clean, warped

    # Reader uses 17 planes d=-8..+8 (idx 4:21); Studio uses 16 planes d=-8..+7 (idx 4:20)
    r_clean, r_warp = _slice_pair(4, 17)
    s_clean, s_warp = _slice_pair(4, 16)
    return {
        "reader_clean": r_clean,
        "reader_warp": r_warp,
        "studio_clean": s_clean,
        "studio_warp": s_warp,
        "keep": keep,
        "yk": yk,
    }


@torch.inference_mode()
def eval_reader_306b(net: nn.Module, slab17: np.ndarray, yk: np.ndarray, keep: np.ndarray, *, device: str = "cuda", stretch_pu: bool = False) -> dict:
    net.eval()
    D, H, W = slab17.shape
    tile, core = 256, 192
    pad = (tile - core) // 2
    pad_y = pad + (core - H % core) % core
    pad_x = pad + (core - W % core) % core
    x_pad = np.pad(slab17, ((0, 0), (pad, pad_y), (pad, pad_x)), mode="reflect")
    Hp, Wp = x_pad.shape[1] - 2 * pad, x_pad.shape[2] - 2 * pad
    out = np.zeros((Hp, Wp), dtype=np.float32)
    coords = [(y0, x0) for y0 in range(0, Hp, core) for x0 in range(0, Wp, core)]
    for b0 in range(0, len(coords), 16):
        sub = coords[b0 : b0 + 16]
        crops = []
        for y0, x0 in sub:
            c = x_pad[:, y0 : y0 + tile, x0 : x0 + tile]
            med = float(np.median(c))
            mad = max(4.0, float(np.median(np.abs(c - med))))
            crops.append(np.clip((c - med) / (1.4826 * mad), -4.0, 4.0))
        bx = torch.from_numpy(np.stack(crops, axis=0)[:, None]).to(device, dtype=torch.float32)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            p0 = net(bx)[:, 0].float().sigmoid()
            p2 = net(bx.flip(3, 4))[:, 0].float().sigmoid().flip(1, 2)
            p = 0.5 * (p0 + p2)
            if stretch_pu:
                p = torch.clamp((p - 0.24) / 0.61, 0.0, 1.0)
        pc = p[:, pad : pad + core, pad : pad + core].cpu().numpy()
        for idx, (y0, x0) in enumerate(sub):
            out[y0 : y0 + core, x0 : x0 + core] = pc[idx]
    pr_2d = out[:H, :W]
    pr = pr_2d.ravel()[keep]
    bg_med = float(np.median(pr[yk == 0]))
    sharp_ratio = float((pr > 0.50).mean() / max(1e-6, (pr > 0.20).mean()))
    return {
        "ap": round(float(average_precision_score(yk, pr)), 4),
        "auc": round(float(roc_auc_score(yk, pr)), 4),
        "bg_med": round(bg_med, 4),
        "sharp50_20": round(sharp_ratio, 3),
    }


@torch.inference_mode()
def eval_studio_306b(net: nn.Module, slab16: np.ndarray, yk: np.ndarray, keep: np.ndarray, *, device: str = "cuda") -> dict:
    net.eval()
    D, H, W = slab16.shape
    tile, core = 192, 128
    pad = (tile - core) // 2
    pad_y = pad + (core - H % core) % core
    pad_x = pad + (core - W % core) % core
    x_pad = np.pad(slab16, ((0, 0), (pad, pad_y), (pad, pad_x)), mode="reflect")
    Hp, Wp = x_pad.shape[1] - 2 * pad, x_pad.shape[2] - 2 * pad
    out = np.zeros((Hp, Wp), dtype=np.float32)
    coords = [(y0, x0) for y0 in range(0, Hp, core) for x0 in range(0, Wp, core)]
    for b0 in range(0, len(coords), 16):
        sub = coords[b0 : b0 + 16]
        crops = [x_pad[:, y0 : y0 + tile, x0 : x0 + tile] for y0, x0 in sub]
        bx = torch.from_numpy(np.stack(crops, axis=0)[:, None]).to(device, dtype=torch.float32).clamp_(0.0, 200.0).div_(255.0)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            p0 = net(bx)[:, 0].float().sigmoid()
            p2 = net(bx.flip(3, 4))[:, 0].float().sigmoid().flip(1, 2)
            p = 0.5 * (p0 + p2)
        pc = p[:, pad : pad + core, pad : pad + core].cpu().numpy()
        for idx, (y0, x0) in enumerate(sub):
            out[y0 : y0 + core, x0 : x0 + core] = pc[idx]
    pr_2d = out[:H, :W]
    pr = pr_2d.ravel()[keep]
    bg_med = float(np.median(pr[yk == 0]))
    sharp_ratio = float((pr > 0.50).mean() / max(1e-6, (pr > 0.20).mean()))
    return {
        "ap": round(float(average_precision_score(yk, pr)), 4),
        "auc": round(float(roc_auc_score(yk, pr)), 4),
        "bg_med": round(bg_med, 4),
        "sharp50_20": round(sharp_ratio, 3),
    }


def update_ema(ema: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.data.mul_(decay).add_(pm.data, alpha=1.0 - decay)
        for be, bm in zip(ema.buffers(), model.buffers()):
            be.data.copy_(bm.data)
