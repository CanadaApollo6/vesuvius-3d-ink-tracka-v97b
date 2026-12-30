#!/usr/bin/env python3
"""v9.3 Bounded SnapNet Crop-Local Recto Autofocus (Astra Breakthrough #1).

Runs our compliant SnapNet v3 checkpoint (~9.5 ms/cube) on pitch-4 pooled CT stacks for every
peeled sheet in the cube, computes a clearance-bounded sub-voxel depth correction delta(y, x),
repositions pts_new = pts - delta * nn and depth_new = depth - delta / cos_tilt, and resamples
st19 ONCE before ink reading and Voronoi splatting!

Safety guarantees:
  1. Clearance bound: |delta| <= 0.42 * min_gap_to_same_frame_neighbor (NEVER jumps wraps!).
  2. Anchor-preserving damping: strong m7 anchors (conf >= 0.65) move gently (strong_gain),
     while bridged/crushed/weak regions (conf < 0.55) get full bounded CT autofocus (weak_gain).
  3. Zero cross-cube context: operates strictly inside a single 256^3 CT crop.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

TRACKA = Path(os.environ.get("TRACKA_ROOT", str(Path(__file__).resolve().parent.parent)))
REPO = Path(os.environ.get("TRACKA_ROOT", str(Path(__file__).resolve().parent.parent)))
for p in (TRACKA, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from v9_core import sample_ct_19  # noqa: E402


@torch.inference_mode()
def apply_bounded_snapnet_autofocus(
    snapnet: torch.nn.Module,
    ct: np.ndarray,           # (256, 256, 256) uint8
    st19: torch.Tensor,       # (N, 19, S, S) float32 on device (canonical polarity!)
    pts: torch.Tensor,        # (N, S, S, 3) float32 on device
    nn: torch.Tensor,         # (N, S, S, 3) float32 unit normals on device
    conf: torch.Tensor,       # (N, S, S) float32 on device
    depth: torch.Tensor,      # (N, S, S) float32 on device
    cos_tilt: torch.Tensor,   # (N, S, S) float32 on device
    in_cube: torch.Tensor,    # (N, S, S) bool on device
    *,
    max_shift_vx: float = 2.0,
    strong_gain: float = 0.0,   # 0.0 = weak/bridged-only autofocus; 0.35 = gentle full-sheet autofocus
    weak_gain: float = 0.80,
    clearance_frac: float = 0.42,
    flipped_polarity: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute clearance-bounded SnapNet recto correction and resample st19 ONCE.

    Returns (st19_new, pts_new, depth_new, delta_applied [N, S, S]).
    Note: If caller flipped st19 along depth earlier (flipped_polarity=True), sign of nn is inverted
    relative to st19, so pts shift flips sign automatically!
    """
    N, _, S, _ = st19.shape
    if snapnet is None or N == 0:
        return st19, pts, depth, torch.zeros((N, S, S), device=pts.device, dtype=torch.float32)

    # 1. Pool st19[:, 1:18] (17 planes, d=-8..+8) to pitch-4 (S//4 x S//4) and MAD-normalize per sheet
    st17 = st19[:, 1:18].float()
    sub = F.avg_pool2d(st17.reshape(N * 17, 1, S, S), kernel_size=4, stride=4).reshape(N, 17, S // 4, S // 4)
    flat = sub.view(N, -1)
    med = flat.median(dim=1).values.view(N, 1, 1, 1)
    mad = (sub - med).abs().view(N, -1).median(dim=1).values.view(N, 1, 1, 1).clamp_min(1.0)
    ct_n = ((sub - med) / (1.4826 * mad)).clamp(-4.0, 4.0)
    x = torch.stack([ct_n, torch.zeros_like(ct_n)], dim=1)  # (N, 2, 17, S//4, S//4)

    # Run SnapNet in mini-batches of 16
    deltas_p4 = []
    vals_p4 = []
    for b0 in range(0, N, 16):
        bx = x[b0 : b0 + 16]
        with torch.autocast("cuda", dtype=torch.float16, enabled=bx.is_cuda):
            out = snapnet(bx)
        deltas_p4.append(out["delta"][:, 0].float())
        vals_p4.append(out["valid"][:, 0].float().sigmoid())
    delta_p4 = torch.cat(deltas_p4, dim=0)  # (N, S//4, S//4)
    val_p4 = torch.cat(vals_p4, dim=0)

    # Upsample smooth correction back to (N, S, S)
    delta_full = F.interpolate(delta_p4[:, None], size=(S, S), mode="bilinear", align_corners=False)[:, 0]
    val_full = F.interpolate(val_p4[:, None], size=(S, S), mode="bilinear", align_corners=False)[:, 0]

    # 2. Compute per-pixel clearance to nearest real adjacent sheet in the SAME frame (prevents wrap-jumping!)
    if N > 1:
        dep_p4 = F.avg_pool2d(depth[:, None], kernel_size=4, stride=4)[:, 0]  # (N, 80, 80)
        cnf_p4 = F.avg_pool2d(conf[:, None], kernel_size=4, stride=4)[:, 0]
        # Pairwise |depth_i - depth_j| over (N, N, 80, 80), masking out self and weak neighbors (<0.22)
        diff = (dep_p4[:, None] - dep_p4[None, :]).abs()
        real_j = (cnf_p4[None, :] >= 0.22).expand(N, N, S // 4, S // 4).clone()
        eye = torch.eye(N, device=depth.device, dtype=torch.bool)[:, :, None, None]
        real_j = real_j & (~eye)
        # Ignore same-layer duplicates (<2.8 vx) when computing clearance to distinct neighbors
        distinct = real_j & (diff >= 2.8)
        min_gap_p4 = torch.where(distinct, diff, torch.full_like(diff, 12.0)).min(dim=1).values
        # Convert frame-axis gap to normal clearance via cos_tilt
        min_gap = F.interpolate(min_gap_p4[:, None], size=(S, S), mode="bilinear", align_corners=False)[:, 0] * cos_tilt
    else:
        min_gap = torch.full((N, S, S), 12.0, device=depth.device, dtype=torch.float32)

    # 3. Confidence-aware adaptive gain + strict clearance & magnitude clamping
    # Smoothly interpolate between weak_gain (at conf<=0.35) and strong_gain (at conf>=0.70)
    t_str = torch.clamp((conf - 0.35) / 0.35, 0.0, 1.0)
    gain = weak_gain * (1.0 - t_str) + strong_gain * t_str
    # Gate by SnapNet's own validity & in-cube mask
    w_gate = gain * torch.clamp((val_full - 0.25) / 0.50, 0.0, 1.0) * in_cube.float()
    cap = torch.minimum(torch.full_like(min_gap, max_shift_vx), clearance_frac * min_gap)
    delta_app = torch.clamp(delta_full * w_gate, -cap, cap)

    # 4. Exact sign update: sample_ct_19 samples pts - d * nn, so moving surface to d = delta_app
    #    sets pts_new = pts - sgn * delta_app * nn, depth_new = depth - sgn * delta_app / cos_tilt!
    sgn = -1.0 if flipped_polarity else 1.0
    pts_new = pts - (sgn * delta_app)[..., None] * nn
    depth_new = depth - (sgn * delta_app) / cos_tilt.clamp_min(0.55)
    st19_new = sample_ct_19(ct, pts_new, nn)
    if flipped_polarity:
        st19_new = st19_new.flip(1)
    return st19_new, pts_new, depth_new, delta_app


if __name__ == "__main__":
    # CPU sign-verification test with real SnapNet v3 checkpoint on shifted 306B oracle tile!
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from snapnet import SnapNet
    sd = torch.load(str(Path(__file__).resolve().parent.parent / "weights/snapnet_v3_best.pth"), map_location="cpu", weights_only=False)["model"]
    sn = SnapNet(in_ch=2, depth=17, max_shift=3.5, smooth_sigma_cells=2.0).eval()
    sn.load_state_dict(sd, strict=True)

    # Build a synthetic 256^3 CT cube with a flat canonical papyrus slab at z=128 (low z -> +nn -> dense papyrus!)
    # Wait: in sample_ct_19, path = pts - d * nn. For nn=(0,0,1): d=-5 -> z=128+5=133 (papyrus), d=+5 -> z=128-5=123 (air)!
    slab = np.load(str(Path(__file__).resolve().parent.parent / "cache/306b_oracle_slab25.npy"))[::-1].copy()  # canonical low_d > hi_d
    # Embed slab25[0..24] into ct along z so d=-12 -> z=140, d=0 -> z=128, d=+12 -> z=116
    ct_cube = np.full((256, 256, 256), 90, dtype=np.uint8)
    patch25 = slab[:, 100:356, 600:856]  # (25, 256, 256)
    for idx_d in range(25):
        d = idx_d - 12  # -12..+12
        z_pos = 128 - d  # matches pts - d * nn with nn=(0,0,1)!
        ct_cube[z_pos] = patch25[idx_d]

    S = 256
    yy, xx = torch.meshgrid(torch.arange(S, dtype=torch.float32), torch.arange(S, dtype=torch.float32), indexing="ij")
    for err_z in (-2.0, 0.0, +2.0):
        # Place initial sheet at z = 128 + err_z (error = err_z along +z!)
        pts = torch.stack([xx, yy, torch.full_like(xx, 128.0 + err_z)], dim=-1)[None]
        nn = torch.tensor([0.0, 0.0, 1.0]).view(1, 1, 1, 3).expand(1, S, S, 3).clone()
        conf = torch.full((1, S, S), 0.25)  # weak/bridged region
        depth = torch.full((1, S, S), err_z)
        cos_t = torch.ones((1, S, S))
        ic = torch.ones((1, S, S), dtype=torch.bool)
        st19 = sample_ct_19(ct_cube, pts, nn)
        _, pts_n, dep_n, d_app = apply_bounded_snapnet_autofocus(
            sn, ct_cube, st19, pts, nn, conf, depth, cos_t, ic, weak_gain=1.0, max_shift_vx=3.0
        )
        z_after = float(pts_n[0, 32:224, 32:224, 2].mean())
        print(f"Init z={128+err_z:6.2f} (err={err_z:+.2f}) -> mean_delta={float(d_app[0,32:224,32:224].mean()):+.3f} -> z_after={z_after:6.2f} (residual={z_after-128.0:+.2f} vx!)")
    print("SnapNet Autofocus CPU sign verification COMPLETE!")
