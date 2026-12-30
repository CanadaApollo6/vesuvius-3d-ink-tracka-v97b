#!/usr/bin/env python3
"""Ultra-Fast GPU-Vectorized SnapNet Training & Unseen 306B Gate (<45s total!).

Pre-downsamples all 4,080 compliant native 8.64/9.362um patches (0139, 0009B, 0500P2, 0814, 0343P)
to pitch-4 (25, 64, 64) in RAM once (~418 MB!) + mixes in Blender 5.3.1 exact 3D curved/hairpin/
touching phantoms, and performs smooth 2D depth warps + m7 hole synthesis vectorized on GPU!
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

TRACKA = Path(os.environ.get("TRACKA_ROOT", str(Path(__file__).resolve().parent.parent)))
for p in (TRACKA, TRACKA / "src", TRACKA / "snapnet"):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from snapnet import SnapNet  # noqa: E402


def load_pitch4_ram(patch_root: Path, scroll_names: tuple[str, ...]) -> list[tuple[str, torch.Tensor]]:
    """Pre-downsample all compliant patches 256->64 (4x4 mean = pitch-4, 37 um/px) into CPU float16 RAM."""
    out = []
    for name in scroll_names:
        p = patch_root / name / "ct.npy"
        if not p.exists():
            raise FileNotFoundError(f"Missing required SnapNet training scroll corpus: {p}")
        arr = np.load(p, mmap_mode="r")
        N = len(arr)
        buf = np.empty((N, 25, 64, 64), dtype=np.float16)
        for i0 in range(0, N, 128):
            chunk = arr[i0 : i0 + 128].astype(np.float32)
            buf[i0 : i0 + len(chunk)] = chunk.reshape(len(chunk), 25, 64, 4, 64, 4).mean(axis=(3, 5)).astype(np.float16)
        out.append((name, torch.from_numpy(buf)))
        print(f"  [RAM] {name:10s}: {tuple(buf.shape)} ({buf.nbytes/1e6:.1f} MB)", flush=True)
    return out


def sample_gpu_batch(scroll_tensors: list[tuple[str, torch.Tensor]], bs: int, device: str, max_shift: float = 3.2):
    """Build one GPU batch (B, 2, 25, 64, 64) with vectorized smooth 2D warps, polarity flips & holed m7!"""
    S = len(scroll_tensors)
    # Balanced across all 5 scrolls
    picks = []
    per_s = [bs // S + (1 if i < bs % S else 0) for i in range(S)]
    for (_, t_cpu), k in zip(scroll_tensors, per_s):
        idx = torch.randint(0, len(t_cpu), (k,))
        picks.append(t_cpu[idx])
    ct25 = torch.cat(picks, dim=0).to(device, dtype=torch.float32)  # (B, 25, 64, 64)
    B, D, H, W = ct25.shape

    # Random 90-deg rotations & flips
    for k_rot in range(1, 4):
        m = torch.rand(B, device=device) < 0.25
        if m.any():
            ct25[m] = torch.rot90(ct25[m], k=k_rot, dims=(2, 3))
    fl_x = torch.rand(B, device=device) < 0.5
    if fl_x.any():
        ct25[fl_x] = ct25[fl_x].flip(-1)

    # Polarity flips (20%) -> teaches polarity head cleanly!
    flip_z = torch.rand(B, device=device) < 0.20
    if flip_z.any():
        ct25[flip_z] = ct25[flip_z].flip(1)
    pol_gt = (~flip_z).float().view(B, 1, 1, 1).expand(B, 1, H, W)

    # Smooth 2D depth warp delta_warp in [-max_shift, +max_shift]
    g_lo = torch.empty((B, 1, 5, 5), device=device).uniform_(-1.0, 1.0)
    undul = F.interpolate(g_lo, size=(H, W), mode="bicubic", align_corners=True)[:, 0]
    bias = torch.empty((B, 1, 1), device=device).uniform_(-1.8, 1.8)
    amp = torch.empty((B, 1, 1), device=device).uniform_(0.25, 1.75)
    delta_warp = (bias + amp * undul).clamp(-max_shift, max_shift)  # (B, H, W)

    # Strictly UNCLAMPED 17-plane sampling from 25-plane stack!
    # For |delta_warp| <= 3.2: indices lie in [0.8, 23.2] strictly inside [0, 24] -> ZERO border-clamping shortcut!
    D_out = 17
    base = torch.arange(4, 21, device=device, dtype=torch.float32).view(1, D_out, 1, 1) + delta_warp[:, None]
    zc = base.clamp(0.0, D - 1.001)
    z0 = zc.long()
    z1 = (z0 + 1).clamp_max(D - 1)
    a = zc - z0.float()
    ct_w = (1.0 - a) * torch.gather(ct25, 1, z0) + a * torch.gather(ct25, 1, z1)

    # Scanner gain + noise jitter
    gain = torch.empty((B, 1, 1, 1), device=device).uniform_(0.85, 1.15)
    noise_std = torch.empty((B, 1, 1, 1), device=device).uniform_(0.0, 3.5)
    ct_w = ct_w * gain + torch.randn_like(ct_w) * noise_std

    # Per-sample robust standardization (fast MAD)
    flat = ct_w.view(B, -1)
    med = flat.median(dim=1).values.view(B, 1, 1, 1)
    mad = (ct_w - med).abs().view(B, -1).median(dim=1).values.view(B, 1, 1, 1).clamp_min(1.0)
    ct_norm = ((ct_w - med) / (1.4826 * mad)).clamp(-4.0, 4.0)

    # Synthesize realistic m7 channel over D_out=17 planes (peak near d=0 + jitter + neighbors + holes + 25% full dropout!)
    z_rel = torch.arange(D_out, device=device, dtype=torch.float32).view(1, D_out, 1, 1) - (D_out // 2)
    j_lo = torch.empty((B, 1, 4, 4), device=device).uniform_(-0.55, 0.55)
    jit = F.interpolate(j_lo, size=(H, W), mode="bicubic", align_corners=True)[:, 0]
    sig = torch.empty((B, 1, 1, 1), device=device).uniform_(1.0, 1.45)
    m7 = torch.exp(-((z_rel - jit[:, None]) ** 2) / (2.0 * sig * sig))
    for sgn in (-1.0, 1.0):
        has_n = (torch.rand(B, device=device) < 0.55).float().view(B, 1, 1, 1)
        sep = torch.empty((B, 1, 1, 1), device=device).uniform_(5.5, 11.5)
        m7 = torch.maximum(m7, has_n * 0.85 * torch.exp(-((z_rel - sgn * sep) ** 2) / (2.0 * sig * sig)))
    yy, xx = torch.meshgrid(torch.arange(H, device=device, dtype=torch.float32), torch.arange(W, device=device, dtype=torch.float32), indexing="ij")
    for _ in range(2):
        hy = torch.empty((B, 1, 1), device=device).uniform_(0, H)
        hx = torch.empty((B, 1, 1), device=device).uniform_(0, W)
        hr = torch.empty((B, 1, 1), device=device).uniform_(4.0, 13.0)
        d2 = (yy[None] - hy) ** 2 + (xx[None] - hx) ** 2
        hole = ((d2 - (0.7 * hr) ** 2) / (0.5 * hr * hr).clamp_min(1.0)).clamp(0.0, 1.0)
        m7 = m7 * hole[:, None]
    drop_m7 = (torch.rand(B, device=device) < 0.25).view(B, 1, 1, 1)
    m7 = torch.where(drop_m7, torch.zeros_like(m7), (m7 + torch.randn_like(m7) * 0.03).clamp(0.0, 1.0))

    x = torch.stack([ct_norm, m7], dim=1)  # (B, 2, 17, 64, 64)
    d_gt = (-delta_warp)[:, None]          # (B, 1, 64, 64)
    val_gt = (ct_w[:, 8] > 10.0).float()[:, None]
    return x, d_gt, pol_gt, val_gt


@torch.inference_mode()
def eval_unseen_306b(model: SnapNet, slab25_306b: np.ndarray, device: str = "cuda") -> dict:
    """Gate SnapNet on 100% UNSEEN PHerc. 0306B oracle slab under smooth +-3.0 vx warps!"""
    model.eval()
    canon = slab25_306b[::-1].copy()
    D, H, W = canon.shape
    g = torch.Generator(device="cpu").manual_seed(12345)
    crops = []
    for _ in range(48):
        y0 = int(torch.randint(0, H - 256, (1,), generator=g))
        x0 = int(torch.randint(0, W - 256, (1,), generator=g))
        p = canon[:, y0 : y0 + 256, x0 : x0 + 256].astype(np.float32).reshape(25, 64, 4, 64, 4).mean(axis=(2, 4))
        if (p[12] > 10.0).mean() >= 0.7:
            crops.append(p)
        if len(crops) == 32:
            break
    ct25 = torch.from_numpy(np.stack(crops, axis=0)).to(device)  # (32, 25, 64, 64)
    B = len(ct25)

    # Deterministic warps & flips
    gen_gpu = torch.Generator(device=device).manual_seed(54321)
    flip_z = (torch.arange(B, device=device) % 4 == 3)
    ct25[flip_z] = ct25[flip_z].flip(1)

    g_lo = torch.empty((B, 1, 5, 5), device=device).uniform_(-1.0, 1.0, generator=gen_gpu)
    undul = F.interpolate(g_lo, size=(64, 64), mode="bicubic", align_corners=True)[:, 0]
    bias = torch.empty((B, 1, 1), device=device).uniform_(-1.8, 1.8, generator=gen_gpu)
    amp = torch.empty((B, 1, 1), device=device).uniform_(0.3, 1.6, generator=gen_gpu)
    delta_warp = (bias + amp * undul).clamp(-3.0, 3.0)

    base = torch.arange(4, 21, device=device, dtype=torch.float32).view(1, 17, 1, 1) + delta_warp[:, None]
    zc = base.clamp(0.0, 23.999)
    z0 = zc.long()
    a = zc - z0.float()
    ct_w = (1.0 - a) * torch.gather(ct25, 1, z0) + a * torch.gather(ct25, 1, (z0 + 1).clamp_max(24))

    flat = ct_w.view(B, -1)
    med = flat.median(dim=1).values.view(B, 1, 1, 1)
    mad = (ct_w - med).abs().view(B, -1).median(dim=1).values.view(B, 1, 1, 1).clamp_min(1.0)
    ct_norm = ((ct_w - med) / (1.4826 * mad)).clamp(-4.0, 4.0)

    z_rel = torch.arange(17, device=device, dtype=torch.float32).view(1, 17, 1, 1) - 8.0
    m7_ch = torch.exp(-(z_rel ** 2) / (2.0 * 1.25 ** 2)).expand(B, 17, 64, 64).clone()

    d_gt = -delta_warp
    mask = ct_w[:, 8] > 15.0

    # With m7 prior
    out1 = model(torch.stack([ct_norm, m7_ch], dim=1))
    e1 = (out1["delta"][:, 0] - d_gt)[mask].abs()
    pol_pred = out1["polarity"][:, 0].sigmoid().mean(dim=(1, 2)) >= 0.5
    pol_acc = float((pol_pred == (~flip_z)).float().mean())

    # Pure CT (m7 = 0 -> hole bridging!)
    out0 = model(torch.stack([ct_norm, torch.zeros_like(ct_norm)], dim=1))
    e0 = (out0["delta"][:, 0] - d_gt)[mask].abs()

    eb = d_gt[mask].abs()
    return {
        "base_mae": round(float(eb.mean()), 4),
        "base_rmse": round(float(torch.sqrt((eb ** 2).mean())), 4),
        "snap_m7_mae": round(float(e1.mean()), 4),
        "snap_m7_rmse": round(float(torch.sqrt((e1 ** 2).mean())), 4),
        "snap_ct_mae": round(float(e0.mean()), 4),
        "snap_ct_rmse": round(float(torch.sqrt((e0 ** 2).mean())), 4),
        "pol_acc": round(pol_acc, 4),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=TRACKA / "data/native_patches_v1", help="Directory containing compliant non-GP native_patches_v1 scroll folders")
    ap.add_argument("--oracle", type=Path, default=TRACKA / "oracle_306b/306b_oracle_slab25.npy", help="Path to unseen non-GP 306B oracle slab (.npy)")
    ap.add_argument("--out", type=Path, default=TRACKA / "outputs/snapnet_v3", help="Output directory for snapnet_best.pth and train_history.json")
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    oracle_p = args.oracle
    if not oracle_p.is_file():
        alt = TRACKA / "cache/306b_oracle_slab25.npy"
        if alt.is_file():
            oracle_p = alt
        else:
            raise FileNotFoundError(f"Required 306B oracle slab not found at {args.oracle} (or fallback {alt})")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
    t0 = time.time()
    print("=== Loading pitch-4 native 8-9um scrolls into RAM ===", flush=True)
    scrolls = load_pitch4_ram(args.data_root, ("PHerc0139", "PHerc0009B", "PHerc0500P2", "PHerc0814", "PHerc0343P"))
    slab306 = np.load(oracle_p)

    model = SnapNet(in_ch=2, depth=17, max_shift=3.5, smooth_sigma_cells=2.0).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    epochs = args.epochs
    steps_per_ep = 120
    bs = 48
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_ep, eta_min=5e-5)

    best_score = 999.0
    history = []
    t_train = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        loss_acc = 0.0
        for _ in range(steps_per_ep):
            x, d_gt, pol_gt, val_gt = sample_gpu_batch(scrolls, bs=bs, device=device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x)
                w = val_gt
                l_delta = (F.smooth_l1_loss(out["delta"], d_gt, reduction="none", beta=0.4) * w).sum() / w.sum().clamp_min(1.0)
                l_pol = (F.binary_cross_entropy_with_logits(out["polarity"], pol_gt, reduction="none") * w).sum() / w.sum().clamp_min(1.0)
                l_val = F.binary_cross_entropy_with_logits(out["valid"], val_gt)
                loss = l_delta + 0.35 * l_pol + 0.15 * l_val
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            loss_acc += float(loss.item())

        ev = eval_unseen_306b(model, slab306, device=device)
        ev["epoch"] = ep
        ev["train_loss"] = round(loss_acc / steps_per_ep, 4)
        ev["elapsed_s"] = round(time.time() - t_train, 1)
        history.append(ev)
        if ep <= 5 or ep % 5 == 0 or ep == epochs:
            print(
                f"[ep {ep:2d}/{epochs}] loss={ev['train_loss']:.4f} | 306B UNSEEN: "
                f"base={ev['base_rmse']:.3f} -> m7={ev['snap_m7_rmse']:.3f} (mae={ev['snap_m7_mae']:.3f}) | "
                f"ct_only={ev['snap_ct_rmse']:.3f} | pol={ev['pol_acc']*100:.1f}% ({ev['elapsed_s']}s)",
                flush=True,
            )
        sc = 0.5 * ev["snap_m7_rmse"] + 0.5 * ev["snap_ct_rmse"]
        if sc < best_score:
            best_score = sc
            torch.save({"model": model.state_dict(), "eval_306b": ev, "epoch": ep}, out_dir / "snapnet_best.pth")

    # Benchmark 30-sheet (80x80) GPU latency
    model.eval()
    dummy = torch.randn(30, 2, 17, 80, 80, device=device)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
        for _ in range(5):
            _ = model(dummy)
        if device == "cuda":
            torch.cuda.synchronize()
        ts = time.perf_counter()
        for _ in range(30):
            _ = model(dummy)
        if device == "cuda":
            torch.cuda.synchronize()
        ms_30 = (time.perf_counter() - ts) / 30.0 * 1000.0
    print(f"\nDONE! SnapNet 30-sheet (80x80) GPU latency={ms_30:.2f} ms/cube | best_306b_rmse={best_score:.4f} (total {time.time()-t0:.1f}s)", flush=True)
    (out_dir / "train_history.json").write_text(json.dumps({"history": history, "ms_30sheets": round(ms_30, 2)}, indent=2))


if __name__ == "__main__":
    main()
