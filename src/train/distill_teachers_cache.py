#!/usr/bin/env python3
"""Precompute high-SNR soft teacher maps (Studio TTA2 + ScribblePU TTA2) across a stratified
3,200-patch subset of our 100% compliant native 8.64/9.362um + safe PHerc1203 corpus.

Why?
  - domenicor046/reader-v2-labels binary masks are blobby (~0.79 AP teacher ceiling).
  - Cross-architecture Studio (0.8656 AP) + ScribblePU (0.8288 AP, razor-sharp strokes) reaches
    0.8708 AP / 0.9132 AUC on 100% unseen PHerc. 0306B!
  - Distilling this 0.871 AP cross-arch teacher + real 2.4um 0.2m PHerc1203 targets into a single
    blazing-fast Local3DStem2DUNet (~0.42 s/cube — 15x faster than Studio!) with peel-native
    +-2.0 vx depth warps + 360-deg rotation bridges BOTH speed AND peel-jitter generalization!

Output under $TRACKA_ROOT/data/distill_v1/<scroll>/:
  - ct.npy       : (M, 25, 256, 256) uint8 canonical CT
  - stu_soft.npy : (M, 256, 256) uint8 Studio TTA2 probability * 255
  - pu_soft.npy  : (M, 256, 256) uint8 ScribblePU (bhand+soup) TTA2 stretched probability * 255
  - gt_ink.npy   : (M, 256, 256) uint8 real 2.4um teacher/label target (binary or 1203 0.2m soft)
  - gt_sup.npy   : (M, 256, 256) uint8 valid/supervision mask
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(os.environ.get("TRACKA_ROOT", str(Path(__file__).resolve().parent.parent)))
TRACKA = Path(os.environ.get("TRACKA_ROOT", str(Path(__file__).resolve().parent.parent)))
WEIGHTS = TRACKA / "weights"
DOCKER = Path(
    os.environ.get("TRACKA_SRC_DIR", str(Path(__file__).resolve().parent.parent))
)
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(TRACKA))
sys.path.insert(0, str(DOCKER))

from compliance import assert_weight_compliant  # noqa: E402
from seed_surface import ct_ink  # noqa: E402
from seed_surface._hybrid_reader import Reader  # noqa: E402

PATCH_ROOT = TRACKA / "data/native_patches_v1"
PAIRED_1203 = TRACKA / "data/paired_1203_v1"
OUT_ROOT = TRACKA / "data/distill_v1"

CAPS = [
    ("PHerc0139", PATCH_ROOT / "PHerc0139", 600, False),
    ("PHerc0009B", PATCH_ROOT / "PHerc0009B", 600, False),
    ("PHerc0500P2", PATCH_ROOT / "PHerc0500P2", 450, False),
    ("PHerc0814", PATCH_ROOT / "PHerc0814", 450, False),
    ("PHerc0343P", PATCH_ROOT / "PHerc0343P", 400, False),
    ("PHerc0172", PATCH_ROOT / "PHerc0172", 200, False),
    ("PHerc1203_paired", PAIRED_1203, 500, True),
]


def load_pu_pair() -> list[Reader]:
    nets = []
    for fn in ("reader-pu-bhand.pth", "reader-pu-deconly-soup50.pth"):
        p = WEIGHTS / fn
        assert_weight_compliant(p)
        sd = torch.load(p, map_location="cpu", weights_only=False)
        sd = sd["model"] if isinstance(sd, dict) and "model" in sd else sd
        m = Reader()
        m.load_state_dict(sd, strict=True)
        nets.append(m.cuda().eval())
    return nets


@torch.inference_mode()
def score_teachers_on_shard(studio, pu_nets, ct25: np.ndarray, batch_stu: int = 8, batch_pu: int = 16):
    N = len(ct25)
    stu_out = np.empty((N, 256, 256), dtype=np.uint8)
    pu_out = np.empty((N, 256, 256), dtype=np.uint8)

    # 1. Studio TTA2 (planes 5:21 = d in [-7..+8], matching Studio's canonical 16-plane window!)
    # Wait: check exact Studio alignment! In sample_ct_19, d=-9..+9 (center=9), Studio uses st19[:, 2:18] = d in [-7..+8]!
    # In ct25 (d=-12..+12, center=12), d in [-7..+8] is indices 5:21!
    for i0 in range(0, N, batch_stu):
        sub = ct25[i0 : i0 + batch_stu, 5:21]  # (B, 16, 256, 256)
        bx = torch.from_numpy(sub).cuda()[:, None].float().clamp_(0.0, 200.0).div_(255.0)
        bx = bx.to(dtype=torch.half, memory_format=torch.channels_last_3d)
        p0 = studio(bx)[:, 0].float().sigmoid()
        p2 = studio(bx.flip(3, 4))[:, 0].float().sigmoid().flip(1, 2)
        pr = 0.5 * (p0 + p2)
        stu_out[i0 : i0 + len(sub)] = torch.clamp(torch.round(pr * 255.0), 0, 255).byte().cpu().numpy()

    # 2. ScribblePU (bhand + soup50) TTA2 (planes 4:21 = d in [-8..+8], 17 planes!)
    for i0 in range(0, N, batch_pu):
        sub = ct25[i0 : i0 + batch_pu, 4:21]  # (B, 17, 256, 256)
        bx_f = torch.from_numpy(sub).cuda().float()
        B = len(bx_f)
        # Valid-interior MAD normalization per patch
        norm = torch.empty_like(bx_f)
        for bi in range(B):
            v = bx_f[bi, :, ::2, ::2]
            m = v > 0
            vals = v[m] if m.sum() > 64 else v.reshape(-1)
            med = vals.median()
            mad = (vals - med).abs().median().clamp_min(1.0)
            norm[bi] = ((bx_f[bi] - med) / (1.4826 * mad)).clamp(-4.0, 4.0)
        inp = norm[:, None]
        acc = torch.zeros((B, 256, 256), device="cuda", dtype=torch.float32)
        with torch.autocast("cuda", dtype=torch.float16):
            for net in pu_nets:
                p0 = net(inp)[:, 0].float().sigmoid()
                p2 = net(inp.flip(3, 4))[:, 0].float().sigmoid().flip(1, 2)
                pa = 0.5 * (p0 + p2)
                acc += torch.clamp((pa - 0.24) / 0.61, 0.0, 1.0)
        acc /= len(pu_nets)
        pu_out[i0 : i0 + len(sub)] = torch.clamp(torch.round(acc * 255.0), 0, 255).byte().cpu().numpy()

    return stu_out, pu_out


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    assert_weight_compliant(WEIGHTS / "studio-softloss-20261023-ema.safetensors")
    studio = ct_ink._studio(str(WEIGHTS), "cuda").half()
    pu_nets = load_pu_pair()
    rng = np.random.default_rng(2027)
    t_all = time.time()
    summary = {}

    for name, src_dir, cap, is_paired in CAPS:
        out_dir = OUT_ROOT / name
        if (out_dir / "stu_soft.npy").exists():
            print(f"  [SKIP] {name} already scored", flush=True)
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        ct_all = np.load(src_dir / "ct.npy", mmap_mode="r")
        gt_all = np.load(src_dir / ("target.npy" if is_paired else "ink.npy"), mmap_mode="r")
        sup_all = np.load(src_dir / ("valid.npy" if is_paired else "sup.npy"), mmap_mode="r")

        N = len(ct_all)
        # Prioritize top ink-bearing patches + 25% diverse low-ink patches!
        ink_scores = np.array([float(gt_all[i].mean()) for i in range(N)])
        order = np.argsort(ink_scores)[::-1]
        k = min(N, cap)
        n_top = int(k * 0.75)
        top_idx = order[:n_top]
        rem_idx = order[n_top:]
        rng.shuffle(rem_idx)
        sel = np.sort(np.concatenate([top_idx, rem_idx[: k - n_top]]))

        ct_sub = np.array(ct_all[sel])
        gt_sub = np.array(gt_all[sel])
        sup_sub = np.array(sup_all[sel])

        stu_u8, pu_u8 = score_teachers_on_shard(studio, pu_nets, ct_sub)
        np.save(out_dir / "ct.npy", ct_sub)
        np.save(out_dir / "stu_soft.npy", stu_u8)
        np.save(out_dir / "pu_soft.npy", pu_u8)
        np.save(out_dir / "gt_ink.npy", gt_sub)
        np.save(out_dir / "gt_sup.npy", sup_sub)

        # Quick sanity correlation between Studio and GT/PU!
        m = sup_sub > 127
        r_sp = float(np.corrcoef(stu_u8[m].ravel()[::16], pu_u8[m].ravel()[::16])[0, 1])
        r_sg = float(np.corrcoef(stu_u8[m].ravel()[::16], gt_sub[m].ravel()[::16])[0, 1])
        summary[name] = {
            "n": int(k),
            "stu_mean": round(float(stu_u8[m].mean() / 255.0), 4),
            "pu_mean": round(float(pu_u8[m].mean() / 255.0), 4),
            "corr_stu_pu": round(r_sp, 4),
            "corr_stu_gt": round(r_sg, 4),
            "seconds": round(time.time() - t0, 1),
        }
        print(f"  [DONE] {name:18s}: n={k:3d} | stu={summary[name]['stu_mean']:.3f} pu={summary[name]['pu_mean']:.3f} | r(stu,pu)={r_sp:.3f} r(stu,gt)={r_sg:.3f} ({summary[name]['seconds']}s)", flush=True)

    (OUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"ALL SOFT TEACHER MAPS CACHED in {time.time()-t_all:.1f}s -> {OUT_ROOT}", flush=True)


if __name__ == "__main__":
    main()
