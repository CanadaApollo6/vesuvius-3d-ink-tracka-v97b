#!/usr/bin/env python3
"""Score safe bottom-2/3 PHerc0125 PAG1000 slabs on Colab H100 (~20s!) to build crisp
RAW -> PAG1000 ink targets for v9.7_PU_Phase15 and v9.7_Studio_DecSharp.

Strictly compliant: asserts max_z <= 10,850 (>= 3,043 vx below z_reserved = 13,893 and
>= 609 vx below 0125_fl!).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file as load_sf

TRACKA = Path(os.environ.get("TRACKA_ROOT", str(Path(__file__).resolve().parent.parent)))
for p in (TRACKA, TRACKA / "src", TRACKA / "colab_bundle/src"):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from compliance import assert_training_crop_safe, assert_weight_compliant  # noqa: E402
from seed_surface._hybrid_reader import Reader  # noqa: E402


def load_studio(weights_dir: Path, device: str) -> torch.nn.Module:
    arch_p = weights_dir / "studio_model.py"
    code = arch_p.read_bytes()
    spec = importlib.util.spec_from_file_location("studio_model", arch_p)
    mod = importlib.util.module_from_spec(spec)
    exec(compile(code, str(arch_p), "exec"), mod.__dict__)
    sw = weights_dir / "studio-multiscroll-cpt-20261023-ema.safetensors"
    assert_weight_compliant(sw)
    m = mod.DeepResidualUNet(deeper=False)
    m.load_state_dict(load_sf(str(sw), device="cpu"), strict=True)
    return m.to(device).eval()


def load_pu_pair(weights_dir: Path, device: str) -> list[torch.nn.Module]:
    out = []
    for nm in ("reader-pu-bhand.pth", "reader-pu-deconly-soup50.pth"):
        wp = weights_dir / nm
        assert_weight_compliant(wp)
        sd = torch.load(wp, map_location="cpu", weights_only=False)
        sd = sd["model"] if isinstance(sd, dict) and "model" in sd else sd
        m = Reader().to(device)
        m.load_state_dict(sd, strict=True)
        out.append(m.eval())
    return out


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-dir", type=Path, default=TRACKA / "data/paired_0125_pag1000_v1")
    ap.add_argument("--weights-dir", type=Path, default=TRACKA / "weights")
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    meta = json.loads((args.pairs_dir / "meta.json").read_text())
    if float(meta["max_z_pag"]) > 10850.0:
        raise RuntimeError(f"COMPLIANCE STOP: max_z={meta['max_z_pag']} exceeds strict 10850 cap!")
    assert_training_crop_safe("PHerc0125", 8000, meta["max_z_pag"])

    pag = np.load(args.pairs_dir / "pag_ct.npy")  # (N, 17, 256, 256) uint8
    val = np.load(args.pairs_dir / "valid.npy") > 127
    N = len(pag)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    stu = load_studio(args.weights_dir, device)
    pus = load_pu_pair(args.weights_dir, device)

    out_stu = np.zeros((N, 256, 256), dtype=np.uint8)
    out_pu = np.zeros((N, 256, 256), dtype=np.uint8)

    for b0 in range(0, N, args.batch):
        b1 = min(N, b0 + args.batch)
        sub = pag[b0:b1]  # (B, 17, 256, 256)
        v_sub = val[b0:b1]

        # 1. Studio-CPT on d=-8..+7 (0:16) with 2-view 180-deg TTA
        xs = torch.from_numpy(sub[:, :16].astype(np.float32)[:, None]).to(device).clamp_(0.0, 200.0).div_(255.0)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            ps0 = stu(xs)[:, 0].float().sigmoid()
            ps2 = stu(xs.flip(3, 4))[:, 0].float().sigmoid().flip(1, 2)
            ps = (0.5 * (ps0 + ps2)).cpu().numpy()
        out_stu[b0:b1] = np.clip(np.rint(ps * 255.0), 0, 255).astype(np.uint8)

        # 2. ScribblePU (bhand + soup50) on d=-8..+8 (0:17) with valid-interior MAD norm & 2-view TTA
        xp_list = []
        for i in range(len(sub)):
            c = sub[i].astype(np.float32)
            m = v_sub[i]
            vals = c[:, m] if m.sum() > 64 else c.ravel()
            med = float(np.median(vals))
            mad = max(4.0, float(np.median(np.abs(vals - med))))
            xp_list.append(np.clip((c - med) / (1.4826 * mad), -4.0, 4.0))
        xp = torch.from_numpy(np.stack(xp_list, axis=0)[:, None]).to(device)
        acc = torch.zeros((len(sub), 256, 256), device=device, dtype=torch.float32)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            for mdl in pus:
                p0 = mdl(xp)[:, 0].float().sigmoid()
                p2 = mdl(xp.flip(3, 4))[:, 0].float().sigmoid().flip(1, 2)
                acc += torch.clamp((0.5 * (p0 + p2) - 0.24) / 0.61, 0.0, 1.0)
        acc /= float(len(pus))
        out_pu[b0:b1] = np.clip(np.rint(acc.cpu().numpy() * 255.0), 0, 255).astype(np.uint8)

    np.save(args.pairs_dir / "pag_stu.npy", out_stu)
    np.save(args.pairs_dir / "pag_pu.npy", out_pu)
    print(
        f"SCORED {N} safe PHerc0125 PAG1000 slabs in {time.time()-t0:.1f}s! "
        f"stu>0.5={(out_stu[val]>127).mean()*100:.2f}% pu>0.5={(out_pu[val]>127).mean()*100:.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
