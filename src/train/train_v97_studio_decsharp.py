#!/usr/bin/env python3
"""Train Track A v9.7 Arm B: v97_Studio_DecSharp (DeepResidualUNet Decoder-Only Sharpening Pilot).

Why decoder-only + BrierNNPULoss + zero mirroring fixes every flaw of the earlier full-model v9_studio_peel:
  1. FREEZES stem + all 5 encoder/bottleneck stages (enc[0..4], down[0..3]) so 100% of Studio-CPT's
     multi-scroll representation & PHerc0125 recall stays intact!
  2. Unfreezes ONLY up + fuse + dec + head + depth_logits at gentle LR=3e-6, EMA=0.992, bf16, batch=16, 256x256!
  3. Exact canonical -8..+7 window (4:20 in 25-slice slabs) and ZERO mirroring (preserves letter chirality!).
  4. BrierNNPULoss sharpens Studio-CPT from sigma~22 px clouds down to crisp open-counter strokes AND
     anchors verified certain-blank papyrus (EDT >= 16 px) strictly to 0.0 (killing 0257's med=0.17 haze!).
  5. Safe bottom-2/3 PHerc0125 RAW->PAG1000 (Z<=10850) + PHerc1203 9.36um->2.4um (Z<=11767) + 12 non-GP scrolls!
  6. Gates EVERY 100 steps on 100%-unseen canonical PHerc0306B Oracle (clean & +-1.5 vx warped AP/AUC/bg/sharpness)!
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file as load_sf, save_file as save_sf

TRACKA = Path(os.environ.get("TRACKA_ROOT", str(Path(__file__).resolve().parent.parent)))
for p in (TRACKA, TRACKA / "src", TRACKA / "train"):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from compliance import assert_weight_compliant  # noqa: E402
from v97_common import (  # noqa: E402
    BrierNNPULoss,
    eval_studio_306b,
    load_306b_oracle,
    load_v97_corpus_ram,
    sample_v97_batch_gpu,
    update_ema,
)


def load_studio_cpt(weights_dir: Path, device: str) -> torch.nn.Module:
    arch_p = weights_dir / "studio_model.py"
    code = arch_p.read_bytes()
    spec = importlib.util.spec_from_file_location("studio_model", arch_p)
    mod = importlib.util.module_from_spec(spec)
    exec(compile(code, str(arch_p), "exec"), mod.__dict__)
    sw = weights_dir / "studio-multiscroll-cpt-20261023-ema.safetensors"
    assert_weight_compliant(sw)
    m = mod.DeepResidualUNet(deeper=False)
    m.load_state_dict(load_sf(str(sw), device="cpu"), strict=True)
    return m.to(device)


def freeze_encoder_keep_decoder(net: torch.nn.Module) -> list[torch.nn.Parameter]:
    """Freeze stem, enc[0..4], down[0..3]; train ONLY up, fuse, dec, head, depth_logits!"""
    for p in net.parameters():
        p.requires_grad = False
    trainable = []
    for name, p in net.named_parameters():
        if name.startswith(("up.", "fuse.", "dec.", "head.")) or name == "depth_logits":
            p.requires_grad = True
            trainable.append(p)
    n_tr = sum(p.numel() for p in trainable)
    n_tot = sum(p.numel() for p in net.parameters())
    print(f"[Studio DecSharp] Trainable decoder params: {n_tr/1e6:.2f}M / {n_tot/1e6:.2f}M ({n_tr/n_tot*100:.1f}%)", flush=True)
    return trainable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=TRACKA / "data")
    ap.add_argument("--oracle-dir", type=Path, default=TRACKA / "oracle_306b")
    ap.add_argument("--weights-dir", type=Path, default=TRACKA / "weights")
    ap.add_argument("--out", type=Path, default=TRACKA / "outputs/v97_studio_decsharp")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--steps-per-epoch", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--crop-xy", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3.0e-6)
    ap.add_argument("--ema-decay", type=float, default=0.992)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--smoke", action="store_true", help="Fast CPU/GPU smoke test (2 steps)")
    ap.add_argument("--allow-no-oracle", action="store_true", help="Explicitly permit training without the 306B unseen oracle gate")
    ap.add_argument("--allow-missing-expanded9", action="store_true", help="Explicitly permit training without expanded9_stitched256_v1")
    ap.add_argument("--hf-upload-repo", type=str, default="")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    net = load_studio_cpt(args.weights_dir, device)
    trainable = freeze_encoder_keep_decoder(net)
    ema = copy.deepcopy(net).eval()

    pools, probs = load_v97_corpus_ram(
        args.data_root,
        use_0125_pag=True,
        require_expanded9=(not args.allow_missing_expanded9),
        max_patches_per_pool=8 if args.smoke else 0,
    )
    oracle_slab = args.oracle_dir / "306b_oracle_slab25.npy"
    if oracle_slab.exists():
        oracle = load_306b_oracle(args.oracle_dir)
    elif args.smoke or args.allow_no_oracle:
        oracle = None
    else:
        raise FileNotFoundError(
            f"Required 306B unseen validation oracle missing: {oracle_slab} "
            "(pass --allow-no-oracle explicitly to train without gating)."
        )

    if oracle is not None and not args.smoke:
        b_cl = eval_studio_306b(net, oracle["studio_clean"], oracle["yk"], oracle["keep"], device=device)
        b_wp = eval_studio_306b(net, oracle["studio_warp"], oracle["yk"], oracle["keep"], device=device)
        print(f"[ep 00] BASELINE Studio-CPT 306B: clean={b_cl} | warp={b_wp}", flush=True)

    criterion = BrierNNPULoss(w_pos=1.0, w_nnpu=0.85, w_neg=1.50, w_core=0.30)
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)

    n_epochs = 1 if args.smoke else args.epochs
    n_steps = 2 if args.smoke else args.steps_per_epoch
    total_steps = n_epochs * n_steps
    warmup = min(50, max(1, total_steps // 10))

    history = []
    best_score = -1.0
    g_step = 0
    t0 = time.time()

    for ep in range(1, n_epochs + 1):
        # Keep frozen encoder in eval() so encoder dropout stays deterministic; train decoder cleanly!
        net.eval()
        for m in (net.up, net.fuse, net.dec, net.head):
            m.train()

        ep_t0 = time.time()
        loss_acc, rpos_acc, rneg_acc, rnnpu_acc = [], [], [], []
        for st in range(1, n_steps + 1):
            g_step += 1
            lr_mult = g_step / warmup if g_step <= warmup else 0.5 * (1.0 + math.cos(math.pi * (g_step - warmup) / max(1, total_steps - warmup)))
            lr_cur = args.lr * max(0.10, lr_mult)
            for pg in opt.param_groups:
                pg["lr"] = lr_cur

            opt.zero_grad(set_to_none=True)
            ga = 1 if args.smoke else max(1, int(args.grad_accum))
            bs_micro = 1 if args.smoke else args.batch_size
            step_loss = 0.0
            step_pos, step_neg, step_nnpu = [], [], []
            for _ in range(ga):
                x, zn, tg = sample_v97_batch_gpu(
                    pools, probs,
                    bs=bs_micro,
                    crop_xy=64 if args.smoke else args.crop_xy,
                    device=device, rng=rng, arch="studio",
                    warp25_max=1.6, warp16_max=0.60, phase_aug_prob=0.25,
                )
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                    logits = net(x)
                    loss, info = criterion(logits, zn, tg)
                (loss / float(ga)).backward()
                step_loss += float(loss.detach()) / float(ga)
                step_pos.append(info["r_pos"])
                step_neg.append(info["r_neg"])
                step_nnpu.append(info["r_nnpu"])
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            update_ema(ema, net, args.ema_decay)

            loss_acc.append(step_loss)
            rpos_acc.append(float(np.mean(step_pos)))
            rneg_acc.append(float(np.mean(step_neg)))
            rnnpu_acc.append(float(np.mean(step_nnpu)))

        row = {
            "epoch": ep,
            "step": g_step,
            "lr": round(lr_cur, 8),
            "loss": round(float(np.mean(loss_acc)), 4),
            "r_pos": round(float(np.mean(rpos_acc)), 4),
            "r_neg": round(float(np.mean(rneg_acc)), 4),
            "r_nnpu": round(float(np.mean(rnnpu_acc)), 4),
            "sec": round(time.time() - ep_t0, 1),
        }
        if oracle is not None and not args.smoke:
            ev_cl = eval_studio_306b(ema, oracle["studio_clean"], oracle["yk"], oracle["keep"], device=device)
            ev_wp = eval_studio_306b(ema, oracle["studio_warp"], oracle["yk"], oracle["keep"], device=device)
            score = 0.50 * ev_cl["ap"] + 0.50 * ev_wp["ap"]
            row.update(clean=ev_cl, warp=ev_wp, gate_score=round(score, 4))
            print(
                f"[ep {ep:02d}/{n_epochs}] loss={row['loss']:.4f} (pos={row['r_pos']:.3f} neg={row['r_neg']:.4f}) "
                f"| 306B clean AP={ev_cl['ap']:.4f} bg={ev_cl['bg_med']:.3f} sh={ev_cl['sharp50_20']:.2f} "
                f"| warp AP={ev_wp['ap']:.4f} | score={score:.4f} ({row['sec']}s)",
                flush=True,
            )
            # Save every 200-step checkpoint + best_ema so we can pick the cleanest sharpness/recall Pareto point!
            save_sf({k: v.detach().cpu().contiguous() for k, v in ema.state_dict().items()}, str(args.out / f"ema_step{g_step:04d}.safetensors"))
            if score > best_score:
                best_score = score
                save_sf({k: v.detach().cpu().contiguous() for k, v in ema.state_dict().items()}, str(args.out / "best_ema.safetensors"))
        else:
            print(f"[ep {ep:02d}/{n_epochs}] SMOKE loss={row['loss']:.4f} ({row['sec']}s)", flush=True)
            save_sf({k: v.detach().cpu().contiguous() for k, v in ema.state_dict().items()}, str(args.out / "best_ema.safetensors"))

        history.append(row)
        (args.out / "history.json").write_text(json.dumps(history, indent=2))

    print(f"DONE v97_Studio_DecSharp in {time.time()-t0:.1f}s -> best_score={best_score:.4f} ({args.out})", flush=True)

    if args.hf_upload_repo and not args.smoke:
        from huggingface_hub import HfApi
        api = HfApi()
        api.upload_folder(folder_path=str(args.out), path_in_repo="runs/v97_studio_decsharp", repo_id=args.hf_upload_repo, repo_type="dataset")
        print(f"Uploaded v97_studio_decsharp -> {args.hf_upload_repo}", flush=True)


if __name__ == "__main__":
    main()
