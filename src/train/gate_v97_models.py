#!/usr/bin/env python3
"""Controlled 306B Oracle Gate for Track A v9.7 models vs stock v9.6 baselines.

Evaluates BOTH clean d=0 AND +-1.5 vx peel-warped 100%-unseen PHerc0306B Oracle for:
  - Stock Studio-CPT (CC BY-NC)
  - v9.7 Studio-DecSharp (decoder-only Brier-nnPU)
  - Stock ScribblePU (reader-pu-bhand + reader-pu-deconly-soup50, stretched)
  - v9.7 PU-Phase15 (14-scroll + PHerc0125 RAW->PAG1000 + PHerc1203 9.36->2.4um)
  - All 4 fused combinations of geom_stu2_pu (stu^0.80 * pu^0.60) and add_stu2_pu (0.55*stu^2 + 0.45*pu)!
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file as load_sf
from sklearn.metrics import average_precision_score, roc_auc_score

TRACKA = Path(os.environ.get("TRACKA_ROOT", str(Path(__file__).resolve().parent.parent)))
for p in (TRACKA, TRACKA / "src", TRACKA / "colab_bundle/src", TRACKA / "train"):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from seed_surface._hybrid_reader import Reader  # noqa: E402
from v97_common import load_306b_oracle  # noqa: E402


def _load_studio(weights_dir: Path, ckpt: Path, device: str) -> torch.nn.Module:
    arch_p = weights_dir / "studio_model.py"
    code = arch_p.read_bytes()
    spec = importlib.util.spec_from_file_location("studio_model", arch_p)
    mod = importlib.util.module_from_spec(spec)
    exec(compile(code, str(arch_p), "exec"), mod.__dict__)
    m = mod.DeepResidualUNet(deeper=False)
    m.load_state_dict(load_sf(str(ckpt), device="cpu"), strict=True)
    return m.to(device).eval()


def _load_reader(ckpt: Path, device: str) -> torch.nn.Module:
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = sd["model"] if isinstance(sd, dict) and "model" in sd else sd
    m = Reader().to(device)
    m.load_state_dict(sd, strict=True)
    return m.eval()


@torch.inference_mode()
def _predict_studio(net: torch.nn.Module, slab16: np.ndarray, device: str) -> np.ndarray:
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
    return out[:H, :W]


@torch.inference_mode()
def _predict_readers(nets: list[torch.nn.Module], slab17: np.ndarray, device: str, *, stretch_pu: bool) -> np.ndarray:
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
        acc = torch.zeros((len(sub), tile, tile), device=device, dtype=torch.float32)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            for net in nets:
                p0 = net(bx)[:, 0].float().sigmoid()
                p2 = net(bx.flip(3, 4))[:, 0].float().sigmoid().flip(1, 2)
                p = 0.5 * (p0 + p2)
                if stretch_pu:
                    p = torch.clamp((p - 0.24) / 0.61, 0.0, 1.0)
                acc += p
        acc /= float(len(nets))
        pc = acc[:, pad : pad + core, pad : pad + core].cpu().numpy()
        for idx, (y0, x0) in enumerate(sub):
            out[y0 : y0 + core, x0 : x0 + core] = pc[idx]
    return out[:H, :W]


def _score(pr2d: np.ndarray, yk: np.ndarray, keep: np.ndarray) -> dict:
    pr = pr2d.ravel()[keep]
    return {
        "ap": round(float(average_precision_score(yk, pr)), 4),
        "auc": round(float(roc_auc_score(yk, pr)), 4),
        "bg_med": round(float(np.median(pr[yk == 0])), 4),
        "sharp50_20": round(float((pr > 0.50).mean() / max(1e-6, (pr > 0.20).mean())), 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle-dir", type=Path, default=TRACKA / "oracle_306b")
    ap.add_argument("--weights-dir", type=Path, default=TRACKA / "weights")
    ap.add_argument("--v97-pu", type=Path, default=TRACKA / "outputs/v97_pu_phase15/best_ema.pth")
    ap.add_argument("--v97-studio", type=Path, default=TRACKA / "outputs/v97_studio_decsharp/best_ema.safetensors")
    ap.add_argument("--out", type=Path, default=TRACKA / "outputs/v97_gate_306b.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    oracle = load_306b_oracle(args.oracle_dir)
    yk, keep = oracle["yk"], oracle["keep"]
    t0 = time.time()

    preds = {"clean": {}, "warp": {}}

    # 1. Stock Studio-CPT
    m_stu0 = _load_studio(args.weights_dir, args.weights_dir / "studio-multiscroll-cpt-20261023-ema.safetensors", device)
    preds["clean"]["stu_stock"] = _predict_studio(m_stu0, oracle["studio_clean"], device)
    preds["warp"]["stu_stock"] = _predict_studio(m_stu0, oracle["studio_warp"], device)
    del m_stu0; torch.cuda.empty_cache()

    # 2. v9.7 Studio-DecSharp
    if args.v97_studio.exists():
        m_stu7 = _load_studio(args.weights_dir, args.v97_studio, device)
        preds["clean"]["stu_v97"] = _predict_studio(m_stu7, oracle["studio_clean"], device)
        preds["warp"]["stu_v97"] = _predict_studio(m_stu7, oracle["studio_warp"], device)
        del m_stu7; torch.cuda.empty_cache()

    # 3. Stock ScribblePU (bhand + soup50)
    m_pu0 = [_load_reader(args.weights_dir / "reader-pu-bhand.pth", device), _load_reader(args.weights_dir / "reader-pu-deconly-soup50.pth", device)]
    preds["clean"]["pu_stock"] = _predict_readers(m_pu0, oracle["reader_clean"], device, stretch_pu=True)
    preds["warp"]["pu_stock"] = _predict_readers(m_pu0, oracle["reader_warp"], device, stretch_pu=True)
    del m_pu0; torch.cuda.empty_cache()

    # 4. v9.7 PU-Phase15 (direct calibrated [0, 1], stretch_pu=False!)
    if args.v97_pu.exists():
        m_pu7 = [_load_reader(args.v97_pu, device)]
        preds["clean"]["pu_v97"] = _predict_readers(m_pu7, oracle["reader_clean"], device, stretch_pu=False)
        preds["warp"]["pu_v97"] = _predict_readers(m_pu7, oracle["reader_warp"], device, stretch_pu=False)
        del m_pu7; torch.cuda.empty_cache()

    # 5. Evaluate single models AND all fused geom_stu2_pu / add_stu2_pu pairs!
    report = {"elapsed_s": round(time.time() - t0, 1), "models": {}}
    stu_keys = [k for k in ("stu_stock", "stu_v97") if k in preds["clean"]]
    pu_keys = [k for k in ("pu_stock", "pu_v97") if k in preds["clean"]]

    for k in stu_keys + pu_keys:
        report["models"][k] = {
            "clean": _score(preds["clean"][k], yk, keep),
            "warp": _score(preds["warp"][k], yk, keep),
        }

    for sk in stu_keys:
        for pk in pu_keys:
            for fname, fn in [
                ("geom", lambda s, p: np.power(np.clip(s, 1e-4, 1.0), 0.80) * np.power(np.clip(p, 1e-4, 1.0), 0.60)),
                ("add", lambda s, p: np.clip(0.55 * (s * s) + 0.45 * p, 0.0, 1.0)),
            ]:
                tag = f"{fname}__{sk}__{pk}"
                report["models"][tag] = {
                    "clean": _score(fn(preds["clean"][sk], preds["clean"][pk]), yk, keep),
                    "warp": _score(fn(preds["warp"][sk], preds["warp"][pk]), yk, keep),
                }

    # Also test 50/50 PU blend (stock PU + v97 PU) fused with Studio!
    if "pu_v97" in preds["clean"]:
        for sp in ("clean", "warp"):
            preds[sp]["pu_mix"] = 0.5 * preds[sp]["pu_stock"] + 0.5 * preds[sp]["pu_v97"]
        for sk in stu_keys:
            tag = f"geom__{sk}__pu_mix"
            report["models"][tag] = {
                "clean": _score(np.power(np.clip(preds["clean"][sk], 1e-4, 1.0), 0.80) * np.power(np.clip(preds["clean"]["pu_mix"], 1e-4, 1.0), 0.60), yk, keep),
                "warp": _score(np.power(np.clip(preds["warp"][sk], 1e-4, 1.0), 0.80) * np.power(np.clip(preds["warp"]["pu_mix"], 1e-4, 1.0), 0.60), yk, keep),
            }

    print(f"\n{'MODEL':30s} | {'CLEAN AP':>8s} {'BG':>6s} {'SH':>5s} | {'WARP AP':>8s} {'BG':>6s} {'MEAN AP':>8s}", flush=True)
    for k, v in sorted(report["models"].items(), key=lambda kv: -(0.5 * kv[1]["clean"]["ap"] + 0.5 * kv[1]["warp"]["ap"])):
        c, w = v["clean"], v["warp"]
        print(f"{k:30s} | {c['ap']:8.4f} {c['bg_med']:6.3f} {c['sharp50_20']:5.2f} | {w['ap']:8.4f} {w['bg_med']:6.3f} {0.5*(c['ap']+w['ap']):8.4f}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"\nSaved gate report -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
