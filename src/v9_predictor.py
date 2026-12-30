#!/usr/bin/env python3
"""Production Track A v9 Single-Cube Predictor (f(uint8[256^3], umb_xy?) -> (prob_u8, sup_u8)).

Combines EVERY verified, gated v9 innovation:
  1. Optional Umbilicus inward radial orientation (explicitly permitted by prize rules!)
     with SnapNet v3 (100% unseen 306B polarity accuracy, 9.5 ms/cube) fallback when absent.
  2. Direct full-cube m7 FP16 inference (540 ms vs 810 ms slabbed on >=16 GiB GPUs, automatic fallback).
  3. Multi-frame curved-manifold atlas (K<=3 normal clusters, >42 deg squash eliminated).
  4. GPU residual_grow_fixed (5.7x faster, +3.6 sheets/cube) + Stack-Parallel Inhomogeneous Poisson
     Curvature Bridging (33.8x lower curved-hole MAE) + Fake-Cliff Elimination in geometry_v9.
  5. Cross-architecture sharp ink readout:
       - 'add_stu2_pu' (FROZEN DEFAULT): clamp(0.55 * v97_Studio_DecSharp² + 0.45 * stock_ScribblePU(bhand+soup50, d=0))
       - 'geom_stu2_pu'               : v97_Studio_DecSharp^0.80 * stock_ScribblePU^0.60
       - 'sharp_ens' / 'geom_ens' / 'pu_only' / 'studio' (ablation & diagnostic modes)
  6. Signed normal-distance competitive Voronoi splatting (v9_splat_v2, 4-corner cliff-guarded):
     merges same-layer duplicates by confidence and truncates strictly at midpoint to distinct wraps.

Strict compliance: ZERO cross-cube state, ZERO external meshes, ZERO quarantined weights.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(os.environ.get("TRACKA_ROOT", str(Path(__file__).resolve().parent.parent)))
TRACKA = Path(os.environ.get("TRACKA_ROOT", str(Path(__file__).resolve().parent.parent)))
for p in (TRACKA, TRACKA / "snapnet", TRACKA / "train", Path(__file__).resolve().parent, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from compliance import assert_weight_compliant  # noqa: E402
from peel_resunet3d import DynamicRectoAttn3D, make_dual_channel_input  # noqa: E402
from seed_surface import ct_geometry, ct_ink, four_ink  # noqa: E402
from seed_surface._hybrid_reader import Reader  # noqa: E402
from snapnet import SnapNet  # noqa: E402
from v9_autofocus import apply_bounded_snapnet_autofocus  # noqa: E402
from v9_core import extract_frames, geometry_v9, sample_ct_19  # noqa: E402
from v9_poisson_bridge import poisson_stack_bridge_and_cut  # noqa: E402
from v9_splat_v2 import read_studio_fixed_buckets, splat_signed_voronoi_v2  # noqa: E402
from v9_stack_grow import residual_grow_fast_guided  # noqa: E402


@torch.inference_mode()
def segment_m7_fast(ct: np.ndarray, m7: torch.nn.Module, direct: bool = True, tta2: bool = False) -> np.ndarray:
    """Fast direct FP16 m7 surface segmentation (540 ms on >=16 GiB GPU; slabbed fallback on smaller GPUs).
    When tta2=True, averages m7(vol) with 180-deg axial XY-flipped m7(vol.flip(Y, X)) inside the same crop!
    """
    if not direct:
        p0 = four_ink.segment(ct, m7, resident=True).astype(np.float32) / 255.0
        if not tta2:
            return np.uint8(p0 * 255.0 + 0.5)
        p2 = four_ink.segment(ct[:, ::-1, ::-1].copy(), m7, resident=True)[:, ::-1, ::-1].astype(np.float32) / 255.0
        return np.uint8(0.5 * (p0 + p2) * 255.0 + 0.5)
    x = torch.as_tensor(ct, dtype=torch.float32, device="cuda")[None, None]
    x = (x.clamp_(0.0, 212.0) - 87.54424285888672) / 47.74376678466797
    x = x.half().contiguous(memory_format=torch.channels_last_3d)
    logits = m7(x)
    p = (logits[0, 1].float() - logits[0, 0].float()).sigmoid()
    if tta2:
        xf = x.flip(3, 4).contiguous(memory_format=torch.channels_last_3d)
        lf = m7(xf)
        pf = (lf[0, 1].float() - lf[0, 0].float()).sigmoid().flip(1, 2)
        p = 0.5 * (p + pf)
    p_np = p.cpu().numpy()
    if not np.isfinite(p_np).all():
        raise RuntimeError("Nonfinite m7 surface prediction")
    return np.uint8(p_np * 255.0 + 0.5)


@torch.inference_mode()
def read_hybrid_whole_sheet(
    net: torch.nn.Module | list[torch.nn.Module],
    st17: torch.Tensor,     # (N, 17, 320, 320) uint8/float32 on GPU
    in_cube: torch.Tensor,  # (N, 320, 320) bool
    valid_2d: torch.Tensor, # (N, 320, 320) bool
    *,
    batch: int = 8,
    tta2: bool = True,
    stretch_pu: bool = False,
    return_scored_mask: bool = False,
    return_depth: bool = False,
):
    """Run one or more Local3DStem2DUNet models on full 320x320 sheets sharing ONE normalization pass!
    When return_depth=True, also extracts expected recto offset d_hat from Reader's built-in 3D stem attention!
    """
    nets = net if isinstance(net, (list, tuple)) else [net]
    N, D, S, _ = st17.shape
    out = torch.zeros((N, S, S), device=st17.device, dtype=torch.float32)
    out_d = torch.zeros((N, S, S), device=st17.device, dtype=torch.float32) if return_depth else None
    scored = torch.zeros((N, S, S), device=st17.device, dtype=torch.bool)
    counts = valid_2d.sum(dim=(1, 2)).cpu().tolist()
    active = [i for i, c in enumerate(counts) if c >= 128]
    if not active:
        if return_depth:
            return (out, scored, out_d) if return_scored_mask else (out, out_d)
        return (out, scored) if return_scored_mask else out

    norm_list = []
    for s_i in active:
        # Opus fix: compute MAD stats strictly over grown valid sheet pixels (not empty non-sheet CT!),
        # falling back to in_cube only if valid_2d has <128 pixels.
        m_stats = valid_2d[s_i]
        v = st17[s_i, :, ::2, ::2][:, m_stats[::2, ::2]].float()
        if v.numel() < 64:
            m_stats = in_cube[s_i]
            v = st17[s_i, :, ::2, ::2][:, m_stats[::2, ::2]].float()
        if v.numel() > 64:
            med = v.median()
            mad = (v - med).abs().median().clamp_min(4.0)
            sn = ((st17[s_i].float() - med) / (1.4826 * mad)).clamp(-4.0, 4.0)
        else:
            sn = torch.zeros_like(st17[s_i], dtype=torch.float32)
        sn = torch.where(in_cube[s_i][None], sn, torch.zeros_like(sn))
        norm_list.append(sn)

    coords_5d = (torch.arange(17, device=st17.device, dtype=torch.float32) - 8.0).view(1, 1, 17, 1, 1) if return_depth else None
    for b0 in range(0, len(active), batch):
        sub_idx = active[b0 : b0 + batch]
        sub_t = norm_list[b0 : b0 + batch]
        if len(sub_t) < batch and hasattr(nets[0], "_orig_mod"):
            sub_t = sub_t + [sub_t[0]] * (batch - len(sub_t))
        bx = torch.stack(sub_t, dim=0)[:, None]
        bx_flip = bx.flip(3, 4) if tta2 else None
        p_acc = torch.zeros((len(sub_t), S, S), device=st17.device, dtype=torch.float32)
        d_acc = torch.zeros((len(sub_t), S, S), device=st17.device, dtype=torch.float32) if return_depth else None
        with torch.autocast("cuda", dtype=torch.float16, enabled=st17.is_cuda):
            for mdl in nets:
                if return_depth:
                    raw_m = getattr(mdl, "_orig_mod", mdl)
                    feat = raw_m.depth_fusion.features(bx)
                    w0 = raw_m.depth_fusion.attention_logits(feat).float().softmax(dim=2)
                    dh = (w0 * coords_5d).sum(dim=2)[:, 0]
                    p = mdl(bx)[:, 0].float().sigmoid()
                    if tta2:
                        feat2 = raw_m.depth_fusion.features(bx_flip)
                        w2 = raw_m.depth_fusion.attention_logits(feat2).float().softmax(dim=2)
                        dh2 = (w2 * coords_5d).sum(dim=2)[:, 0].flip(1, 2)
                        dh = 0.5 * (dh + dh2)
                        p = 0.5 * (p + mdl(bx_flip)[:, 0].float().sigmoid().flip(1, 2))
                    d_acc += dh
                else:
                    p = mdl(bx)[:, 0].float().sigmoid()
                    if tta2:
                        p2 = mdl(bx_flip)[:, 0].float().sigmoid().flip(1, 2)
                        p = 0.5 * (p + p2)
                if stretch_pu:
                    p = torch.clamp((p - 0.24) / 0.61, 0.0, 1.0)
                p_acc += p
        p_acc /= float(len(nets))
        if return_depth:
            d_acc /= float(len(nets))
        for ti, s_i in enumerate(sub_idx):
            out[s_i] = p_acc[ti]
            if return_depth:
                out_d[s_i] = d_acc[ti]
            scored[s_i] = True
    if return_depth:
        return (out, scored & valid_2d, out_d) if return_scored_mask else (out, out_d)
    if return_scored_mask:
        return out, scored & valid_2d
    return out


@torch.inference_mode()
def read_peel3d_whole_sheet(
    net: torch.nn.Module,
    st16: torch.Tensor,     # (N, 16, S, S) uint8/float32 on GPU (canonical d=-8..+7 -> st19[:, 1:17])
    valid_2d: torch.Tensor, # (N, S, S) bool
    *,
    batch: int = 8,
    tta2: bool = True,
    return_depth: bool = False,
):
    """Run compiled DynamicRectoAttn3D on full 320x320 sheets (~1.1-1.6s/cube, 5.6x faster than Studio!)."""
    N, D, S, _ = st16.shape
    out = torch.zeros((N, S, S), device=st16.device, dtype=torch.float32)
    out_d = torch.zeros((N, S, S), device=st16.device, dtype=torch.float32) if return_depth else None
    scored = torch.zeros((N, S, S), device=st16.device, dtype=torch.bool)
    counts = valid_2d.sum(dim=(1, 2)).cpu().tolist()
    active = [i for i, c in enumerate(counts) if c >= 128]
    if not active:
        return (out, scored & valid_2d, out_d) if return_depth else (out, scored & valid_2d)

    for b0 in range(0, len(active), batch):
        sub_idx = active[b0 : b0 + batch]
        sub_raw = st16[sub_idx]
        if len(sub_idx) < batch:
            sub_raw = torch.cat([sub_raw, sub_raw[: batch - len(sub_idx)]], dim=0)
        bx = make_dual_channel_input(sub_raw).to(dtype=torch.half, memory_format=torch.channels_last_3d)
        with torch.autocast("cuda", dtype=torch.float16, enabled=st16.is_cuda):
            if return_depth:
                l0, _, d0 = net(bx, return_depth=True)
                p = l0[:, 0].float().sigmoid()
                dh = d0[:, 0].float()
                if tta2:
                    l2, _, d2 = net(bx.flip(3, 4), return_depth=True)
                    p = 0.5 * (p + l2[:, 0].float().sigmoid().flip(1, 2))
                    dh = 0.5 * (dh + d2[:, 0].float().flip(1, 2))
            else:
                p = net(bx)[:, 0].float().sigmoid()
                if tta2:
                    p = 0.5 * (p + net(bx.flip(3, 4))[:, 0].float().sigmoid().flip(1, 2))
        for ti, s_i in enumerate(sub_idx):
            out[s_i] = p[ti]
            if return_depth:
                out_d[s_i] = dh[ti]
            scored[s_i] = True
    if return_depth:
        return out, scored & valid_2d, out_d
    return out, scored & valid_2d


def _load_reader(path: Path, device: str, compile_it: bool = False) -> torch.nn.Module:
    assert_weight_compliant(path)
    sd = torch.load(path, map_location="cpu", weights_only=False)
    sd = sd["model"] if isinstance(sd, dict) and "model" in sd else sd
    m = Reader().to(device)
    m.load_state_dict(sd, strict=True)
    m.eval()
    if compile_it:
        m = torch.compile(m, mode="default")
    return m


class V9CubePredictor:
    """Frozen, self-contained single-cube 3D ink predictor."""

    def __init__(
        self,
        *,
        weights_dir: Path = TRACKA / "weights",
        studio_ckpt: Path | None = None,
        pu_ckpt: Path | None = None,
        distill_ckpt: Path | None = None,
        peel3d_ckpt: Path | None = None,
        snapnet_ckpt: Path | str | None = "auto",
        mode: str = "add_stu2_pu",  # 'add_stu2_pu' (frozen default), 'geom_stu2_pu', 'sharp_ens', 'geom_ens', 'pu_only', 'studio', ...
        w_studio: float = 0.55,
        w_pu: float = 0.45,
        max_frames: int = 3,
        relief_keep: float = 0.30,
        flat_radius: float = 0.95,
        max_radius: float = 2.25,
        edge_ramp: float = 0.55,
        mid_frac: float = 0.46,
        m7_tta2: bool = True,
        tta2_studio: bool = False,
        tta2_reader: bool = True,
        autofocus: str = "off",  # 'off', 'weak', 'damped' (gated OFF on 306B+0841)
        relock_depth: bool = False,  # Opus Depth Re-Lock from DynamicRectoAttn3D d_hat!
        studio_slice: tuple[int, int] = (1, 17),  # d=-8..+7 optimal on canonical 306B Oracle (0.8642 vs 0.8633)
        pu_slice: tuple[int, int] = (1, 18),      # d=-8..+8 (d=0 centered! Opus strip.png proved d=-1 drops T/Lambda bars on 0257)
        studio_weights_name: str = "v97_studio_decsharp.safetensors",
        stretch_pu: bool | None = None,
        d_shift_reader: int = 0,
        d_shift_splat: float = 0.0,
        compile_models: bool = False,
        direct_m7: bool | None = None,
        cudnn_benchmark: bool = False,
        device: str = "cuda",
    ):
        if device != "cuda":
            raise ValueError(f"Track A v9 inference requires CUDA (got device={device!r}; m7 segmentation uses GPU tensors).")
        self.mode = mode
        self.w_studio = w_studio
        self.w_pu = w_pu
        self.max_frames = max_frames
        self.relief_keep = relief_keep
        self.flat_radius = flat_radius
        self.max_radius = max_radius
        self.edge_ramp = edge_ramp
        self.mid_frac = mid_frac
        self.m7_tta2 = m7_tta2
        self.tta2_studio = tta2_studio
        self.tta2_reader = tta2_reader
        self.autofocus = autofocus
        self.relock_depth = relock_depth
        self.studio_slice = studio_slice
        self.pu_slice = pu_slice
        self.pu_ckpt = Path(pu_ckpt) if pu_ckpt is not None else None
        self.stretch_pu = (self.pu_ckpt is None) if stretch_pu is None else bool(stretch_pu)
        self.d_shift_reader = int(d_shift_reader)
        self.d_shift_splat = float(d_shift_splat)
        self.compile_models = bool(compile_models)
        self.cudnn_benchmark = bool(cudnn_benchmark)
        self.device = device

        torch.backends.cudnn.benchmark = self.cudnn_benchmark
        if direct_m7 is None:
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1 << 30) if torch.cuda.is_available() else 0.0
            direct_m7 = vram_gb >= 15.0
        self.direct_m7 = bool(direct_m7)

        assert_weight_compliant(weights_dir / "checkpoint_best.pth")
        self.m7 = ct_ink._surface_net(str(weights_dir), device)

        self.studio = None
        self.studio_path: Path | None = None
        if mode in ("studio", "ensemble", "sharp_ens", "geom_ens", "geom_stu2_pu", "add_stu2_pu", "peel3d_ens", "tri_sharp", "tri_geom"):
            sw_path = Path(studio_ckpt) if studio_ckpt is not None else (weights_dir / studio_weights_name)
            assert_weight_compliant(sw_path)
            self.studio_path = sw_path
            if studio_ckpt is None and sw_path.name == ct_ink.STUDIO_NAME and (weights_dir / ct_ink.STUDIO_NAME).exists():
                st = ct_ink._studio(str(weights_dir), device)
            else:
                import hashlib as _hl
                import importlib.util as _iu
                arch_src = weights_dir / "studio_model.py"
                if not arch_src.exists():
                    arch_src = Path(__file__).resolve().parent / "studio_model.py"
                code = arch_src.read_bytes()
                if _hl.sha256(code).hexdigest() != ct_ink.STUDIO_ARCH_SHA:
                    raise ValueError("Unexpected Studio architecture digest")
                spec = _iu.spec_from_file_location("studio_model", arch_src)
                mod = _iu.module_from_spec(spec)
                exec(compile(code, str(arch_src), "exec"), mod.__dict__)
                st = mod.DeepResidualUNet(deeper=False)
                if sw_path.suffix == ".safetensors":
                    from safetensors.torch import load_file as load_sf
                    sd = load_sf(str(sw_path), device="cpu")
                else:
                    sd = torch.load(sw_path, map_location="cpu", weights_only=False)
                    sd = sd["model"] if isinstance(sd, dict) and "model" in sd else sd
                st.load_state_dict(sd, strict=True)
                st = st.eval().to(device=device, memory_format=torch.channels_last_3d if compile_models else torch.contiguous_format)
            st = st.float().eval()
            if not compile_models:
                st = st.to(memory_format=torch.contiguous_format)
            if compile_models:
                st = torch.compile(st, mode="default")
            self.studio = st

        self.pu_bhand = None
        self.pu_soup = None
        self.pu_nets: list[torch.nn.Module] = []
        if mode in ("sharp_ens", "geom_ens", "geom_stu2_pu", "add_stu2_pu", "pu_only", "pu_v4_fast", "peel3d_pu", "peel3d_ens", "fast_pu", "tri_sharp", "tri_geom"):
            if self.pu_ckpt is not None:
                self.pu_bhand = _load_reader(self.pu_ckpt, device, compile_it=compile_models)
                self.pu_soup = None
                self.pu_nets = [self.pu_bhand]
            else:
                self.pu_bhand = _load_reader(weights_dir / "reader-pu-bhand.pth", device, compile_it=compile_models)
                self.pu_soup = _load_reader(weights_dir / "reader-pu-deconly-soup50.pth", device, compile_it=compile_models)
                self.pu_nets = [self.pu_bhand, self.pu_soup]

        self.peel3d = None
        if mode in ("peel3d", "peel3d_pu", "peel3d_ens"):
            p_peel = Path(peel3d_ckpt) if peel3d_ckpt is not None else (TRACKA / "train/runs/v9_peel3d_super/best_ema.pth")
            assert_weight_compliant(p_peel)
            sd = torch.load(p_peel, map_location="cpu", weights_only=False)
            sd = sd["model"] if isinstance(sd, dict) and "model" in sd else sd
            pm = DynamicRectoAttn3D().to(device)
            pm.load_state_dict(sd, strict=True)
            pm = pm.half().eval()
            if compile_models:
                pm = torch.compile(pm, mode="default")
            self.peel3d = pm

        self.v4 = None
        if mode == "pu_v4_fast":
            self.v4 = _load_reader(weights_dir / "reader-v4.pth", device, compile_it=compile_models)

        self.distill = None
        if mode in ("fast", "ensemble", "fast_pu", "tri_sharp", "tri_geom"):
            p_d = distill_ckpt or (TRACKA / "train/runs/v9_distill_bhand/best_ema.pth")
            if isinstance(p_d, (list, tuple)):
                self.distill = [_load_reader(Path(x), device, compile_it=compile_models) for x in p_d]
            else:
                self.distill = _load_reader(Path(p_d), device, compile_it=compile_models)

        self.snapnet = None
        self.snapnet_ckpt = None
        if snapnet_ckpt == "auto":
            cand1 = weights_dir / "snapnet_v3_best.pth"
            cand2 = TRACKA / "snapnet/runs/v3_unclamped/snapnet_best.pth"
            snap_p = cand1 if cand1.exists() else cand2
            if not snap_p.exists():
                raise FileNotFoundError(f"Default snapnet_v3_best.pth not found at {cand1} or {cand2}")
            snapnet_ckpt = snap_p
        if snapnet_ckpt is not None:
            if not Path(snapnet_ckpt).exists():
                raise FileNotFoundError(f"Explicitly configured snapnet_ckpt not found: {snapnet_ckpt}")
            assert_weight_compliant(snapnet_ckpt)
            self.snapnet_ckpt = Path(snapnet_ckpt)
            sd = torch.load(snapnet_ckpt, map_location="cpu", weights_only=False)
            sd = sd["model"] if isinstance(sd, dict) and "model" in sd else sd
            self.snapnet = SnapNet(in_ch=2, depth=17, max_shift=3.5, smooth_sigma_cells=2.0).to(device)
            self.snapnet.load_state_dict(sd, strict=True)
            self.snapnet.eval()

        print(
            f"[v9] initialized mode={mode} studio={self.studio_path.name if self.studio_path else 'none'} "
            f"direct_m7={self.direct_m7} tta2_studio={self.tta2_studio} compile={compile_models} "
            f"cudnn_bench={self.cudnn_benchmark} flat={flat_radius} max_r={max_radius}",
            file=sys.stderr,
            flush=True,
        )

    @torch.inference_mode()
    def _check_polarity_snapnet(
        self,
        st_in: torch.Tensor,
        valid_2d: torch.Tensor,
        m7_17: torch.Tensor | None = None,
        ic_2d: torch.Tensor | None = None,
        return_reason: bool = False,
    ):
        """Return True if frame has canonical polarity (-d=papyrus, +d=air), False if inverted.

        Robust v9.7b Polarity Consensus (verified against umbilicus ground truth on 0211 & 0125):
          1. Geometric consensus first (fast ~10 ms): valid-pixel multi-sheet 1D CT depth asymmetry
             + paired opposite-orientation real-m7 SnapNet (sn_diff). Whenever SnapNet is confident
             (|sn_diff| >= 2.0), trust (0.25 * ct_diff + sn_diff >= 0.0) directly — preventing
             reversed delamination/air-gap false positives from overriding canonical geometry.
          2. Dual-side ink tiebreaker ONLY when SnapNet is genuinely uncertain (|sn_diff| < 2.0 or
             unavailable): compare chirality-preserving FWD vs REV geometric-mean ink energy
             (ps^0.80 * pp^0.60) on top-6 sheets and require max(m_f, m_r) >= 0.0010 with >= 2.0x
             asymmetry to override geometric fallback.
        """
        def _ret(ok: bool, reason: str):
            return (ok, reason) if return_reason else ok

        if len(st_in) == 0:
            return _ret(True, "empty")

        is19 = st_in.shape[1] == 19
        st17 = st_in[:, 1:18] if is19 else st_in

        # 1. Valid-pixel multi-sheet 1D CT depth asymmetry + paired real-m7 SnapNet
        w_all = valid_2d.float()
        n_v = float(w_all.sum().clamp_min(1.0).cpu())
        lo_m = float((st17[:, 2:7].float().mean(dim=1) * w_all).sum().cpu()) / n_v
        hi_m = float((st17[:, 10:15].float().mean(dim=1) * w_all).sum().cpu()) / n_v
        ct_diff = lo_m - hi_m  # >0 canonical (-d dense papyrus, +d air)

        sn_diff = None
        if self.snapnet is not None:
            covs = valid_2d.float().mean(dim=(1, 2))
            big = torch.nonzero(covs >= 0.08, as_tuple=False).squeeze(-1)
            if len(big) > 0:
                k = min(6, len(big))
                top_local = torch.topk(covs[big], k=k).indices
                idx = big[top_local]
                sub = F.avg_pool2d(st17[idx].float().reshape(-1, 1, 320, 320), kernel_size=4, stride=4).reshape(k, 17, 80, 80)
                sub_m = F.avg_pool2d(valid_2d[idx].float()[:, None], kernel_size=4, stride=4)[:, 0] > 0.25
                ct_n = torch.zeros_like(sub)
                for bi in range(k):
                    m = sub_m[bi]
                    v = sub[bi][:, m] if int(m.sum()) >= 32 else sub[bi].reshape(-1)
                    med = v.median()
                    mad = (v - med).abs().median().clamp_min(4.0)
                    normed = ((sub[bi] - med) / (1.4826 * mad)).clamp(-4.0, 4.0)
                    ct_n[bi] = torch.where(m[None], normed, torch.zeros_like(normed))
                if m7_17 is not None:
                    sub_m7 = F.avg_pool2d(m7_17[idx].float().reshape(-1, 1, 320, 320), kernel_size=4, stride=4).reshape(k, 17, 80, 80)
                    sub_m7 = torch.where(sub_m[:, None], sub_m7 / 255.0, torch.zeros_like(sub_m7))
                else:
                    sub_m7 = torch.zeros_like(ct_n)
                xf = torch.stack([ct_n, sub_m7], dim=1)
                xr = xf.flip(2, 3)  # chirality-preserving paired depth+H reversal!
                dev_type = "cuda" if xf.is_cuda else "cpu"
                with torch.autocast(dev_type, dtype=torch.float16, enabled=xf.is_cuda):
                    lf = self.snapnet(xf)["polarity"][:, 0].float()
                    lr = self.snapnet(xr)["polarity"][:, 0].float().flip(1)
                wm = sub_m.float()
                sn_diff = float(((lf - lr) * wm).sum().cpu() / wm.sum().clamp_min(1.0).cpu())

        if sn_diff is not None and abs(sn_diff) >= 2.0:
            ok = (0.25 * ct_diff + sn_diff) >= 0.0
            return _ret(ok, "geom_fwd" if ok else "geom_rev")

        # 2. Uncertain SnapNet (|sn_diff| < 2.0): dual-side ink-asymmetry tiebreaker on top-6 sheets
        has_stu = self.studio is not None
        tie_pu = self.pu_bhand if self.pu_bhand is not None else (
            self.distill[0] if isinstance(self.distill, (list, tuple)) else self.distill
        )
        if (has_stu or tie_pu is not None) and ic_2d is not None:
            covs = valid_2d.float().mean(dim=(1, 2))
            big_ink = torch.nonzero(covs >= 0.04, as_tuple=False).squeeze(-1)
            if len(big_ink) > 0:
                k_t = min(6, len(big_ink))
                idx_t = big_ink[torch.topk(covs[big_ink], k=k_t).indices]
            else:
                k_t = min(4, len(st_in))
                idx_t = torch.topk(covs, k=k_t).indices

            st_sub = st_in[idx_t]
            st_sub_r = st_sub.flip(1, 2)  # chirality-preserving depth + H reversal (det = +1)
            ic_sub = ic_2d[idx_t]
            ic_sub_r = ic_sub.flip(1)
            vl_sub = valid_2d[idx_t]
            vl_sub_r = vl_sub.flip(1)

            if has_stu:
                s0, s1 = self.studio_slice if is19 else (0, 16)
                ps_f = read_studio_fixed_buckets(self.studio, st_sub[:, s0:s1], vl_sub, tta2=False)
                ps_r = read_studio_fixed_buckets(self.studio, st_sub_r[:, s0:s1], vl_sub_r, tta2=False)
            else:
                ps_f = ps_r = None

            if tie_pu is not None:
                p0, p1 = self.pu_slice if is19 else (0, 17)
                stretch_it = (self.pu_bhand is not None) and bool(getattr(self, "stretch_pu", True))
                pp_f = read_hybrid_whole_sheet(tie_pu, st_sub[:, p0:p1], ic_sub, vl_sub, batch=6, tta2=False, stretch_pu=stretch_it)
                pp_r = read_hybrid_whole_sheet(tie_pu, st_sub_r[:, p0:p1], ic_sub_r, vl_sub_r, batch=6, tta2=False, stretch_pu=stretch_it)
            else:
                pp_f = pp_r = None

            if ps_f is not None and pp_f is not None:
                e_f = torch.pow(ps_f.clamp_min(1e-4), 0.80) * torch.pow(pp_f.clamp_min(1e-4), 0.60)
                e_r = torch.pow(ps_r.clamp_min(1e-4), 0.80) * torch.pow(pp_r.clamp_min(1e-4), 0.60)
            elif ps_f is not None:
                e_f, e_r = ps_f * ps_f, ps_r * ps_r
            else:
                e_f, e_r = pp_f, pp_r

            wf = vl_sub.float()
            wr = vl_sub_r.float()
            nv_f = float(wf.sum().clamp_min(1.0).cpu())
            nv_r = float(wr.sum().clamp_min(1.0).cpu())
            m_f = float(((e_f * e_f) * wf).sum().cpu()) / nv_f
            m_r = float(((e_r * e_r) * wr).sum().cpu()) / nv_r
            if max(m_f, m_r) >= 0.0010:
                if m_f >= 2.0 * max(m_r, 1e-6):
                    return _ret(True, "ink_fwd")
                if m_r >= 2.0 * max(m_f, 1e-6):
                    return _ret(False, "ink_rev")

        if sn_diff is not None:
            ok = (0.25 * ct_diff + sn_diff) >= 0.0
            return _ret(ok, "geom_fwd" if ok else "geom_rev")
        ok = ct_diff >= 0.0
        return _ret(ok, "ct_fwd" if ok else "ct_rev")

    @torch.inference_mode()
    def predict_multi(
        self,
        ct: np.ndarray,
        umbilicus_xy: tuple[float, float] | None = None,
        return_both_sharp: bool = False,
    ):
        """Predict 3D ink for one 256^3 cube. If return_both_sharp=True (with mode='sharp_ens'),
        returns dict {'arith': (p8, s8), 'geom': (p8, s8)} sharing all geometry & reader compute!
        """
        surf_u8 = segment_m7_fast(ct, self.m7, direct=self.direct_m7, tta2=self.m7_tta2)
        p = surf_u8.astype(np.float32) / 255.0
        if int((p > 0.6).sum()) < 100:
            return None

        frames = extract_frames(ct, p, max_frames=self.max_frames, min_residual_frac=0.14, umbilicus_xy=umbilicus_xy)
        if not frames:
            return None

        # Stage 1: Build per-frame geometry & pool all frames' sheets into ONE batched reader call (Opus speedup!)
        frame_geom = []
        st19_all, ic_all, val_all, int_all = [], [], [], []
        counts_per_frame = []
        for fi, (bf, pf_gated) in enumerate(frames):
            umb_confident = False
            if umbilicus_xy is not None:
                dx_u = umbilicus_xy[0] - 128.0
                dy_u = umbilicus_xy[1] - 128.0
                r_u = (dx_u * dx_u + dy_u * dy_u) ** 0.5
                if r_u > 200.0:
                    dot_u = bf[2, 0] * (dx_u / r_u) + bf[2, 1] * (dy_u / r_u)
                    if abs(dot_u) > 0.25:
                        umb_confident = True
                        if dot_u > 0.25:
                            bf = bf.copy()
                            bf[2] = -bf[2]
                            bf[1] = -bf[1]

            # Opus Speedup #1: gate frame 0 too whenever multi-frame angular gating is active (pf_gated is not None)!
            pf_use = p if pf_gated is None else pf_gated
            proff = ct_geometry.profiles(pf_use, bf, pitch=4, half=40, dev=self.device)
            rgf = residual_grow_fast_guided(proff, max_sheets=84 if fi == 0 else 40, min_new_cells=32, thresh=0.13, use_stack_guidance=True)
            if rgf is None:
                continue
            hf, vf = poisson_stack_bridge_and_cut(rgf[0], rgf[1])
            ptsf, nnf, conff, depf, ctf, ctxf = geometry_v9(
                bf, hf, vf, self.device, cube_side=256, sheet_size=320, pitch=4, relief_keep=self.relief_keep, return_ctx=True
            )
            st19f = sample_ct_19(ct, ptsf, nnf)
            # Astra + Opus Context Fix: restrict CT strictly to in-cube bounded tangent context around real sheet!
            # Eliminates 54k-pixel unrelated depth=0 wrap contamination from Reader, Studio, and SnapNet!
            icf = (
                ctxf
                & (ptsf[..., 0] >= 2) & (ptsf[..., 0] <= 253)
                & (ptsf[..., 1] >= 2) & (ptsf[..., 1] <= 253)
                & (ptsf[..., 2] >= 2) & (ptsf[..., 2] <= 253)
            )
            st19f = torch.where(icf[:, None], st19f, torch.zeros_like(st19f))
            valf = icf & (conff > 0.06)
            flipped_pol = False
            if not umb_confident:
                m7_19f = sample_ct_19(surf_u8, ptsf, nnf)
                m7_19f = torch.where(icf[:, None], m7_19f, torch.zeros_like(m7_19f))
                if not self._check_polarity_snapnet(st19f, valf, m7_17=m7_19f[:, 1:18], ic_2d=icf):
                    st19f = st19f.flip(1)
                    flipped_pol = True
                del m7_19f

            # Optional Astra Breakthrough #1: Bounded SnapNet Crop-Local Recto Autofocus (~9.5 ms/cube!)
            if self.autofocus != "off" and self.snapnet is not None:
                s_gain = 0.0 if self.autofocus == "weak" else 0.35
                st19f, ptsf, depf, _ = apply_bounded_snapnet_autofocus(
                    self.snapnet, ct, st19f, ptsf, nnf, conff, depf, ctf, icf,
                    max_shift_vx=2.0, strong_gain=s_gain, weak_gain=0.80, flipped_polarity=flipped_pol,
                )
                icf = (
                    ctxf
                    & (ptsf[..., 0] >= 2) & (ptsf[..., 0] <= 253)
                    & (ptsf[..., 1] >= 2) & (ptsf[..., 1] <= 253)
                    & (ptsf[..., 2] >= 2) & (ptsf[..., 2] <= 253)
                )
                st19f = torch.where(icf[:, None], st19f, torch.zeros_like(st19f))
                valf = icf & (conff > 0.06)
            intf = (
                (ptsf[..., 0] >= 14) & (ptsf[..., 0] <= 241)
                & (ptsf[..., 1] >= 14) & (ptsf[..., 1] <= 241)
                & (ptsf[..., 2] >= 14) & (ptsf[..., 2] <= 241)
            )
            frame_geom.append((bf, depf, ctf, conff, flipped_pol))
            if flipped_pol:
                # Preserve right-handed 3D chirality (det=+1, zero letter mirroring!) when SnapNet flips depth:
                # flip H alongside depth before reading, then unflip predicted maps back into (H, W) before splatting.
                st19_all.append(st19f.flip(2))
                ic_all.append(icf.flip(1))
                val_all.append(valf.flip(1))
                int_all.append(intf.flip(1))
            else:
                st19_all.append(st19f)
                ic_all.append(icf)
                val_all.append(valf)
                int_all.append(intf)
            counts_per_frame.append(len(st19f))
            del ptsf, nnf

        if not frame_geom:
            return None

        # Stage 2: Pool sheets across all frames into ONE batched inference pass (eliminates half-full batches!)
        st19_cat = torch.cat(st19_all, dim=0)
        ic_cat = torch.cat(ic_all, dim=0)
        val_cat = torch.cat(val_all, dim=0)
        int_cat = torch.cat(int_all, dim=0)
        del st19_all, ic_all, val_all, int_all

        s0_st, s1_st = self.studio_slice[0] + self.d_shift_reader, self.studio_slice[1] + self.d_shift_reader
        p0_pu, p1_pu = self.pu_slice[0] + self.d_shift_reader, self.pu_slice[1] + self.d_shift_reader
        if s0_st < 0 or s1_st > st19_cat.shape[1] or p0_pu < 0 or p1_pu > st19_cat.shape[1]:
            raise ValueError(f"d_shift_reader={self.d_shift_reader} out of bounds for depth {st19_cat.shape[1]}")
        pr_geom_cat = None
        d_hat_cat = None
        if self.mode == "fast":
            if self.relock_depth:
                pr_cat, sc_cat, d_hat_cat = read_hybrid_whole_sheet(self.distill, st19_cat[:, 1:18], ic_cat, val_cat & int_cat, tta2=self.tta2_reader, return_scored_mask=True, return_depth=True)
            else:
                pr_cat, sc_cat = read_hybrid_whole_sheet(self.distill, st19_cat[:, 1:18], ic_cat, val_cat & int_cat, tta2=self.tta2_reader, return_scored_mask=True)
        elif self.mode == "pu_only":
            pr_cat, sc_cat = read_hybrid_whole_sheet(self.pu_nets, st19_cat[:, p0_pu:p1_pu], ic_cat, val_cat & int_cat, tta2=self.tta2_reader, stretch_pu=self.stretch_pu, return_scored_mask=True)
        elif self.mode == "fast_pu":
            if self.relock_depth:
                p_dis, sc_d, d_hat_cat = read_hybrid_whole_sheet(self.distill, st19_cat[:, 1:18], ic_cat, val_cat & int_cat, tta2=self.tta2_reader, return_scored_mask=True, return_depth=True)
            else:
                p_dis, sc_d = read_hybrid_whole_sheet(self.distill, st19_cat[:, 1:18], ic_cat, val_cat & int_cat, tta2=self.tta2_reader, return_scored_mask=True)
            p_pu, sc_p = read_hybrid_whole_sheet(self.pu_nets, st19_cat[:, p0_pu:p1_pu], ic_cat, val_cat & int_cat, tta2=self.tta2_reader, stretch_pu=self.stretch_pu, return_scored_mask=True)
            pr_cat = 0.65 * p_dis + 0.35 * p_pu
            sc_cat = sc_d & sc_p
        elif self.mode == "peel3d":
            if self.relock_depth:
                pr_cat, sc_cat, d_hat_cat = read_peel3d_whole_sheet(self.peel3d, st19_cat[:, 1:17], val_cat & int_cat, tta2=self.tta2_reader, return_depth=True)
            else:
                pr_cat, sc_cat = read_peel3d_whole_sheet(self.peel3d, st19_cat[:, 1:17], val_cat & int_cat, tta2=self.tta2_reader, return_depth=False)
        elif self.mode == "peel3d_pu":
            if self.relock_depth:
                p_peel, sc_pl, d_hat_cat = read_peel3d_whole_sheet(self.peel3d, st19_cat[:, 1:17], val_cat & int_cat, tta2=self.tta2_reader, return_depth=True)
            else:
                p_peel, sc_pl = read_peel3d_whole_sheet(self.peel3d, st19_cat[:, 1:17], val_cat & int_cat, tta2=self.tta2_reader, return_depth=False)
            p_pu, sc_p = read_hybrid_whole_sheet(self.pu_nets, st19_cat[:, p0_pu:p1_pu], ic_cat, val_cat & int_cat, tta2=self.tta2_reader, stretch_pu=self.stretch_pu, return_scored_mask=True)
            pr_cat = 0.55 * p_peel + 0.45 * p_pu
            sc_cat = sc_pl & sc_p
        elif self.mode == "peel3d_ens":
            if self.relock_depth:
                p_peel, sc_pl, d_hat_cat = read_peel3d_whole_sheet(self.peel3d, st19_cat[:, 1:17], val_cat & int_cat, tta2=self.tta2_reader, return_depth=True)
            else:
                p_peel, sc_pl = read_peel3d_whole_sheet(self.peel3d, st19_cat[:, 1:17], val_cat & int_cat, tta2=self.tta2_reader, return_depth=False)
            p_stu, sc_s = read_studio_fixed_buckets(self.studio, st19_cat[:, s0_st:s1_st], val_cat, crop_mask=int_cat, tta2=self.tta2_studio, return_scored_mask=True)
            p_pu, sc_p = read_hybrid_whole_sheet(self.pu_nets, st19_cat[:, p0_pu:p1_pu], ic_cat, val_cat & int_cat, tta2=self.tta2_reader, stretch_pu=self.stretch_pu, return_scored_mask=True)
            pr_cat = 0.40 * p_peel + 0.35 * p_stu + 0.25 * p_pu
            sc_cat = sc_pl & sc_s & sc_p
        elif self.mode == "studio":
            pr_cat, sc_cat = read_studio_fixed_buckets(self.studio, st19_cat[:, s0_st:s1_st], val_cat, crop_mask=int_cat, tta2=self.tta2_studio, return_scored_mask=True)
        elif self.mode == "ensemble":
            p_stu, sc_s = read_studio_fixed_buckets(self.studio, st19_cat[:, s0_st:s1_st], val_cat, crop_mask=int_cat, tta2=self.tta2_studio, return_scored_mask=True)
            p_dis, sc_d = read_hybrid_whole_sheet(self.distill, st19_cat[:, 1:18], ic_cat, val_cat & int_cat, tta2=self.tta2_reader, return_scored_mask=True)
            pr_cat = self.w_studio * p_stu + (1.0 - self.w_studio) * p_dis
            sc_cat = sc_s & sc_d
        elif self.mode in ("tri_sharp", "tri_geom"):
            p_stu, sc_s = read_studio_fixed_buckets(self.studio, st19_cat[:, s0_st:s1_st], val_cat, crop_mask=int_cat, tta2=self.tta2_studio, return_scored_mask=True)
            p_dis, sc_d = read_hybrid_whole_sheet(self.distill, st19_cat[:, 1:18], ic_cat, val_cat & int_cat, tta2=self.tta2_reader, return_scored_mask=True)
            p_pu, sc_p = read_hybrid_whole_sheet(self.pu_nets, st19_cat[:, p0_pu:p1_pu], ic_cat, val_cat & int_cat, tta2=self.tta2_reader, stretch_pu=self.stretch_pu, return_scored_mask=True)
            sc_cat = sc_s & sc_d & sc_p
            if self.mode == "tri_geom":
                pr_cat = (
                    torch.pow(p_stu.clamp_min(1e-4), 0.42)
                    * torch.pow(p_dis.clamp_min(1e-4), 0.33)
                    * torch.pow(p_pu.clamp_min(1e-4), 0.25)
                )
            else:
                pr_cat = 0.42 * p_stu + 0.33 * p_dis + 0.25 * p_pu
        elif self.mode in ("geom_stu2_pu", "add_stu2_pu"):
            p_stu, sc_s = read_studio_fixed_buckets(self.studio, st19_cat[:, s0_st:s1_st], val_cat, crop_mask=int_cat, tta2=self.tta2_studio, return_scored_mask=True)
            p_pu, sc_p = read_hybrid_whole_sheet(self.pu_nets, st19_cat[:, p0_pu:p1_pu], ic_cat, val_cat & int_cat, tta2=self.tta2_reader, stretch_pu=self.stretch_pu, return_scored_mask=True)
            sc_cat = sc_s & sc_p
            if self.mode == "geom_stu2_pu":
                pr_cat = torch.pow(p_stu.clamp_min(1e-4), 0.80) * torch.pow(p_pu.clamp_min(1e-4), 0.60)
            else:
                pr_cat = torch.clamp(0.55 * (p_stu * p_stu) + 0.45 * p_pu, 0.0, 1.0)
        elif self.mode == "pu_v4_fast":
            p_pu, sc_p = read_hybrid_whole_sheet(self.pu_nets, st19_cat[:, p0_pu:p1_pu], ic_cat, val_cat & int_cat, tta2=self.tta2_reader, stretch_pu=self.stretch_pu, return_scored_mask=True)
            p_v4, sc_v = read_hybrid_whole_sheet(self.v4, st19_cat[:, 1:18], ic_cat, val_cat & int_cat, tta2=self.tta2_reader, return_scored_mask=True)
            pr_cat = torch.sqrt((p_pu + 1e-4) * (p_v4 + 1e-4))
            sc_cat = sc_p & sc_v
        else:
            p_stu, sc_s = read_studio_fixed_buckets(self.studio, st19_cat[:, s0_st:s1_st], val_cat, crop_mask=int_cat, tta2=self.tta2_studio, return_scored_mask=True)
            p_pu, sc_p = read_hybrid_whole_sheet(self.pu_nets, st19_cat[:, p0_pu:p1_pu], ic_cat, val_cat & int_cat, tta2=self.tta2_reader, stretch_pu=self.stretch_pu, return_scored_mask=True)
            sc_cat = sc_s & sc_p
            p_arith = self.w_studio * p_stu + self.w_pu * p_pu
            p_geom = torch.pow(p_stu.clamp_min(1e-4), self.w_studio) * torch.pow(p_pu.clamp_min(1e-4), self.w_pu)
            pr_cat = p_geom if self.mode == "geom_ens" else p_arith
            if return_both_sharp:
                pr_geom_cat = p_geom
        del st19_cat, ic_cat, val_cat, int_cat

        packs = []
        packs_geom = []
        off = 0
        for (bf, depf, ctf, conff, flipped_pol), cnt in zip(frame_geom, counts_per_frame):
            sl = slice(off, off + cnt)
            dep_use = depf
            if self.d_shift_splat != 0.0:
                sign_s = 1.0 if flipped_pol else -1.0
                dep_use = dep_use + sign_s * self.d_shift_splat * ctf
            if d_hat_cat is not None:
                # Opus Depth Re-Lock: smooth predicted sub-voxel recto offset d_hat, clamp to +-1.8 vx,
                # and move splat depth along p - d_hat*n -> dep_use -/+ d_hat * cos_tilt!
                dh = d_hat_cat[sl].flip(1) if flipped_pol else d_hat_cat[sl]
                dh_sm = F.avg_pool2d(dh[:, None], kernel_size=9, stride=1, padding=4)[:, 0].clamp(-1.8, 1.8)
                sign = 1.0 if flipped_pol else -1.0
                dep_use = dep_use + sign * dh_sm * ctf
            pr_f = pr_cat[sl].flip(1) if flipped_pol else pr_cat[sl]
            sc_f = sc_cat[sl].flip(1) if flipped_pol else sc_cat[sl]
            packs.append({"basis": bf, "depth": dep_use, "cos_tilt": ctf, "conf": conff, "probs": pr_f, "valid": sc_f})
            if pr_geom_cat is not None:
                pr_gf = pr_geom_cat[sl].flip(1) if flipped_pol else pr_geom_cat[sl]
                packs_geom.append({"basis": bf, "depth": dep_use, "cos_tilt": ctf, "conf": conff, "probs": pr_gf, "valid": sc_f})
            off += cnt

        if not packs:
            return None
        vol, sup = splat_signed_voronoi_v2(
            packs,
            cube_side=256,
            flat_radius=self.flat_radius,
            max_radius=self.max_radius,
            edge_ramp=self.edge_ramp,
            mid_frac=self.mid_frac,
        )
        res_main = (
            torch.clamp(torch.round(vol * 255.0), 0, 255).byte().cpu().numpy(),
            torch.clamp(torch.round(sup * 255.0), 0, 255).byte().cpu().numpy(),
        )
        del vol, sup
        if return_both_sharp and packs_geom:
            vg, sg = splat_signed_voronoi_v2(
                packs_geom,
                cube_side=256,
                flat_radius=self.flat_radius,
                max_radius=self.max_radius,
                edge_ramp=self.edge_ramp,
                mid_frac=self.mid_frac,
            )
            res_geom = (
                torch.clamp(torch.round(vg * 255.0), 0, 255).byte().cpu().numpy(),
                torch.clamp(torch.round(sg * 255.0), 0, 255).byte().cpu().numpy(),
            )
            del vg, sg, packs, packs_geom
            return {"arith": res_main, "geom": res_geom}
        del packs, packs_geom
        return res_main

    @torch.inference_mode()
    def __call__(self, ct: np.ndarray, umbilicus_xy: tuple[float, float] | None = None) -> tuple[np.ndarray, np.ndarray] | None:
        return self.predict_multi(ct, umbilicus_xy=umbilicus_xy, return_both_sharp=False)
