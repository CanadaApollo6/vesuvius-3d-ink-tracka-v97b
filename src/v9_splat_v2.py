#!/usr/bin/env python3
"""v9.3 Order-Independent Signed-Voronoi Competitive Splatting + 3-Bucket Static-Shape Fast Studio Reader.

Astra-Audited guarantees:
  1. Explicit scored_mask returned by read_studio_fixed_buckets: skipped (<128 px) sheets are
     NEVER sent to splatting, eliminating the 1.000 -> 0.378 zero-dilution defect!
  2. 100% ORDER-INDEPENDENT associative two-pass reduction inside each z-slab: reversing sheet
     or frame order produces bit-identical output (within float rounding), with ZERO GPU-CPU
     `.any()` sync branches!
  3. 4-corner cliff-guarded bilinear validity (h_max - h_min <= 3.5 vx) + same-frame midpoint
     truncation (eliminates fake-cliff spaghetti contours and cross-frame bisector scratches).
"""

from __future__ import annotations

import numpy as np
import torch


@torch.inference_mode()
def read_studio_fixed_buckets(
    studio: torch.nn.Module,
    st16: torch.Tensor,     # (N, 16, S, S)
    valid_2d: torch.Tensor, # (N, S, S) bool
    *,
    crop_mask: torch.Tensor | None = None,  # Optional tighter interior mask (e.g. [14..242]) for minimal Studio bbox!
    pad_ctx: int = 12,
    min_valid_px: int = 128,
    tta2: bool = False,
    return_scored_mask: bool = False,
):
    """Snap each sheet's tight valid interior bbox to rectangular static-shape buckets (ZERO recompiles!)."""
    N, D, S, _ = st16.shape
    out = torch.zeros((N, S, S), device=st16.device, dtype=torch.float32)
    scored = torch.zeros((N, S, S), device=st16.device, dtype=torch.bool)
    allowed_rects = [
        (h, w)
        for (h, w) in (
            (128, 128),
            (128, 256),
            (256, 128),
            (192, 192),
            (256, 256),
            (256, 320),
            (320, 256),
            (320, 320),
        )
        if h <= S and w <= S
    ]
    if (S, S) not in allowed_rects:
        allowed_rects.append((S, S))

    buckets: dict[tuple[int, int], list[tuple[int, int, int, int, int]]] = {}
    m_bbox = (valid_2d & crop_mask) if crop_mask is not None else valid_2d
    v_cpu = m_bbox.cpu().numpy()

    for s_i in range(N):
        ys, xs = np.nonzero(v_cpu[s_i])
        if len(ys) < min_valid_px:
            continue
        y0 = max(0, int(ys.min()) - pad_ctx)
        y1 = min(S, int(ys.max()) + 1 + pad_ctx)
        x0 = max(0, int(xs.min()) - pad_ctx)
        x1 = min(S, int(xs.max()) + 1 + pad_ctx)
        bh, bw = y1 - y0, x1 - x0
        cand = [r for r in allowed_rects if r[0] >= bh and r[1] >= bw]
        rh, rw = min(cand, key=lambda r: r[0] * r[1]) if cand else (S, S)
        cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
        ry0 = max(0, min(S - rh, cy - rh // 2))
        rx0 = max(0, min(S - rw, cx - rw // 2))
        buckets.setdefault((rh, rw), []).append((s_i, ry0, ry0 + rh, rx0, rx0 + rw))

    is_compiled = hasattr(studio, "_orig_mod")
    vram_gb = (
        (torch.cuda.get_device_properties(st16.device).total_memory / (1 << 30))
        if st16.is_cuda
        else 0.0
    )
    if vram_gb >= 70.0 and not is_compiled:
        fixed_bs = {
            (128, 128): 32,
            (128, 256): 24,
            (256, 128): 24,
            (192, 192): 24,
            (256, 256): 16,
            (256, 320): 12,
            (320, 256): 12,
            (320, 320): 8,
        }
    elif vram_gb >= 32.0 and not is_compiled:
        fixed_bs = {
            (128, 128): 16,
            (128, 256): 12,
            (256, 128): 12,
            (192, 192): 12,
            (256, 256): 8,
            (256, 320): 6,
            (320, 256): 6,
            (320, 320): 4,
        }
    else:
        fixed_bs = {
            (128, 128): 8,
            (128, 256): 6,
            (256, 128): 6,
            (192, 192): 6,
            (256, 256): 4,
            (256, 320): 3,
            (320, 256): 3,
            (320, 320): 2,
        }
    mem_fmt = torch.channels_last_3d if is_compiled else torch.contiguous_format
    for shape_hw, items in buckets.items():
        rh, rw = shape_hw
        bs = fixed_bs.get(shape_hw, max(1, min(8, int(520_000 // (rh * rw)))))
        for b0 in range(0, len(items), bs):
            sub = items[b0 : b0 + bs]
            n_real = len(sub)
            crops = [st16[s_i, :, y0:y1, x0:x1] for s_i, y0, y1, x0, x1 in sub]
            if is_compiled and n_real < bs:
                crops.extend([crops[0]] * (bs - n_real))
            bx = torch.stack(crops, dim=0)[:, None].float().clamp_(0.0, 200.0).div_(255.0)
            bx = bx.contiguous(memory_format=mem_fmt)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=st16.is_cuda):
                pr = studio(bx)[:, 0].float().sigmoid()
                if tta2:
                    pr2 = studio(bx.flip(3, 4))[:, 0].float().sigmoid().flip(1, 2)
                    pr = 0.5 * (pr + pr2)
            for ti, (s_i, y0, y1, x0, x1) in enumerate(sub):
                out[s_i, y0:y1, x0:x1] = pr[ti]
                scored[s_i, y0:y1, x0:x1] = True
    if return_scored_mask:
        return out, scored & valid_2d
    return out


@torch.inference_mode()
def splat_signed_voronoi_v2(
    frame_packs: list[dict],
    cube_side: int = 256,
    flat_radius: float = 1.35,
    max_radius: float = 2.85,
    edge_ramp: float = 0.40,
    mid_frac: float = 0.50,
    min_geom_conf: float = 0.06,
    neighbor_min_conf: float = 0.12,
    same_layer_gap: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Order-independent signed normal-distance competitive Voronoi splatting (ZERO GPU-CPU syncs!).

    Each pack dict needs:
      - basis    : (3, 3) float32 np.ndarray
      - depth    : (N, S, S) float32 tensor
      - cos_tilt : (N, S, S) float32 tensor
      - conf     : (N, S, S) float32 tensor
      - probs    : (N, S, S) float32 tensor (or list/tuple of prob tensors for shared-ownership multi-readout!)
      - valid    : optional (N, S, S) bool tensor (EXPLICIT scored mask!)
    """
    dev = frame_packs[0]["depth"].device
    k_cube = cube_side // 2
    border = 16
    c_int = torch.arange(border, cube_side - border, device=dev, dtype=torch.float32) - k_cube
    S_int = len(c_int)
    yy, xx = torch.meshgrid(c_int, c_int, indexing="ij")

    multi_prob = isinstance(frame_packs[0]["probs"], (list, tuple))
    n_arms = len(frame_packs[0]["probs"]) if multi_prob else 1
    out_probs = [torch.zeros((cube_side, cube_side, cube_side), device=dev, dtype=torch.float32) for _ in range(n_arms)]
    out_sup = torch.zeros((cube_side, cube_side, cube_side), device=dev, dtype=torch.float32)
    half_gap = 0.5 * same_layer_gap

    # Build order-independent & sign-invariant connected components of compatible frames (|dot| >= 0.50).
    # Fixes Astra reversed-frame bleed (0.000 -> 0.354) while keeping orthogonal frames cleanly separate!
    n_packs = len(frame_packs)
    normals = [np.asarray(p["basis"], dtype=np.float32)[2] for p in frame_packs]
    parent = list(range(n_packs))

    def _find(u: int) -> int:
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    for pa in range(n_packs):
        for pb in range(pa + 1, n_packs):
            if abs(float(np.dot(normals[pa], normals[pb]))) >= 0.50:
                ra, rb = _find(pa), _find(pb)
                if ra != rb:
                    parent[rb] = ra

    comp_map: dict[int, list[int]] = {}
    for pa in range(n_packs):
        comp_map.setdefault(_find(pa), []).append(pa)

    def _canon_normal(nv: np.ndarray) -> np.ndarray:
        idx = int(np.argmax(np.abs(nv)))
        return (-nv if nv[idx] < 0 else nv).astype(np.float32)

    comp_groups: list[list[tuple[int, float]]] = []
    for idxs in comp_map.values():
        # Order- & sign-invariant anchor normal inside each component
        cand = [(tuple(np.round(_canon_normal(normals[k]), 5).tolist()), _canon_normal(normals[k])) for k in idxs]
        anchor = max(cand, key=lambda item: item[0])[1]
        group = []
        for k in idxs:
            sgn = 1.0 if float(np.dot(normals[k], anchor)) >= 0.0 else -1.0
            group.append((k, sgn))
        comp_groups.append(group)

    for z_off in range(0, S_int, 32):
        z_end = min(S_int, z_off + 32)
        z0, z1 = border + z_off, border + z_end
        zz = c_int[z_off:z_end, None, None]
        slab_shape = (z_end - z_off, S_int, S_int)

        comp_results = []
        for group in comp_groups:
            pack_geom = []
            pos_best_rank = torch.full(slab_shape, 1e6, device=dev, dtype=torch.float32)
            neg_best_rank = torch.full(slab_shape, 1e6, device=dev, dtype=torch.float32)
            comp_pos_real = torch.full(slab_shape, 1e6, device=dev, dtype=torch.float32)
            comp_neg_real = torch.full(slab_shape, 1e6, device=dev, dtype=torch.float32)

            for pk_idx, sgn in group:
                pack = frame_packs[pk_idx]
                b = torch.as_tensor(pack["basis"], device=dev, dtype=torch.float32)
                depth = pack["depth"]
                cos_tilt = pack["cos_tilt"]
                conf = pack["conf"]
                probs_list = list(pack["probs"]) if multi_prob else [pack["probs"]]
                valid_scored = pack.get("valid", None)
                N, S_sh, _ = depth.shape
                k_sh = S_sh // 2

                i = xx[None] * b[1, 0] + yy[None] * b[1, 1] + zz * b[1, 2] + k_sh
                j = xx[None] * b[0, 0] + yy[None] * b[0, 1] + zz * b[0, 2] + k_sh
                t = xx[None] * b[2, 0] + yy[None] * b[2, 1] + zz * b[2, 2]
                valid_xy = (i >= 0) & (i < S_sh - 1) & (j >= 0) & (j < S_sh - 1)
                ic = i.clamp(0, S_sh - 1.0001)
                jc = j.clamp(0, S_sh - 1.0001)
                vi = ic.long()
                ui = jc.long()
                a = ic - vi.float()
                bl = jc - ui.float()
                w00 = (1.0 - a) * (1.0 - bl)
                w01 = (1.0 - a) * bl
                w10 = a * (1.0 - bl)
                w11 = a * bl

                # Pass 1 (associative min): aligned sign across entire compatible component!
                chunks_cache = []
                for s0 in range(0, N, 12):
                    s1 = min(N, s0 + 12)
                    h_s = depth[s0:s1]
                    h00, h01, h10, h11 = h_s[:, vi, ui], h_s[:, vi, ui + 1], h_s[:, vi + 1, ui], h_s[:, vi + 1, ui + 1]
                    h_int = w00[None] * h00 + w01[None] * h01 + w10[None] * h10 + w11[None] * h11
                    h_max = torch.maximum(torch.maximum(h00, h01), torch.maximum(h10, h11))
                    h_min = torch.minimum(torch.minimum(h00, h01), torch.minimum(h10, h11))
                    no_cliff = (h_max - h_min) <= 3.5

                    ct_s = cos_tilt[s0:s1, vi, ui]
                    c_sub = conf[s0:s1]
                    c00, c01, c10, c11 = c_sub[:, vi, ui], c_sub[:, vi, ui + 1], c_sub[:, vi + 1, ui], c_sub[:, vi + 1, ui + 1]
                    c_s = w00[None] * c00 + w01[None] * c01 + w10[None] * c10 + w11[None] * c11
                    c_min4 = torch.minimum(torch.minimum(c00, c01), torch.minimum(c10, c11))

                    p_ints = []
                    for pr_t in probs_list:
                        p_s = pr_t[s0:s1]
                        p_ints.append(
                            w00[None] * p_s[:, vi, ui]
                            + w01[None] * p_s[:, vi, ui + 1]
                            + w10[None] * p_s[:, vi + 1, ui]
                            + w11[None] * p_s[:, vi + 1, ui + 1]
                        )
                    ok_geom = valid_xy[None] & no_cliff & (c_min4 >= min_geom_conf)
                    ok_read = ok_geom
                    if valid_scored is not None:
                        v_sub = valid_scored[s0:s1]
                        ok_read = ok_geom & v_sub[:, vi, ui] & v_sub[:, vi, ui + 1] & v_sub[:, vi + 1, ui] & v_sub[:, vi + 1, ui + 1]

                    s_perp = sgn * (t[None] - h_int) * ct_s
                    ad = s_perp.abs()
                    c_flat = torch.clamp((c_s - 0.05) * 1.6, 0.0, 1.0)
                    ok_rad = ok_read & (ad <= max_radius)
                    ok_nbr = ok_geom & (c_s >= neighbor_min_conf) & (ad <= 7.0)
                    is_pos = s_perp >= 0.0
                    is_neg = ~is_pos

                    comp_pos_real = torch.minimum(comp_pos_real, torch.where(ok_nbr & is_pos, ad, torch.full_like(ad, 1e6)).min(dim=0).values)
                    comp_neg_real = torch.minimum(comp_neg_real, torch.where(ok_nbr & is_neg, ad, torch.full_like(ad, 1e6)).min(dim=0).values)

                    rk_pos = torch.where(ok_rad & is_pos, ad - 0.65 * c_flat, torch.full_like(ad, 1e6))
                    rk_neg = torch.where(ok_rad & is_neg, ad - 0.65 * c_flat, torch.full_like(ad, 1e6))
                    pos_best_rank = torch.minimum(pos_best_rank, rk_pos.min(dim=0).values)
                    neg_best_rank = torch.minimum(neg_best_rank, rk_neg.min(dim=0).values)
                    chunks_cache.append((ad, c_flat, p_ints, rk_pos, rk_neg))

                pack_geom.append(chunks_cache)

            # Pass 2 (100% order- & sign-invariant within component!):
            pos_p_nums = [torch.zeros(slab_shape, device=dev, dtype=torch.float32) for _ in range(n_arms)]
            pos_w_den = torch.zeros(slab_shape, device=dev, dtype=torch.float32)
            pos_d = torch.full(slab_shape, 1e6, device=dev, dtype=torch.float32)
            pos_cmax = torch.zeros(slab_shape, device=dev, dtype=torch.float32)

            neg_p_nums = [torch.zeros(slab_shape, device=dev, dtype=torch.float32) for _ in range(n_arms)]
            neg_w_den = torch.zeros(slab_shape, device=dev, dtype=torch.float32)
            neg_d = torch.full(slab_shape, 1e6, device=dev, dtype=torch.float32)
            neg_cmax = torch.zeros(slab_shape, device=dev, dtype=torch.float32)

            pos_thresh = pos_best_rank + half_gap
            neg_thresh = neg_best_rank + half_gap
            pos_has_any = pos_best_rank < 1e5
            neg_has_any = neg_best_rank < 1e5

            for chunks_cache in pack_geom:
                for ad, c_flat, p_ints, rk_pos, rk_neg in chunks_cache:
                    w_base = (c_flat + 0.05) * torch.exp(-0.5 * ad)

                    m_p = pos_has_any[None] & (rk_pos <= pos_thresh[None])
                    wp = torch.where(m_p, w_base, torch.zeros_like(w_base))
                    for ai in range(n_arms):
                        pos_p_nums[ai] = pos_p_nums[ai] + (p_ints[ai] * wp).sum(dim=0)
                    pos_w_den = pos_w_den + wp.sum(dim=0)
                    pos_d = torch.minimum(pos_d, torch.where(m_p, ad, torch.full_like(ad, 1e6)).min(dim=0).values)
                    pos_cmax = torch.maximum(pos_cmax, torch.where(m_p, c_flat, torch.zeros_like(c_flat)).max(dim=0).values)

                    m_n = neg_has_any[None] & (rk_neg <= neg_thresh[None])
                    wn = torch.where(m_n, w_base, torch.zeros_like(w_base))
                    for ai in range(n_arms):
                        neg_p_nums[ai] = neg_p_nums[ai] + (p_ints[ai] * wn).sum(dim=0)
                    neg_w_den = neg_w_den + wn.sum(dim=0)
                    neg_d = torch.minimum(neg_d, torch.where(m_n, ad, torch.full_like(ad, 1e6)).min(dim=0).values)
                    neg_cmax = torch.maximum(neg_cmax, torch.where(m_n, c_flat, torch.zeros_like(c_flat)).max(dim=0).values)

            total_gap = pos_d + neg_d
            both_valid = (pos_d < 1e5) & (neg_d < 1e5)
            same_phys = both_valid & (total_gap < same_layer_gap)

            pos_wins = (pos_d - 0.5 * pos_cmax) <= (neg_d - 0.5 * neg_cmax)
            d_win = torch.where(pos_wins, pos_d, neg_d)
            c_win = torch.where(pos_wins, pos_cmax, neg_cmax)
            d_opp_real = torch.where(pos_wins, comp_neg_real, comp_pos_real)
            real_bracket = (d_win < 1e5) & (d_opp_real < 1e5) & ((d_win + d_opp_real) >= same_layer_gap)

            owner_d = torch.where(same_phys, torch.minimum(pos_d, neg_d), d_win)
            owner_c = torch.where(same_phys, torch.maximum(pos_cmax, neg_cmax), c_win)

            r_mid = mid_frac * (owner_d + d_opp_real)
            r_cut = torch.where(real_bracket, torch.minimum(torch.full_like(owner_d, max_radius), r_mid), torch.full_like(owner_d, max_radius))
            r_flat = torch.minimum(torch.full_like(owner_d, flat_radius), 0.65 * r_cut)
            denom = torch.clamp(r_cut - r_flat, min=0.35)
            taper = torch.clamp((r_cut - owner_d) / denom, 0.0, 1.0)
            taper = torch.where(owner_d < max_radius, taper, torch.zeros_like(taper))

            p_edge = torch.clamp((r_cut - owner_d) / max(edge_ramp, 1e-4), 0.0, 1.0)
            p_edge = torch.where(owner_d < max_radius, p_edge, torch.zeros_like(p_edge))
            c_gate = torch.clamp(owner_c * 4.0, 0.0, 1.0)
            scale_p = p_edge * c_gate
            pos_den_c = pos_w_den.clamp_min(1e-6)
            neg_den_c = neg_w_den.clamp_min(1e-6)
            all_den_c = (pos_w_den + neg_w_den).clamp_min(1e-6)
            c_probs = []
            for ai in range(n_arms):
                pos_p = pos_p_nums[ai] / pos_den_c
                neg_p = neg_p_nums[ai] / neg_den_c
                p_win = torch.where(pos_wins, pos_p, neg_p)
                p_merged = (pos_p_nums[ai] + neg_p_nums[ai]) / all_den_c
                owner_p = torch.where(same_phys, p_merged, p_win)
                c_probs.append(owner_p * scale_p)
            c_sup = owner_c * taper
            c_rank = torch.where(owner_d < max_radius, owner_d - 0.5 * owner_c, torch.full_like(owner_d, 1e6))
            comp_results.append((c_probs, c_sup, c_rank))

        if len(comp_results) == 1:
            c_probs, c_sup, _ = comp_results[0]
            for ai in range(n_arms):
                out_probs[ai][z0:z1, border : cube_side - border, border : cube_side - border] = c_probs[ai]
            out_sup[z0:z1, border : cube_side - border, border : cube_side - border] = c_sup
        else:
            # Order-independent merge across incompatible orthogonal components (|dot| < 0.50):
            # nearest winning component dominates; near-ties (within 0.5 vx) blend by support!
            best_rk = torch.full(slab_shape, 1e6, device=dev, dtype=torch.float32)
            for _, _, c_rank in comp_results:
                best_rk = torch.minimum(best_rk, c_rank)
            w_tot = torch.zeros(slab_shape, device=dev, dtype=torch.float32)
            p_acc = [torch.zeros(slab_shape, device=dev, dtype=torch.float32) for _ in range(n_arms)]
            s_max = torch.zeros(slab_shape, device=dev, dtype=torch.float32)
            for c_probs, c_sup, c_rank in comp_results:
                keep = (best_rk < 1e5) & (c_rank <= best_rk + 0.5)
                wc = torch.where(keep, c_sup.clamp_min(1e-4) * torch.exp(-2.0 * (c_rank - best_rk).clamp_min(0.0)), torch.zeros_like(c_sup))
                for ai in range(n_arms):
                    p_acc[ai] = p_acc[ai] + c_probs[ai] * wc
                w_tot = w_tot + wc
                s_max = torch.maximum(s_max, torch.where(keep, c_sup, torch.zeros_like(c_sup)))
            w_den = w_tot.clamp_min(1e-6)
            for ai in range(n_arms):
                out_probs[ai][z0:z1, border : cube_side - border, border : cube_side - border] = torch.where(w_tot > 0, p_acc[ai] / w_den, torch.zeros_like(w_tot))
            out_sup[z0:z1, border : cube_side - border, border : cube_side - border] = s_max

    if multi_prob:
        return out_probs, out_sup
    return out_probs[0], out_sup


if __name__ == "__main__":
    # Regression tests covering ALL Astra P1 splat reproducers (CPU)!
    basis = np.eye(3, dtype=np.float32)
    S = 64
    def make_pack(depths, probs_vals, valids=None):
        N = len(depths)
        dep = torch.zeros((N, S, S), dtype=torch.float32)
        pr = torch.zeros((N, S, S), dtype=torch.float32)
        for k, (d, pv) in enumerate(zip(depths, probs_vals)):
            dep[k] = d
            pr[k] = pv
        ct = torch.ones((N, S, S), dtype=torch.float32)
        cf = torch.full((N, S, S), 0.9, dtype=torch.float32)
        val = torch.ones((N, S, S), dtype=torch.bool) if valids is None else valids
        return {"basis": basis, "depth": dep, "cos_tilt": ct, "conf": cf, "probs": pr, "valid": val}

    # Test 1: Order invariance on identical sheets with probs [0, 1] vs [1, 0] -> BOTH must be 0.500!
    v01, _ = splat_signed_voronoi_v2([make_pack([0.0, 0.0], [0.0, 1.0])], cube_side=64)
    v10, _ = splat_signed_voronoi_v2([make_pack([0.0, 0.0], [1.0, 0.0])], cube_side=64)
    c01, c10 = float(v01[32, 32, 32]), float(v10[32, 32, 32])
    print(f"Test 1 (order invariance [0,1] vs [1,0] -> both 0.500): {c01:.4f} vs {c10:.4f}")
    assert abs(c01 - 0.5) < 1e-4 and abs(c10 - 0.5) < 1e-4

    # Test 2: Skipped/unscored sheet excluded via valid mask must NOT dilute real sheet (must stay 1.000!)
    val2 = torch.ones((2, S, S), dtype=torch.bool)
    val2[1] = False  # skipped sheet
    v_sk, _ = splat_signed_voronoi_v2([make_pack([0.0, 0.0], [1.0, 0.0], val2)], cube_side=64)
    c_sk = float(v_sk[32, 32, 32])
    print(f"Test 2 (skipped sheet excluded -> must be 1.000): {c_sk:.4f}")
    assert abs(c_sk - 1.0) < 1e-4

    # Test 3: Two same-frame wraps 3.2 vx apart -> midpoint truncated to 0.000!
    v_mid, _ = splat_signed_voronoi_v2([make_pack([-1.6, 1.6], [1.0, 1.0])], cube_side=64)
    c_mid = float(v_mid[32, 32, 32])
    print(f"Test 3 (same-frame wraps 3.2 vx apart midpoint -> 0.000): {c_mid:.4f}")
    assert c_mid < 1e-4

    # Test 4 (Astra P1): Separate frames rotated +-20 deg, two wraps 3.2 vx apart -> midpoint MUST be 0.000!
    import math
    def rot_y(deg):
        r = math.radians(deg)
        c, s = math.cos(r), math.sin(r)
        return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]], dtype=np.float32)
    pa = make_pack([-1.6], [1.0]); pa["basis"] = rot_y(-20.0)
    pb = make_pack([1.6], [0.0]);  pb["basis"] = rot_y(+20.0)
    v_cf, _ = splat_signed_voronoi_v2([pa, pb], cube_side=64)
    c_cf = float(v_cf[32, 32, 32])
    print(f"Test 4 (Astra +-20 deg cross-frame midpoint -> 0.000): {c_cf:.4f}")
    assert c_cf < 1e-4

    # Test 5 (Astra P1): Opposing sheet UNSCORED (valid=False) must still block midpoint -> 0.000!
    val5 = torch.ones((2, S, S), dtype=torch.bool); val5[1] = False
    v_unsc, _ = splat_signed_voronoi_v2([make_pack([-1.6, 1.6], [1.0, 0.0], val5)], cube_side=64)
    c_unsc = float(v_unsc[32, 32, 32])
    print(f"Test 5 (Astra unscored opposing sheet midpoint -> 0.000): {c_unsc:.4f}")
    assert c_unsc < 1e-4

    # Test 6 (Astra P1): Opposing sheet conf=0.21 must still block midpoint -> 0.000!
    p6 = make_pack([-1.6, 1.6], [1.0, 0.0])
    p6["conf"][1] = 0.21
    v_c21, _ = splat_signed_voronoi_v2([p6], cube_side=64)
    c_c21 = float(v_c21[32, 32, 32])
    print(f"Test 6 (Astra conf=0.21 opposing sheet midpoint -> 0.000): {c_c21:.4f}")
    assert c_c21 < 1e-4
    print("ALL v9_splat_v2 REGRESSION TESTS PASSED (incl. Astra cross-frame/unscored/conf21)!")
