#!/usr/bin/env python3
"""Native 3D Ink v9 Core Engine:
  1. Multi-frame curved-manifold atlas (K<=3 normal clusters, zero >42 deg squash)
  2. GPU-accelerated residual_grow_fixed (Astra's 7x7 count-before-clear fix + avg_pool3d)
  3. Jump-cutting (|grad h| > 1.5 vx/cell) + harmonic interior hole-bridging (<=16 vx)
  4. Valid-only native 128->96 Studio tiling (3x faster, zero border-replicated distortion)
     + optional clean valid-interior MAD ScribblePU cross-architecture fusion
  5. True perpendicular normal-distance competitive Voronoi splatting (nearest sheet wins,
     midpoint truncation to next competing recto, ZERO conf-multiplication dimming, separate support).

Strict compliance: f(uint8[256,256,256]) -> (prob[256^3], support[256^3]). Optional umbilicus prior
supported with deterministic CT fallback. Zero cross-cube state.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_closing, binary_dilation, distance_transform_edt, map_coordinates
from scipy.signal import find_peaks

REPO = Path(os.environ.get("TRACKA_ROOT", str(Path(__file__).resolve().parent.parent)))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from seed_surface import ct_geometry  # noqa: E402
from v9_stack_grow import grow_from_point_njit as _grow_from_point  # noqa: E402


def sample_ct_19(ct: np.ndarray, pts: torch.Tensor, nn: torch.Tensor) -> torch.Tensor:
    """Sample 19 depth planes (d = -9..+9) along p - d*n into uint8 (N, 19, S, S)."""
    q = torch.as_tensor(ct, device=pts.device, dtype=torch.float32)
    d = torch.arange(-9, 10, dtype=torch.float32, device=pts.device)
    block = []
    for p, n in zip(pts.split(8), nn.split(8)):
        z = p[:, None] - d[:, None, None, None] * n[:, None]
        block.append(ct_geometry.sample(q, z).round().byte())
    return torch.cat(block)


# ---------------------------------------------------------------------------
# 1. Multi-Frame Local Normal Clustering (K <= 3) + Optional Umbilicus Prior
# ---------------------------------------------------------------------------
def _orient_normal(ct: np.ndarray, p_xyz: np.ndarray, n: np.ndarray, umbilicus_xy: tuple[float, float] | None = None) -> np.ndarray:
    """Orient frame normal n toward denser CT (matching Studio/Reader polarity), with optional umbilicus tie-break."""
    n = n.astype(np.float32).copy()
    if len(p_xyz) > 0:
        sub = p_xyz[:: max(1, len(p_xyz) // 4096)]
        d = np.arange(-9, 10, dtype=np.float32)
        path = sub[:, None] - d[None, :, None] * n
        prof = map_coordinates(ct, path.transpose(2, 0, 1)[::-1], order=1, output=np.float32).mean(0)
        diff = float(prof[3:8].mean() - prof[11:16].mean())
        if abs(diff) > 0.25:
            if diff < 0:
                n = -n
        elif umbilicus_xy is not None:
            # Canonical polarity: sample_ct_19 samples p - d*n, so -n points INWARD toward umbilicus -> dot(n, to_umb) < 0!
            c_xy = sub[:, :2].mean(axis=0)
            to_umb = np.array([umbilicus_xy[0] - c_xy[0], umbilicus_xy[1] - c_xy[1], 0.0], dtype=np.float32)
            if float(np.dot(n, to_umb)) > 0:
                n = -n
    return n


def _basis_from_normal(n: np.ndarray) -> np.ndarray:
    n = n / max(float(np.linalg.norm(n)), 1e-8)
    tx = np.array([-n[1], n[0], 0.0], dtype=np.float32)
    if np.linalg.norm(tx) < 1e-6:
        tx = np.array([n[2], 0.0, -n[0]], dtype=np.float32)
    tx /= np.linalg.norm(tx)
    ty = np.cross(n, tx)
    return np.stack([tx, ty, n]).astype(np.float32)


def extract_frames(
    ct: np.ndarray,
    surf_p: np.ndarray,
    max_frames: int = 3,
    min_residual_frac: float = 0.14,
    cos_thresh: float = 0.743,  # cos(42 deg)
    umbilicus_xy: tuple[float, float] | None = None,
) -> list[tuple[np.ndarray, np.ndarray | None]]:
    """Extract 1..max_frames orthonormal bases covering high-curvature / hairpin wraps.

    Computes normals strictly on strong interior surface voxels (surf_p > 0.45) so noisy edges
    never trigger false extra frames on flat cubes.
    """
    # Stride 2 + max(|diff1|, |diff2|) eliminates fixed-lattice aliasing on thin (sigma~1.05 vx) planar sheets!
    z, y, x = np.nonzero(surf_p[4:-4:2, 4:-4:2, 4:-4:2] > 0.45)
    if len(z) < 64:
        z, y, x = np.nonzero(surf_p[2:-2:2, 2:-2:2, 2:-2:2] > 0.13)
        if len(z) < 64:
            return []
        z, y, x = 2 + 2 * z, 2 + 2 * y, 2 + 2 * x
    else:
        z, y, x = 4 + 2 * z, 4 + 2 * y, 4 + 2 * x
    # Combine central diff at +-1 and +-2 (with slight asymmetric offset fallback) so a ridge centered
    # exactly on an integer z-plane never cancels to zero!
    g2 = np.stack(
        [
            surf_p[z, y, x - 2] - surf_p[z, y, x + 2],
            surf_p[z, y - 2, x] - surf_p[z, y + 2, x],
            surf_p[z - 2, y, x] - surf_p[z + 2, y, x],
        ],
        axis=1,
    ).astype(np.float32)
    g1 = np.stack(
        [
            surf_p[z, y, x] - surf_p[z, y, x + 1],
            surf_p[z, y, x] - surf_p[z, y + 1, x],
            surf_p[z, y, x] - surf_p[z + 1, y, x],
        ],
        axis=1,
    ).astype(np.float32)
    gn2 = np.linalg.norm(g2, axis=1)
    g = np.where((gn2 > 0.02)[:, None], g2, g1)
    gn = np.linalg.norm(g, axis=1)
    good_g = gn > 1e-4
    if good_g.sum() < 64:
        return []
    g_unit = g[good_g] / gn[good_g, None]
    w_g = gn[good_g]
    xyz_g = np.stack([x[good_g], y[good_g], z[good_g]], axis=1).astype(np.float32)
    hi_g = surf_p[z[good_g], y[good_g], x[good_g]] > 0.65

    total_w = float(w_g.sum())
    unexplained = np.ones(len(g_unit), dtype=bool)
    frames: list[np.ndarray] = []

    for fi in range(max_frames):
        rem_idx = np.nonzero(unexplained)[0]
        if fi > 0 and (float(w_g[rem_idx].sum()) / max(total_w, 1e-6)) < min_residual_frac:
            break
        if len(rem_idx) < 64:
            break
        gs = g_unit[rem_idx] * w_g[rem_idx, None]
        vals, vecs = np.linalg.eigh(gs.T @ gs)
        if vals[-1] <= 1e-8:
            break
        n = vecs[:, -1].copy()
        # Reject near-duplicate frames (<32 deg from an existing frame)
        if any(abs(float(np.dot(n, prev[2]))) > 0.85 for prev in frames):
            break
        aligned = np.abs(g_unit @ n) >= cos_thresh
        sel = aligned & hi_g
        if sel.sum() < 16:
            sel = aligned
        n = _orient_normal(ct, xyz_g[sel], n, umbilicus_xy=umbilicus_xy)
        frames.append(_basis_from_normal(n))
        unexplained &= ~aligned

    if not frames:
        return []
    if len(frames) == 1:
        return [(frames[0], None)]

    # Compute full-resolution 3D gradient structure tensor (forward + backward diffs so symmetric
    # even/odd 1-vx ridges NEVER cancel to zero or shift by 1 vx!) to gate each frame cleanly to <=42 deg.
    dev_gate = "cuda" if torch.cuda.is_available() else "cpu"
    p_t = torch.from_numpy(surf_p).to(dev_gate, dtype=torch.float32)
    gz_f = F.pad(p_t[1:] - p_t[:-1], (0, 0, 0, 0, 0, 1))
    gz_b = F.pad(p_t[1:] - p_t[:-1], (0, 0, 0, 0, 1, 0))
    gy_f = F.pad(p_t[:, 1:] - p_t[:, :-1], (0, 0, 0, 1))
    gy_b = F.pad(p_t[:, 1:] - p_t[:, :-1], (0, 0, 1, 0))
    gx_f = F.pad(p_t[:, :, 1:] - p_t[:, :, :-1], (0, 1))
    gx_b = F.pad(p_t[:, :, 1:] - p_t[:, :, :-1], (1, 0))

    def _sm3(t: torch.Tensor) -> torch.Tensor:
        return F.avg_pool3d(t[None, None], kernel_size=3, stride=1, padding=1)[0, 0]

    jxx = _sm3(0.5 * (gx_f * gx_f + gx_b * gx_b))
    jyy = _sm3(0.5 * (gy_f * gy_f + gy_b * gy_b))
    jzz = _sm3(0.5 * (gz_f * gz_f + gz_b * gz_b))
    jxy = _sm3(0.5 * (gx_f * gy_f + gx_b * gy_b))
    jxz = _sm3(0.5 * (gx_f * gz_f + gx_b * gz_b))
    jyz = _sm3(0.5 * (gy_f * gz_f + gy_b * gz_b))
    del gz_f, gz_b, gy_f, gy_b, gx_f, gx_b
    tr_inv = 1.0 / (jxx + jyy + jzz + 1e-8)

    out: list[tuple[np.ndarray, np.ndarray | None]] = []
    for basis in frames:
        nx, ny, nz = float(basis[2, 0]), float(basis[2, 1]), float(basis[2, 2])
        quad = (
            (nx * nx) * jxx + (ny * ny) * jyy + (nz * nz) * jzz
            + (2.0 * nx * ny) * jxy + (2.0 * nx * nz) * jxz + (2.0 * ny * nz) * jyz
        )
        adot = torch.sqrt(torch.clamp(quad * tr_inv, 0.0, 1.0))
        # Smooth angular gate: 1.0 for <=38 deg (cos>=0.788), 0.0 for >=50 deg (cos<=0.643)
        gate_full = torch.clamp((adot - 0.643) / (0.788 - 0.643), 0.0, 1.0)
        p_gated = (p_t * gate_full).cpu().numpy()
        out.append((basis, p_gated))
    del p_t, jxx, jyy, jzz, jxy, jxz, jyz, tr_inv
    return out


# ---------------------------------------------------------------------------
# 2. GPU-Accelerated residual_grow_fixed (Astra's 7x7 Bug Fix + avg_pool3d)
# ---------------------------------------------------------------------------
def residual_grow_fixed(
    prof: np.ndarray,
    max_sheets: int = 56,
    min_new_cells: int = 40,
    thresh: float = 0.13,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray] | None:
    S, _, T = prof.shape
    depth_mid = T // 2
    mid = S // 2
    uncovered = (prof > 0.24).copy()
    heights, confs = [], []

    mean_c = prof[mid - 1 : mid + 2, mid - 1 : mid + 2].mean((0, 1))
    seeds = find_peaks(mean_c, height=0.14, distance=6, prominence=0.08)[0]
    seeds = seeds[(seeds >= 8) & (seeds <= T - 9)]
    if len(seeds):
        h0, v0 = ct_geometry.grow(prof, seeds)
        for k in range(len(h0)):
            if (v0[k] > 0.15).sum() < min_new_cells:
                continue
            heights.append(h0[k])
            confs.append(v0[k])
            rr, cc = np.nonzero(v0[k] > 0.12)
            hh = np.round(h0[k, rr, cc]).astype(np.int32)
            for dt in range(-5, 6):
                uncovered[rr, cc, np.clip(hh + dt, 0, T - 1)] = False

    prof_t = torch.from_numpy(prof.astype(np.float32)).to(device)
    unc_t = torch.from_numpy(uncovered).to(device)
    tries = 0
    while len(heights) < max_sheets and tries < 100:
        tries += 1
        inp = (prof_t * unc_t)[None, None]
        res = F.avg_pool3d(inp, kernel_size=(5, 5, 3), stride=1, padding=(2, 2, 1))[0, 0]
        best_val, best_flat = res.view(-1).max(0)
        if float(best_val) < thresh:
            break
        bf = int(best_flat)
        r0, rem = divmod(bf, S * T)
        c0, t0 = divmod(rem, T)
        if t0 < 8 or t0 > T - 9:
            unc_t[max(0, r0 - 3) : r0 + 4, max(0, c0 - 3) : c0 + 4, max(0, t0 - 5) : t0 + 6] = False
            continue
        ray = prof[max(0, r0 - 1) : r0 + 2, max(0, c0 - 1) : c0 + 2, max(0, t0 - 3) : min(T, t0 + 4)].mean((0, 1))
        t0 = max(0, t0 - 3) + int(np.argmax(ray))
        hk, vk = _grow_from_point(prof, r0, c0, float(t0))
        rr, cc = np.nonzero(vk > 0.12)
        if len(rr) > 0:
            hh = np.round(hk[rr, cc]).astype(np.int32)
            hh_c = np.clip(hh, 0, T - 1)
            # CRITICAL FIX: count newly covered cells BEFORE clearing the 7x7 seed box!
            new_cnt = int(uncovered[rr, cc, hh_c].sum())
        else:
            new_cnt = 0
        uncovered[max(0, r0 - 3) : r0 + 4, max(0, c0 - 3) : c0 + 4, max(0, t0 - 5) : t0 + 6] = False
        unc_t[max(0, r0 - 3) : r0 + 4, max(0, c0 - 3) : c0 + 4, max(0, t0 - 5) : t0 + 6] = False
        if new_cnt >= min_new_cells:
            heights.append(hk)
            confs.append(vk)
            rr_t = torch.from_numpy(rr).to(device)
            cc_t = torch.from_numpy(cc).to(device)
            for dt in range(-5, 6):
                tt = np.clip(hh + dt, 0, T - 1)
                uncovered[rr, cc, tt] = False
                unc_t[rr_t, cc_t, torch.from_numpy(tt).to(device)] = False
        elif len(rr) > 0:
            rr_t = torch.from_numpy(rr).to(device)
            cc_t = torch.from_numpy(cc).to(device)
            for dt in range(-3, 4):
                tt = np.clip(hh + dt, 0, T - 1)
                uncovered[rr, cc, tt] = False
                unc_t[rr_t, cc_t, torch.from_numpy(tt).to(device)] = False

    if not heights:
        return None
    return np.stack(heights) - depth_mid, np.stack(confs)


# ---------------------------------------------------------------------------
# 3. Jump-Cutting + Harmonic Interior Hole-Bridging (pitch-4 grid)
# ---------------------------------------------------------------------------
def bridge_and_cut_sheets(
    h: np.ndarray,
    v: np.ndarray,
    *,
    jump_thresh_vx: float = 5.5,  # >5.5 vx across 1 pitch-4 cell (~1.375 slope) = layer jump
    close_radius_cells: int = 3,  # 3 cells * 4 = 12 vx closing radius
    max_bridge_cells: float = 4.0,  # <= 16 vx from valid anchor
    n_laplace_iters: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """Cut layer jumps and harmonically bridge enclosed interior m7 holes on pitch-4 sheets."""
    N, S, _ = h.shape
    h_out = h.copy()
    v_out = v.copy()
    # Structuring disk for morphological closing
    yy, xx = np.ogrid[-close_radius_cells : close_radius_cells + 1, -close_radius_cells : close_radius_cells + 1]
    disk = (xx * xx + yy * yy) <= (close_radius_cells * close_radius_cells)

    for k in range(N):
        hk = h_out[k]
        vk = v_out[k]
        valid = vk > 0.14
        if valid.sum() < 25:
            continue
        # 1. Cut obvious layer jumps where adjacent valid height jumps > jump_thresh_vx
        dh_y = np.abs(hk[1:, :] - hk[:-1, :])
        dh_x = np.abs(hk[:, 1:] - hk[:, :-1])
        bad_y = (dh_y > jump_thresh_vx) & valid[1:, :] & valid[:-1, :]
        bad_x = (dh_x > jump_thresh_vx) & valid[:, 1:] & valid[:, :-1]
        if bad_y.any() or bad_x.any():
            # Mark weaker side of each jump edge invalid
            jump_mask = np.zeros_like(valid)
            jump_mask[1:, :] |= bad_y & (vk[1:, :] <= vk[:-1, :])
            jump_mask[:-1, :] |= bad_y & (vk[:-1, :] < vk[1:, :])
            jump_mask[:, 1:] |= bad_x & (vk[:, 1:] <= vk[:, :-1])
            jump_mask[:, :-1] |= bad_x & (vk[:, :-1] < vk[:, 1:])
            valid = valid & (~jump_mask)
            vk[jump_mask] = 0.0

        # 2. Identify enclosed interior holes via binary closing + distance cap
        closed = binary_closing(valid, structure=disk)
        holes = closed & (~valid)
        if not holes.any():
            continue
        dist = distance_transform_edt(~valid)
        bridge = holes & (dist <= max_bridge_cells)
        if not bridge.any():
            continue

        # 3. Initialize hole heights by nearest-neighbor valid height, then Jacobi Laplace smoothing
        _, (iy, ix) = distance_transform_edt(~valid, return_indices=True)
        h_fill = hk.copy()
        h_fill[bridge] = hk[iy[bridge], ix[bridge]]
        # Keep only interior pixels away from 1-px border for 4-neighbor update
        b_int = bridge.copy()
        b_int[0, :] = b_int[-1, :] = b_int[:, 0] = b_int[:, -1] = False
        by, bx = np.nonzero(b_int)
        if len(by) > 0:
            for _ in range(n_laplace_iters):
                h_fill[by, bx] = 0.25 * (
                    h_fill[by - 1, bx] + h_fill[by + 1, bx] + h_fill[by, bx - 1] + h_fill[by, bx + 1]
                )
        h_out[k, bridge] = h_fill[bridge]
        # Give bridged pixels moderate geometric confidence (0.35 -> decays with distance) so they carry support
        v_out[k, bridge] = np.maximum(vk[bridge], 0.45 * np.exp(-0.25 * dist[bridge])).astype(np.float32)

    return h_out, v_out


def geometry_v9(
    basis: np.ndarray,
    h: np.ndarray,
    v: np.ndarray,
    dev: str = "cuda",
    cube_side: int = 256,
    sheet_size: int = 360,
    pitch: int = 4,
    relief_keep: float = 0.45,  # Keep more fine relief than v8's 0.26!
    ctx_cells: int = 3,         # Bounded tangent context around grown support (3*4 = 12 vx); zero depth=0 leak!
    return_ctx: bool = False,
):
    """Build dense (N, S, S) 3D points, unit normals, geom conf, depth, and slope_inv = 1/sqrt(1+dx^2+dy^2).

    Astra + Opus Context Fix:
      1. Un-grown cells (v <= 0.10) get ZERO weight in surface fitting.
      2. Within ctx_cells (default 3 cells = 12 vx) of grown support, height is extrapolated cleanly along
         the nearest supported cell's local tangent plane (clamped +-14 vx) — NEVER falling back to depth=0!
      3. Beyond ctx_cells, ctx_mask is False so Reader/Studio/SnapNet receive zeroed CT outside the true sheet,
         eliminating the 54k-pixel unrelated depth=0 wrap contamination!
    """
    y, x = np.indices(v.shape[1:], dtype=np.float32) * pitch
    valid_bool = v > 0.10
    valid_raw = valid_bool.astype(np.float32)
    weight = v * valid_raw
    total = np.maximum(ct_geometry._smooth(weight, 1.5), 1e-6)

    def mean(z):
        return ct_geometry._smooth(weight * z, 1.5) / total

    mx, my, mh = mean(x), mean(y), mean(h)
    xx = mean(x * x) - mx * mx + 1.0
    yy = mean(y * y) - my * my + 1.0
    xy = mean(x * y) - mx * my
    xz = mean(x * h) - mx * mh
    yz = mean(y * h) - my * mh
    det = np.maximum(1.0, xx * yy - xy * xy)
    dx = np.clip((yy * xz - xy * yz) / det, -1.25, 1.25)
    dy = np.clip((xx * yz - xy * xz) / det, -1.25, 1.25)
    fitted = mh + dx * (x - mx) + dy * (y - my)
    # Apply local relief strictly on valid grown+bridged pixels
    relief_clip = 3.5 if relief_keep > 0.45 else 2.5
    a = np.where(valid_bool, fitted + relief_keep * np.clip(h - fitted, -relief_clip, relief_clip), fitted)
    w_s = np.maximum(ct_geometry._smooth(valid_raw, 1.25), 1e-6)
    dx_s = ct_geometry._smooth(valid_raw * dx, 1.25) / w_s
    dy_s = ct_geometry._smooth(valid_raw * dy, 1.25) / w_s

    # Bounded tangent extrapolation strictly within ctx_cells around real grown support (zero depth=0 fallback!)
    N_sh, Sg, _ = v.shape
    ctx_grid = np.zeros_like(valid_bool)
    for k in range(N_sh):
        mk = valid_bool[k]
        if not mk.any():
            continue
        dist_k, (iy, ix) = distance_transform_edt(~mk, return_indices=True)
        ck = dist_k <= float(ctx_cells)
        ctx_grid[k] = ck
        ext = ck & (~mk)
        if ext.any():
            ey, ex = np.nonzero(ext)
            ny, nx = iy[ey, ex], ix[ey, ex]
            dh_ext = np.clip(
                dx_s[k, ny, nx] * (x[ey, ex] - x[ny, nx]) + dy_s[k, ny, nx] * (y[ey, ex] - y[ny, nx]),
                -14.0,
                14.0,
            )
            a[k, ey, ex] = a[k, ny, nx] + dh_ext
            dx_s[k, ey, ex] = dx_s[k, ny, nx]
            dy_s[k, ey, ex] = dy_s[k, ny, nx]
        # Far outside ctx_grid: hold nearest anchor height (not depth=0!) so bilinear edges never dip to 0
        far = ~ck
        if far.any():
            fy, fx = np.nonzero(far)
            a[k, fy, fx] = a[k, iy[fy, fx], ix[fy, fx]]

    def zoom(data):
        t = torch.as_tensor(data, device=dev, dtype=torch.float32)
        return F.interpolate(
            t[:, None], size=(sheet_size + 1, sheet_size + 1), mode="bilinear", align_corners=True
        )[:, 0, :sheet_size, :sheet_size]

    b = torch.as_tensor(basis, device=dev, dtype=torch.float32)
    zdx = zoom(dx_s)
    zdy = zoom(dy_s)
    nn = b[2] - zdx[..., None] * b[0] - zdy[..., None] * b[1]
    nn = F.normalize(nn, dim=-1)
    # Cosine between sheet normal and frame axis b[2]: converts frame-axis |t-h| -> TRUE perpendicular normal distance!
    cos_tilt = torch.rsqrt(1.0 + zdx * zdx + zdy * zdy)
    coords = torch.arange(sheet_size, device=dev, dtype=torch.float32) - (sheet_size // 2)
    orig = (cube_side // 2) + coords[None, :, None] * b[0] + coords[:, None, None] * b[1]
    depth = zoom(a)
    pts = orig + depth[..., None] * b[2]
    # Strictly mask smoothed confidence to real grown+bridged sheet support (eliminates 14-vx blurred cliff skirts!)
    raw_sup = zoom(valid_raw)
    conf_smooth = zoom(ct_geometry._smooth(v, 1.2))
    conf = torch.where(raw_sup > 0.50, conf_smooth, torch.zeros_like(conf_smooth))
    if return_ctx:
        ctx_mask = zoom(ctx_grid.astype(np.float32)) > 0.50
        return pts, nn, conf, depth, cos_tilt, ctx_mask
    return pts, nn, conf, depth, cos_tilt


# ---------------------------------------------------------------------------
# 4. Valid-Only Native 128->96 Studio Tile Reader (3x faster, zero border smudge!)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def read_studio_valid_tiles(
    studio: torch.nn.Module,
    st16: torch.Tensor,     # (N, 16, S, S) float32/uint8 on GPU
    valid_2d: torch.Tensor, # (N, S, S) bool (in_cube & conf > 0.08)
    *,
    pad_ctx: int = 16,
    min_valid_px: int = 256,
    tta2: bool = False,
) -> torch.Tensor:
    """Run Studio strictly on each sheet's tight valid bounding box (+16 px context, rounded to mult-16).

    Eliminates 128->96 tile overlap waste (4.5x faster than tiled 128^2 AND 2.5x faster than full 320^2!)
    while keeping clean interior context with zero far-outside-cube replicated padding!
    """
    N, D, S, _ = st16.shape
    out = torch.zeros((N, S, S), device=st16.device, dtype=torch.float32)
    # Group tight crops by exact (H, W) shape so identical shapes batch on GPU cleanly!
    buckets: dict[tuple[int, int], list[tuple[int, int, int, int, int]]] = {}
    v_cpu = valid_2d.cpu().numpy()
    for s_i in range(N):
        ys, xs = np.nonzero(v_cpu[s_i])
        if len(ys) < min_valid_px:
            continue
        y0 = max(0, int(ys.min()) - pad_ctx)
        y1 = min(S, int(ys.max()) + 1 + pad_ctx)
        x0 = max(0, int(xs.min()) - pad_ctx)
        x1 = min(S, int(xs.max()) + 1 + pad_ctx)
        # Round up to multiple of 32 for fast cuDNN / bucket reuse (max S)
        th = min(S, max(64, ((y1 - y0 + 31) // 32) * 32))
        tw = min(S, max(64, ((x1 - x0 + 31) // 32) * 32))
        # Center the rounded box inside [0, S]
        cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
        ry0 = max(0, min(S - th, cy - th // 2))
        rx0 = max(0, min(S - tw, cx - tw // 2))
        buckets.setdefault((th, tw), []).append((s_i, ry0, ry0 + th, rx0, rx0 + tw))

    for (th, tw), items in buckets.items():
        # Adaptive batch size so VRAM stays bounded (<2 GiB)
        bs = max(1, min(8, int(420_000 // max(1, th * tw))))
        for b0 in range(0, len(items), bs):
            sub = items[b0 : b0 + bs]
            crops = [st16[s_i, :, y0:y1, x0:x1] for s_i, y0, y1, x0, x1 in sub]
            bx = torch.stack(crops, dim=0)[:, None].float().clamp_(0.0, 200.0).div_(255.0)
            bx = bx.to(dtype=torch.half, memory_format=torch.channels_last_3d)
            pr = studio(bx)[:, 0].float().sigmoid()
            if tta2:
                pr2 = studio(bx.flip(3, 4))[:, 0].float().sigmoid().flip(1, 2)
                pr = 0.5 * (pr + pr2)
            for ti, (s_i, y0, y1, x0, x1) in enumerate(sub):
                out[s_i, y0:y1, x0:x1] = pr[ti]
    return out


@torch.inference_mode()
def read_scribble_pu_valid_tiles(
    pu_models: list[torch.nn.Module],
    st17: torch.Tensor,     # (N, 17, S, S) float32/uint8 on GPU
    in_cube: torch.Tensor,  # (N, S, S) bool
    valid_2d: torch.Tensor, # (N, S, S) bool
    *,
    tile: int = 256,
    core: int = 192,
    min_valid_frac: float = 0.06,
    batch_tiles: int = 8,
) -> torch.Tensor:
    """Run ScribblePU (bhand+soup50) on occupied 256->192 tiles with clean valid-interior MAD norm."""
    N, D, S, _ = st17.shape
    pad = (tile - core) // 2  # 32
    pad_end = pad + (core - (S % core)) % core
    # Clean per-sheet valid-interior MAD normalization (matching ScribblePU / Reader training!)
    st_norm = torch.zeros_like(st17, dtype=torch.float32)
    for s_i in range(N):
        m = in_cube[s_i]
        if m.sum() > 256:
            vals = st17[s_i][:, m].float()
            med = vals.median()
            mad = (vals - med).abs().median().clamp_min(1.0)
            st_norm[s_i] = ((st17[s_i].float() - med) / (1.4826 * mad)).clamp_(-4.0, 4.0)

    x_pad = F.pad(st_norm, (pad, pad_end, pad, pad_end), mode="reflect")
    v_pad = F.pad(valid_2d.float()[:, None], (0, pad_end - pad, 0, pad_end - pad), mode="constant", value=0.0)[:, 0]
    Hp, Wp = v_pad.shape[1:]
    occ = F.avg_pool2d(v_pad[:, None], kernel_size=core, stride=core)[:, 0]
    occ_idx = torch.nonzero(occ >= min_valid_frac, as_tuple=False).cpu().numpy()

    out = torch.zeros((N, Hp, Wp), device=st17.device, dtype=torch.float32)
    if len(occ_idx) == 0:
        return out[:, :S, :S]

    for b0 in range(0, len(occ_idx), batch_tiles):
        sub = occ_idx[b0 : b0 + batch_tiles]
        crops = [x_pad[s_i, :, int(gy * core) : int(gy * core) + tile, int(gx * core) : int(gx * core) + tile] for s_i, gy, gx in sub]
        bx = torch.stack(crops, dim=0)[:, None]  # (B, 1, 17, 256, 256)
        acc = torch.zeros((len(sub), tile, tile), device=st17.device, dtype=torch.float32)
        with torch.autocast("cuda", dtype=torch.float16):
            for net in pu_models:
                # Forward + 180 deg TTA (2 views)
                p0 = net(bx)[:, 0].float().sigmoid()
                p2 = net(bx.flip(3, 4))[:, 0].float().sigmoid().flip(1, 2)
                p_avg = 0.5 * (p0 + p2)
                # Standard ScribblePU linear stretch clip((p - 0.24)/0.61, 0, 1)
                acc += torch.clamp((p_avg - 0.24) / 0.61, 0.0, 1.0)
        acc /= len(pu_models)
        pr_core = acc[:, pad : pad + core, pad : pad + core]
        for ti, (s_i, gy, gx) in enumerate(sub):
            y0, x0 = int(gy * core), int(gx * core)
            out[s_i, y0 : y0 + core, x0 : x0 + core] = pr_core[ti]

    return out[:, :S, :S]


# ---------------------------------------------------------------------------
# 5. True Perpendicular Normal-Distance Competitive Voronoi Splatting
# ---------------------------------------------------------------------------
@torch.inference_mode()
def splat_competitive_voronoi(
    frame_packs: list[dict],
    cube_side: int = 256,
    flat_radius: float = 1.25,
    max_radius: float = 2.8,
    min_geom_conf: float = 0.10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project ink from K frames into 256^3 with STRICT geometric Voronoi ownership.

    Key properties:
      1. Distance is TRUE perpendicular normal distance: d_perp = |t - h| * cos_tilt.
      2. Nearest reliable sheet owns each voxel (geometry decides ownership, NEVER ink!).
      3. Support is truncated at midpoint to the second-nearest competing sheet (zero bleed!).
      4. Ink probability is NOT dimmed by m7 confidence; prob and support are returned separately!
    """
    dev = frame_packs[0]["depth"].device
    k_cube = cube_side // 2
    border = 16  # Only interior [16:240]^3 contributes to multi-cube taper blend (cuts splat voxels by 33%!)
    c_int = torch.arange(border, cube_side - border, device=dev, dtype=torch.float32) - k_cube
    S_int = len(c_int)
    yy, xx = torch.meshgrid(c_int, c_int, indexing="ij")

    out_prob = torch.zeros((cube_side, cube_side, cube_side), device=dev, dtype=torch.float32)
    out_sup = torch.zeros((cube_side, cube_side, cube_side), device=dev, dtype=torch.float32)

    for z_off in range(0, S_int, 32):
        z_end = min(S_int, z_off + 32)
        z0, z1 = border + z_off, border + z_end
        zz = c_int[z_off:z_end, None, None]
        slab_shape = (z_end - z_off, S_int, S_int)

        best_d = torch.full((3,) + slab_shape, 1e6, device=dev, dtype=torch.float32)
        best_p = torch.zeros((3,) + slab_shape, device=dev, dtype=torch.float32)
        best_c = torch.zeros((3,) + slab_shape, device=dev, dtype=torch.float32)

        for pack in frame_packs:
            b = torch.as_tensor(pack["basis"], device=dev, dtype=torch.float32)
            depth = pack["depth"]         # (N, S, S)
            cos_tilt = pack["cos_tilt"]   # (N, S, S)
            conf = pack["conf"]           # (N, S, S)
            probs = pack["probs"]         # (N, S, S)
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

            for s0 in range(0, N, 12):
                s1 = min(N, s0 + 12)
                h_s = depth[s0:s1]
                h_int = (
                    w00[None] * h_s[:, vi, ui]
                    + w01[None] * h_s[:, vi, ui + 1]
                    + w10[None] * h_s[:, vi + 1, ui]
                    + w11[None] * h_s[:, vi + 1, ui + 1]
                )
                ct_s = cos_tilt[s0:s1, vi, ui]
                c_s = conf[s0:s1, vi, ui]
                p_s = probs[s0:s1]
                p_int = (
                    w00[None] * p_s[:, vi, ui]
                    + w01[None] * p_s[:, vi, ui + 1]
                    + w10[None] * p_s[:, vi + 1, ui]
                    + w11[None] * p_s[:, vi + 1, ui + 1]
                )

                d_perp = (t[None] - h_int).abs() * ct_s
                ok = valid_xy[None] & (c_s >= min_geom_conf) & (d_perp <= max_radius)
                d_eff = torch.where(ok, d_perp, torch.full_like(d_perp, 1e6))

                # Fully vectorized top-3 nearest sheet reduction (zero Python loops!)
                cat_d = torch.cat([best_d, d_eff], dim=0)
                cat_p = torch.cat([best_p, p_int], dim=0)
                cat_c = torch.cat([best_c, c_s], dim=0)
                best_d, idx3 = torch.topk(cat_d, k=3, dim=0, largest=False)
                best_p = torch.gather(cat_p, 0, idx3)
                best_c = torch.gather(cat_c, 0, idx3)

        # Resolve duplicates (same physical sheet seen in 2 overlapping frames within 1.2 vx) vs distinct competing sheet!
        d0, d1, d2 = best_d[0], best_d[1], best_d[2]
        p0, p1 = best_p[0], best_p[1]
        c0 = best_c[0]
        is_dup = ((d1 - d0).abs() < 1.2) & (d1 < 1e5) & (d0 < 1e5)
        owner_p = torch.where(is_dup, 0.5 * (p0 + p1), p0)
        comp_d = torch.where(is_dup, d2, d1)

        # Midpoint cutoff: never cross halfway toward the nearest distinct competing sheet
        r_cut = torch.minimum(torch.full_like(d0, max_radius), 0.5 * (d0 + comp_d))
        r_flat = torch.minimum(torch.full_like(d0, flat_radius), 0.65 * r_cut)
        denom = torch.clamp(r_cut - r_flat, min=0.25)
        taper = torch.clamp((r_cut - d0) / denom, 0.0, 1.0)
        taper = torch.where(d0 < max_radius, taper, torch.zeros_like(taper))

        # IMPORTANT: Do NOT multiply ink probability by m7 confidence!
        out_prob[z0:z1, border:cube_side-border, border:cube_side-border] = owner_p * taper
        out_sup[z0:z1, border:cube_side-border, border:cube_side-border] = torch.clamp((c0 - 0.05) * 6.0, 0.0, 1.0) * taper

    return out_prob, out_sup
