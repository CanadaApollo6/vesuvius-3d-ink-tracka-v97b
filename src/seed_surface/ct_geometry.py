"""Turn crop-local surface probabilities into oriented, short depth stacks.

All geometry is transient. Points and vectors are XYZ, volume indices ZYX.
Inference never imports a mesh or a global surface prediction.
"""

import math

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.signal import find_peaks


def frame(ct, surface):
    """Fit a plane to the surface gradients. Positive normal faces denser CT.

    Use the mean of samples 2 to 6 voxels on either side. The sign of an
    eigenvector alone is arbitrary. Prefer a horizontal in-plane axis when
    possible, and a fixed tangent near the poles.
    """
    z, y, x = np.nonzero(surface[2:-2:3, 2:-2:3, 2:-2:3] > 0.13)
    if not len(z):
        return None
    z, y, x = 2 + 3 * z, 2 + 3 * y, 2 + 3 * x
    g = np.stack(
        [
            surface[z, y, x - 2] - surface[z, y, x + 2],
            surface[z, y - 2, x] - surface[z, y + 2, x],
            surface[z - 2, y, x] - surface[z + 2, y, x],
        ],
        axis=1,
    )
    values, axes = np.linalg.eigh(g.T @ g)
    if values[-1] <= 1e-8:
        return None
    n = axes[:, -1].copy()
    sel = surface[z, y, x] > 0.72
    if not np.any(sel):
        return None
    xyz = np.stack([x[sel], y[sel], z[sel]], 1)
    d = np.arange(-9, 10, dtype=np.float32)
    path = xyz[:, None] - d[None, :, None] * n
    profile = map_coordinates(ct, path.transpose(2, 0, 1)[::-1], order=1, output=np.float32).mean(0)
    if profile[11:16].mean() > profile[3:8].mean():
        n = -n
    tx = np.array([-n[1], n[0], 0], dtype=np.float32)
    if np.linalg.norm(tx) < 1e-6:
        tx = np.array([n[2], 0, -n[0]], dtype=np.float32)
    tx /= np.linalg.norm(tx)
    return np.stack([tx, np.cross(n, tx), n])


@njit(cache=True)
def fitted(q, h, damp):
    t = round(h)
    if t < 6 or t > len(q) - 7:
        return h, 0.0
    # exponentially damped center of mass near the extrapolation
    m = ss = ds = 0.0
    for i in range(t - 5, t + 6):
        v = q[i]
        dz = i - h
        w = v * math.exp(-0.5 * (dz / 2.7) ** 2)
        ss += w
        ds += w * dz
        m = max(m, v)
    if ss < 0.18:
        return h, 0.0
    return h + ds / (ss + damp), min(1.0, min(m, ss * 0.6))


@njit(cache=True)
def grow(profile, seeds):
    """Grow a diamond from the center to all four sides, then fill the corners.

    Each existing row or column predicts a height using the previous slope.
    Combine their predictions by confidence. In the corners use a local mixed
    difference, then apply two relaxation passes on all interior points.
    """

    r, c, _d = profile.shape
    mid = r // 2
    out = np.zeros((len(seeds), r, c), np.float32)
    valid = np.zeros_like(out)
    for k in range(len(seeds)):
        a = out[k]
        v = valid[k]
        a[mid, mid], v[mid, mid] = fitted(profile[mid, mid], seeds[k], 0.0)
        for ring in range(1, mid + 1):
            for row0 in range(-ring, ring + 1):
                for sign in (-1, 1):
                    gap = ring - abs(row0)
                    if gap == 0 and sign == 1:
                        continue
                    col0 = gap * sign
                    i = row0 + mid
                    j = col0 + mid
                    h0 = 0.0
                    den = 0.0
                    for axis in range(2):
                        if axis == 0:
                            n = abs(row0)
                            y = int(row0 > 0) - int(row0 < 0)
                            x = 0
                        else:
                            n = abs(col0)
                            x = int(col0 > 0) - int(col0 < 0)
                            y = 0
                        if n == 0:
                            continue
                        t = a[i - y, j - x]
                        dv = v[i - y, j - x]
                        g = 0.0 if n == 1 else t - a[i - y * 2, j - x * 2]
                        w = n * (0.25 + dv)
                        h0 += (t + 0.86 * max(-4.0, min(4.0, g))) * w
                        den += w
                    h, _ = fitted(profile[i, j], h0 / den, 0.04)
                    a[i, j], v[i, j] = fitted(profile[i, j], h, 0.08)
        for ring in range(mid + 1, mid * 2 + 1):
            for row0 in range(-mid, mid + 1):
                for sign in (-1, 1):
                    col0 = sign * (ring - abs(row0))
                    if abs(col0) > mid:
                        continue
                    i = row0 + mid
                    j = col0 + mid
                    y = int(row0 > 0) - int(row0 < 0)
                    x = sign
                    t = a[i - y, j]
                    u = a[i, j - x]
                    pred = t + u - a[i - y, j - x]
                    h, _ = fitted(profile[i, j], 0.65 * pred + 0.175 * (t + u), 0.10)
                    a[i, j], v[i, j] = fitted(profile[i, j], h, 0.08)
        for e in range(2):
            for i in range(1, r - 1):
                for j in range(1, c - 1):
                    m = 0.25 * (a[i - 1, j] + a[i + 1, j] + a[i, j - 1] + a[i, j + 1])
                    h, z = fitted(profile[i, j], m, 0.06)
                    a[i, j] = 0.25 * m + 0.75 * h
                    v[i, j] = z
    return out, valid


def sample(cube, xyz, mode="border"):
    import torch.nn.functional as F

    # XYZ is an arbitrary shape with the last dimension xyz
    p = xyz.reshape(1, -1, 1, 1, 3)
    r = F.grid_sample(
        cube.reshape(1, 1, *cube.shape),
        p * (2.0 / (cube.shape[0] - 1)) - 1.0,
        mode="bilinear",
        padding_mode=mode,
        align_corners=True,
    )
    return r.reshape(xyz.shape[:-1])


def profiles(m7, b, pitch, half, dev):
    import torch

    s = len(m7)
    mid = s // 2
    x = torch.arange(-half, half + 1, device=dev, dtype=torch.float32)
    d = torch.arange(-s, s + 1, device=dev, dtype=torch.float32)
    basis = torch.tensor(b, device=dev)
    uv = mid + (x[None, :, None] * basis[0] + x[:, None, None] * basis[1]) * pitch
    arr = uv[:, :, None] + d[:, None] * basis[2]
    q = sample(torch.tensor(m7, dtype=torch.float32, device=dev), arr, "zeros").cpu().numpy()
    return q


@njit(cache=True)
def _select_traces(h, confidence, central):
    """Keep center traces first, then cover gaps with up to ten other traces."""
    n, side, _ = h.shape
    mid = side // 2
    weight = np.empty((side, side), np.float32)
    for r in range(side):
        for c in range(side):
            d2 = (r - mid) ** 2 + (c - mid) ** 2
            weight[r, c] = max(0.0, 1 - 0.88 * d2 / mid**2)
    scores = np.zeros_like(confidence)
    for i in range(central, n):
        for r in range(side):
            for c in range(side):
                v = max(0.0, confidence[i, r, c] - 0.1)
                scores[i, r, c] = weight[r, c] * min(1.0, v * 1.7)
    minimum = weight.sum() * 0.07
    selected = np.zeros(n, np.bool_)
    order = np.empty(min(n, central + 10), np.int64)
    count = 0
    while count < len(order):
        j = count
        if count >= central:
            best = minimum
            j = -1
            for i in range(central, n):
                if not selected[i]:
                    merit = scores[i].sum()
                    if merit > best:
                        best = merit
                        j = i
            if j < 0:
                break
        selected[j] = True
        order[count] = j
        count += 1
        # A partial trace can cover a previously missed part of the same sheet.
        # Suppress only the sites within one depth taper of a supported trace.
        for i in range(central, n):
            if selected[i]:
                continue
            for r in range(side):
                for c in range(side):
                    if confidence[j, r, c] > 0.11 and abs(h[i, r, c] - h[j, r, c]) < 4:
                        scores[i, r, c] = 0
    return order[:count]


def _trace_profiles(p, *, extra_rays):
    mid = len(p) // 2
    depth = p.shape[-1] // 2
    off = mid // 2
    offsets = [(0, 0)]
    if extra_rays:
        offsets.extend([(-off, -off), (off, -off), (-off, off), (off, off)])
    heights, weights = [], []
    central = 0
    for dy, dx in offsets:
        r, c = mid + dy, mid + dx
        mean = p[r - 1 : r + 2, c - 1 : c + 2].mean((0, 1))
        seeds = find_peaks(mean, height=0.14, distance=6, prominence=0.09)[0]
        seeds = seeds[abs(seeds - depth) < depth * 0.65]
        if not len(seeds):
            continue
        if dy == dx == 0:
            h, v = grow(p, seeds)
            if not extra_rays:
                return h - depth, v
            central = len(h)
        else:
            # Recenter grow's diamond without sampling outside the input cube.
            y, x = off - dy, off - dx
            region = np.s_[:, y : y + len(p), x : x + len(p)]
            side = len(p) + 2 * off
            padded = np.zeros((side, side, p.shape[-1]), np.float32)
            padded[region[1:]] = p
            a, b = grow(padded, seeds)
            h, v = a[region].copy(), b[region].copy()
        heights.append(h)
        weights.append(v)
    if not heights:
        return None
    h, v = np.concatenate(heights), np.concatenate(weights)
    take = _select_traces(h, v, central)
    if not len(take):
        return None
    return h[take] - depth, v[take]


def heights(ct, m7, dev, pitch=4, *, extra_rays=False):
    basis = frame(ct, m7)
    if basis is None:
        return None
    s = len(ct)
    half = s // 2 // pitch
    p = profiles(m7, basis, pitch, half, dev)
    traces = _trace_profiles(p, extra_rays=extra_rays)
    if traces is None:
        return None
    return basis, *traces


def _smooth(x, sigma):
    return gaussian_filter(x, (0, sigma, sigma), mode="nearest")


def fit_planes(h, confidence, pitch):
    """Fit z = ax + by + c on each local sheet using confidence-weighted moments."""
    y, x = np.indices(confidence.shape[1:], dtype=np.float32) * pitch
    weight = 0.1 + 0.9 * confidence
    total = _smooth(weight, 1.75)

    def mean(z):
        return _smooth(weight * z, 1.75) / total

    mx, my, mh = mean(x), mean(y), mean(h)
    xx, yy, xy = mean(x * x) - mx * mx + 1, mean(y * y) - my * my + 1, mean(x * y) - mx * my
    xz, yz = mean(x * h) - mx * mh, mean(y * h) - my * mh
    det = np.maximum(1, xx * yy - xy * xy)
    dx = np.clip((yy * xz - xy * yz) / det, -1, 1)
    dy = np.clip((xx * yz - xy * xz) / det, -1, 1)
    fitted = mh + dx * (x - mx) + dy * (y - my)
    # Keep a little subgrid relief, but clamp the impact of a missed ray.
    height = fitted + 0.26 * np.clip(h - fitted, -2, 2)
    return height, _smooth(dx, 1.45), _smooth(dy, 1.45)


def geometry(basis, h, v, dev, size=192, pitch=4, *, weighted=False):
    import torch
    import torch.nn.functional as F

    if weighted:
        a, dx, dy = fit_planes(h, v, pitch)
    else:
        a = h + 0.65 * (_smooth(h, 0.82) - h)
        dy, dx = np.gradient(_smooth(h, 1.75), axis=(1, 2))
        dx, dy = dx / pitch, dy / pitch

    def zoom(data):
        t = torch.as_tensor(data, device=dev)
        return F.interpolate(
            t[:, None], size=(size + 1, size + 1), mode="bilinear", align_corners=True
        )[:, 0, :size, :size]

    basis = torch.tensor(basis, device=dev)
    nn = basis[2] - zoom(dx)[..., None] * basis[0] - zoom(dy)[..., None] * basis[1]
    nn = F.normalize(nn, dim=-1)
    x = torch.arange(size, device=dev, dtype=torch.float32) - size // 2
    orig = size // 2 + x[None, :, None] * basis[0] + x[:, None, None] * basis[1]
    depth = zoom(a)
    pts = orig + depth[..., None] * basis[2]
    conf = zoom(_smooth(v, 2.4 if weighted else 1.1))
    return pts, nn, conf, depth


def sample_ct(ct, pts, nn):
    import torch

    q = torch.as_tensor(ct, device=pts.device, dtype=torch.float32)
    d = torch.arange(-8, 9, dtype=torch.float32, device=pts.device)
    block = []
    for p, n in zip(pts.split(5), nn.split(5)):
        z = p[:, None] - d[:, None, None, None] * n[:, None]
        block.append(sample(q, z).round().byte())
    return torch.cat(block)


@njit(cache=True)
def project(basis, h, prob, conf, m):
    """Project sheet scores through a narrow taper in native CT coordinates.

    Use the strongest supported sheet, instead of summing multiple copies of
    a peak followed by nearby rays. Outside 3.5 voxels the contribution is zero.
    """

    s = m.shape[0]
    k = s // 2
    out = np.zeros(m.shape, np.float32)
    for z in range(s):
        for y in range(s):
            for x in range(s):
                if m[z, y, x] < 0.05:
                    continue
                xx = x - k
                yy = y - k
                zz = z - k
                i = xx * basis[1, 0] + yy * basis[1, 1] + zz * basis[1, 2] + k
                j = xx * basis[0, 0] + yy * basis[0, 1] + zz * basis[0, 2] + k
                if i < 0 or j < 0 or i >= s - 1 or j >= s - 1:
                    continue
                t = xx * basis[2, 0] + yy * basis[2, 1] + zz * basis[2, 2]
                v = int(i)
                u = int(j)
                a = i - v
                b = j - u
                best = 0.0
                for sheet in range(len(h)):
                    if abs(t - h[sheet, v, u]) > 6.0:
                        continue
                    delta = (
                        t
                        - (1 - a) * ((1 - b) * h[sheet, v, u] + b * h[sheet, v, u + 1])
                        - a * ((1 - b) * h[sheet, v + 1, u] + b * h[sheet, v + 1, u + 1])
                    )
                    if abs(delta) > 3.5:
                        continue
                    f = (1 - a) * ((1 - b) * prob[sheet, v, u] + b * prob[sheet, v, u + 1]) + a * (
                        (1 - b) * prob[sheet, v + 1, u] + b * prob[sheet, v + 1, u + 1]
                    )
                    f *= (
                        min(1.0, 1.8 * conf[sheet, v, u])
                        * max(0.0, min(1.0, (3.5 - abs(delta)) / 1.5))
                        * min(1.0, m[z, y, x] * 2)
                    )
                    best = max(best, f)
                out[z, y, x] = best
    return out
