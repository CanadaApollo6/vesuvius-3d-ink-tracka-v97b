"""Find and cover many sheets intersecting one transverse plane.

These low-cost strips are for finding places to inspect. Use trace() on a
chosen point to export the high-quality, separately flattened surface.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
from numba import njit
from scipy.ndimage import binary_closing, label, uniform_filter

from ._field import correction, dot, guide, march, tensor, unit, vec
from ._metric import gauss, gradients, inner, magnitude
from .tracer import TraceOptions, _point, threads


@dataclass(frozen=True)
class SweepOptions(TraceOptions):
    width: int = 3360
    height: int = 1440
    step: int = 12
    limit: int = 1300
    target: float = 0.815
    minimum: float = 0.39

    def __post_init__(self):
        super().__post_init__()
        if type(self.limit) is not int or self.limit < 1:
            raise ValueError("Expected a positive strip limit")
        if not 0 < self.target <= 1 or not 0 < self.minimum <= 1:
            raise ValueError("Coverage target and quality threshold must be in (0,1]")


@dataclass
class Strip:
    index: int
    seed: np.ndarray
    quality: float
    painted: int
    xyz: np.ndarray


@njit(cache=True)
def centerline_candidates(buf, t, k, z, ax, ys, xs):
    out = np.zeros((len(ys), 8), np.float64)
    for i in range(len(ys)):
        x = xs[i]
        y = ys[i]
        p = vec(x, y, z)
        n = unit(vec(x - ax[0], y - ax[1], 0.0))
        n, q = guide(t, k, p, n)
        if q < 0.51 or abs(n[2]) > 0.7:
            continue
        d, w = correction(buf, p, n, 2.75, 4)
        if w < 0.23 or abs(d) > 0.78:
            continue
        d2, w2 = correction(buf, p + n * d, n, 2.75, 4)
        if abs(d2) > 0.4:
            continue
        density = 0.0
        u = unit(vec(-n[1], n[0], 0.0))
        for j in (-3, -1, 1, 3):
            pt = p + float(7 * j) * u
            d3, w3 = correction(buf, pt, n, 3.1, 4)
            density += max(0.0, w3 * (1.0 - abs(d3) * 0.45))
        score = (
            math.sqrt(w * w2)
            * (min(1.0, (q - 0.4) / 0.34))
            * (0.5 + 0.5 * density / 4.0)
            * (0.8 + 0.2 * dot(n, unit(vec(x - ax[0], y - ax[1], 0.0))))
        )
        out[i, :3] = p + n * (d + d2)
        out[i, 3:6] = n
        out[i, 6] = score
        out[i, 7] = q
    return out


def candidates(buf, t, k, z, ax, cell=4, seed=0):
    # Maximize m7 locally, then favor near-center points on coherent sheets.
    # Fixed jitter avoids spending every slot in the strongest few layers.
    rng = np.random.default_rng(seed)
    h, w = np.array(buf.shape[1:]) // cell
    s = (
        buf[z, : h * cell, : w * cell]
        .reshape(h, cell, w, cell)
        .transpose(0, 2, 1, 3)
        .reshape(h, w, -1)
    )
    y, x = np.where(s.max(axis=2) > 150)
    j = s[y, x].argmax(axis=1)
    x = x * cell + j % cell
    y = y * cell + j // cell
    v = (x > 28) & (x < buf.shape[2] - 29) & (y > 28) & (y < buf.shape[1] - 29)
    a = centerline_candidates(buf, t, k, z, ax, y[v], x[v])
    a = a[a[:, 6] > 0.26]
    r = a[:, 6] ** 0.85 * rng.uniform(0.55, 1.0, len(a))
    return a[np.argsort(-r, kind="stable")]


def quality(f, pitch):
    p = f[:, :, :3]
    n = f[:, :, 3:6]
    m = f[:, :, 9] > 0
    pos = gauss(p.astype("f"), 0.93)
    gx, gy = gradients(pos)
    ratio = pitch / 2
    jac = inner(np.cross(gx, gy), n)[:, :, 0] / (ratio * ratio)
    err = (magnitude(gx) ** 2 + magnitude(gy) ** 2)[:, :, 0] / (ratio * ratio) - 2 * jac
    # guard against edges and jumps
    support = uniform_filter(f[:, :, 10].astype("f"), 7)
    good = m & (jac > 0.46) & (jac < 1.84) & (err < 0.43) & (support > 0.2)
    comp, _nl = label(binary_closing(good, iterations=2))
    i = comp[len(comp) // 2, comp.shape[1] // 2]
    if not i:
        return np.zeros_like(m), 0.0
    keep = (comp == i) & m
    confidence = (np.clip(0.4 + 0.6 * support, 0, 1) * np.clip(1.4 - err, 0, 1) * keep).mean()
    return keep, confidence


@njit(cache=True)
def paint(v, pr, z, mask, pitch, radius):
    # Rasterize intersections with the z plane. Probe all four edges.
    h, w = mask.shape
    changed = 0
    for i in range(h - 1):
        for j in range(w - 1):
            if not (mask[i, j] and mask[i + 1, j] and mask[i + 1, j + 1] and mask[i, j + 1]):
                continue
            xx = yy = 0.0
            found = False
            for a in range(4):
                y0 = i + int(a > 1)
                x0 = j + int(a == 1 or a == 2)
                b = (a + 1) % 4
                y1 = i + int(b > 1)
                x1 = j + int(b == 1 or b == 2)
                p = pr[y0, x0]
                q = pr[y1, x1]
                if (p[2] < z) == (q[2] < z):
                    continue
                t = (z - p[2]) / (q[2] - p[2])
                x = p[0] + t * (q[0] - p[0])
                y = p[1] + t * (q[1] - p[1])
                if not found:
                    xx = x
                    yy = y
                    found = True
                    continue
                if (x - xx) ** 2 + (y - yy) ** 2 > pitch * pitch * 3:
                    break
                for b0 in range(8):
                    xp = xx + (x - xx) * b0 / 7.0
                    yp = yy + (y - yy) * b0 / 7.0
                    for r in range(max(0, int(yp - radius)), min(v.shape[0], int(yp + radius) + 1)):
                        for c in range(
                            max(0, int(xp - radius)), min(v.shape[1], int(xp + radius) + 1)
                        ):
                            if (c - xp) ** 2 + (r - yp) ** 2 < radius * radius and not v[r, c]:
                                v[r, c] = 1
                                changed += 1
                break
    return changed


def strips(volume, z, *, origin=(0, 0, 0), axis_xy=None, options=SweepOptions()):
    """Yield strips in deterministic proposal order, in native XYZ voxels.

    Only a 2D mask is needed to mark claimed sheet intersections. A point
    marked with 1 intersects an accepted geometric candidate. A 2 indicates
    a rejected neighborhood. This coverage proxy is not unique sheet area.
    """
    if volume.dtype != np.uint8 or volume.ndim != 3 or min(volume.shape) < 24:
        raise ValueError("Expected a 3D uint8 level-1 volume")
    base = _point(origin)
    axis = (
        base[:2] + np.array(volume.shape[::-1][:2]) - 0.5 if axis_xy is None else _point(axis_xy, 2)
    )
    plane = round((z - base[2] - 0.5) / 2)
    if not (5 <= plane < len(volume) - 5):
        raise ValueError("Sweep plane lies outside the input or near an edge")
    pitch = options.step
    with threads(options.workers):
        field = tensor(volume, workers=options.workers)
    seeds = candidates(volume, field, 6, plane, (axis - base[:2] - 0.5) / 2)
    cy, cx = np.rint(seeds[:, 1::-1]).astype(int).T
    used = np.zeros(volume.shape[1:], np.uint8)
    h, w = options.shape
    count = 0
    for i, row in enumerate(seeds[: max(15000, options.limit * 20)]):
        if used[cy[i], cx[i]]:
            continue
        state = march(
            volume,
            field,
            6,
            row[:3].copy(),
            row[3:6].copy(),
            h // 2,
            w // 2,
            pitch / 2,
            2.7,
            1.3,
            0.5,
        )
        mask, conf = quality(state, pitch)
        if conf < options.minimum:
            cv.circle(used, (int(cx[i]), int(cy[i])), 4, 2, -1)
            continue
        gain = paint(used, state[:, :, :3], plane, mask, pitch / 2, 2.15)
        if gain < max(80, options.width * 0.056):
            continue
        g = state[:, :, :3] * 2 + base + 0.5
        g[~mask] = -1
        yield Strip(i, row[:3] * 2 + base + 0.5, float(conf), int(gain), g.astype("f"))
        count += 1
        if count >= options.limit:
            break
        if (count in (1, 4, 10) or count % 25 == 0) and np.mean(used[cy, cx] == 1) > options.target:
            break


def _group(items, size):
    centers = np.array([item.seed[:2] for item in items])
    remaining = np.ones(len(items), bool)
    groups = []
    while remaining.any():
        ids = np.flatnonzero(remaining)
        first = ids[centers[ids, 1].argmin()]
        d = np.linalg.norm(centers[ids] - centers[first], axis=1)
        close = ids[d.argsort(kind="stable")[:size]]
        remaining[close] = False
        groups.append(close)
    return sorted(groups, key=lambda ids: -np.mean([items[k].quality for k in ids]))


def pack(items, path, options, *, group=4, details=None):
    """Batch nearby strips. The empty gap isolates each Reader input window."""
    dest = Path(path)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    if not items or type(group) is not int or not 1 <= group <= 8:
        raise ValueError("Expected at least one strip and 1 to 8 strips per side")
    h, w = options.shape
    gap = math.ceil(384 / options.step)
    shape = (group * (h - 1 + gap) - gap + 1, group * (w - 1 + gap) - gap + 1, 3)
    disk = math.prod(shape) * 4 * math.ceil(len(items) / (group * group))
    dest.parent.mkdir(exist_ok=True, parents=True)
    if disk + (64 << 20) > shutil.disk_usage(dest.parent).free:
        raise OSError("Insufficient space for the meshes")
    montages = {}
    meta = dict(details or {}, options=asdict(options), montages=montages)
    tmp = Path(tempfile.mkdtemp(dir=dest.parent, prefix=".strips-"))
    try:
        for i, ids in enumerate(_group(items, group**2)):
            grid = np.full(shape, -1, dtype="f")
            key = f"m{i:03d}"
            layouts = []
            for j, idx in enumerate(ids):
                item = items[idx]
                y = (j // group) * (h - 1 + gap)
                x = (j % group) * (w - 1 + gap)
                grid[y : y + h, x : x + w] = item.xyz
                layouts.append(
                    {
                        "id": int(idx),
                        "candidate": item.index,
                        "seed": item.seed.tolist(),
                        "quality": item.quality,
                        "new": item.painted,
                        "row0": y,
                        "col0": x,
                        "shape": [h, w],
                        "nvalid": int((item.xyz[:, :, 0] >= 0).sum()),
                    }
                )
            target = tmp / (key + ".npy")
            np.save(target, grid, allow_pickle=False)
            with target.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            montages[key] = {
                "step_vox": options.step,
                "grid_shape": list(shape),
                "windings": layouts,
                "sha256": digest,
            }
        (tmp / "layout.json").write_text(json.dumps(meta, indent=1, allow_nan=False) + "\n")
        tmp.rename(dest)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    return meta
