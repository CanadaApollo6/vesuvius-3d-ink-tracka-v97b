"""Two-click same-winding paths in the plane of a CT viewer.

The path is monotone along the chord. Dynamic programming finds a minimum
cost path and, in a second pass, evaluates the best competing paths. An
accepted path is still a proposal for human review.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit
from scipy.ndimage import (
    gaussian_filter,
    gaussian_filter1d,
    map_coordinates,
    maximum_filter1d,
    minimum_filter1d,
    uniform_filter1d,
)

from .turns import FIELDS

CHANNELS = FIELDS + ("grad",)
MAX_PLANE = 4096


def segment(points):
    """Parameterize a transverse slice (same z) or a vertical cross section."""
    p = np.asarray(points, dtype=float)
    if p.shape != (2, 3) or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Expected two finite nonnegative XYZ points")
    d = p[1] - p[0]
    length = np.linalg.norm(d)
    if not 4 <= length <= MAX_PLANE:
        raise ValueError(f"Endpoints must be 4 to {MAX_PLANE} voxels apart")
    u = d / length
    v = np.cross(u, [0.0, 0.0, 1.0])
    if np.linalg.norm(v) < 1e-6:
        raise ValueError(
            "A vertical line does not uniquely define a slice. Change one XY position."
        )
    if abs(d[2]) > 0.02:
        v = np.cross(v, u)
    v /= np.linalg.norm(v)
    x = np.linspace(0, length, int(np.ceil(length)) + 1).astype("f")
    half = min(640, round(0.45 * length + 80))
    return {"clicks": p, "u": u, "v": v, "x": x, "y": np.arange(-half, half + 1, dtype="f")}


def _tile(out, source, scale, plane, sl, tl, nearest):
    """Split oblique windows before forming either a large XYZ array or its 3D bounding box."""
    x = plane["x"][sl]
    y = plane["y"][tl]
    u, v = plane["u"], plane["v"]
    origin = plane["clicks"][0]
    corners = (origin + x[[0, -1], None, None] * u + y[None, [0, -1], None] * v) / scale
    lo = np.maximum(0, np.floor(corners.min((0, 1))).astype(int) - 1)
    hi = np.minimum(source.shape[::-1], np.ceil(corners.max((0, 1))).astype(int) + 2)
    if np.any(lo >= hi):
        return
    if np.prod(hi - lo) > min(source.max_bytes, 240 << 20) or len(x) * len(y) > 1 << 20:
        if max(len(x), len(y)) <= 1:
            raise ValueError("Increase the byte limit per crop")
        split_x = len(x) >= len(y)
        a = sl if split_x else tl
        mid = (a.start + a.stop) // 2
        for b in [slice(a.start, mid), slice(mid, a.stop)]:
            _tile(out, source, scale, plane, b if split_x else sl, tl if split_x else b, nearest)
        return
    xyz = (origin + x[:, None, None] * u + y[None, :, None] * v) / scale
    crop = source.crop(lo, hi)
    out[sl, tl] = map_coordinates(
        crop,
        np.moveaxis((xyz - lo)[..., ::-1], -1, 0),
        order=0 if nearest else 1,
        mode="constant",
        cval=0,
    )


def sample_plane(stores, points):
    data = segment(points)
    n, m = len(data["x"]), len(data["y"])
    for name in CHANNELS:
        src, scale = stores[name]
        if np.any(data["clicks"] / scale >= np.array(src.shape[::-1])):
            raise ValueError(f"Endpoint outside the {name} volume")
        field = np.zeros((n, m), np.uint8)
        _tile(field, src, scale, data, slice(0, n), slice(0, m), name in ("nx", "ny"))
        data[name] = field
    return data


def _normalize(p):
    """Preserve local ridge contrast when one winding is dimmer than the next."""
    lo = minimum_filter1d(p, 19, axis=1)
    hi = maximum_filter1d(p, 19, axis=1)
    return ((p - lo + 0.06 * p) / (hi - lo + 0.06)).clip(0, 1)


def fields(a):
    """Smooth the projected normal dyad. Antipodal vectors give the same dyad."""
    u = a["u"]
    v = a["v"]
    x = (a["nx"].astype("f") - 128) / 127.0
    y = (a["ny"].astype("f") - 128) / 127.0
    z = np.sqrt(np.maximum(0, 1 - x * x - y * y))
    p = u[0] * x + u[1] * y + u[2] * z
    q = v[0] * x + v[1] * y + v[2] * z
    den = np.maximum(0.15, p * p + q * q)
    aa, ab, bb = [
        gaussian_filter(np.asarray(w / den, dtype="f"), 1.55) for w in (p * p, p * q, q * q)
    ]
    grad = gaussian_filter(a["grad"].astype("f") * (1.0 / 45), 2.0).clip(0.3, 2)
    maps = np.stack([a[k] for k in ["m7", "recto", "cos"]]).astype("f") / 255
    score = gaussian_filter(np.mean(maps, 0), 0.9)
    m7 = gaussian_filter(maps[0], 0.9)
    return aa, ab, bb, grad, score, m7, float(a["x"][1])


@njit(cache=True)
def _sweep(cost, aa, ab, bb, density, dx, weight, period, reach, start):
    """The graph is acyclic in chord coordinate. Penalize distance, darkness, and travel across the sheet normal."""
    _length, width = cost.shape
    center = width // 2
    curr = np.full(width, 1.0e15)
    curr[center + start] = 0
    parent = np.zeros((len(period), width), np.int8)
    energy = np.empty((len(period), width), np.float32)
    energy[0] = curr
    val = np.empty(width, np.float64)
    for mx in range(len(period) - 1):
        i = period[mx]
        j = period[mx + 1]
        dz = abs(j - i) * dx
        for v in range(width):
            val[v] = 1.0e15
        for dy in range(-reach, reach + 1):
            dist = math.sqrt(dz * dz + dy * dy)
            u = (j - i) * dx / dist
            v = dy / dist
            for x in range(max(-dy, 0), min(width - dy, width)):
                y = x + dy
                k = (i + j) // 2
                middle = (x + y) // 2
                c = 0.25 * (cost[i, x] + cost[j, y] + 2 * cost[k, middle])
                q = aa[k, middle] * u * u + 2 * ab[k, middle] * u * v + bb[k, middle] * v * v
                a = curr[x] + dist * (c + weight * q * density[k, middle])
                if a < val[y]:
                    val[y] = a
                    parent[mx + 1, y] = dy
        curr, val = val, curr
        energy[mx + 1] = curr
    return energy, parent


def _reconstruct(period, en, parent, end=None):
    width = parent.shape[1]
    mid = width // 2
    idx = (mid + end) if end is not None else np.argmin(en[-1])
    cost = en[-1, idx]
    position = np.zeros(len(period))
    for j in range(len(period) - 1, -1, -1):
        position[j] = idx - mid
        idx -= int(parent[j, idx])
    if period[-1] == 0:
        period, position = period[::-1], position[::-1]
    result = np.interp(np.arange(period[-1] + 1), period, position)
    z = gaussian_filter1d(result, 1.25, mode="nearest")
    z[0] = position[0]
    z[-1] = position[-1]
    return z, cost


def _crossing(aa, ab, bb, rho, dx, y):
    """Accumulate normal travel over 24 voxels. This is a warning, not a winding count."""
    i = np.arange(len(y))
    j = np.clip(np.round(y + aa.shape[1] // 2).astype(int), 0, aa.shape[1] - 1)
    b = bb[i, j]
    normal = ab[i, j] / np.sqrt(np.maximum(0.1, b)) * dx + np.sqrt(b) * np.gradient(y)
    dev = np.cumsum(normal * rho[i, j])
    k = min(len(dev) - 1, 24)
    return float(np.max(abs(dev[k:] - dev[:-k])))


def coordinates(plane, y):
    return plane["clicks"][0] + (plane["x"][:, None] * plane["u"] + y[:, None] * plane["v"])


def solve(plane, *, offsets=(0, 0), terms=None, kind="phase"):
    """Use integer offsets only for counterfactuals on an already sampled slice."""
    if terms is None:
        terms = fields(plane)
    aa, ab, bb, rho, p, m7, dx = terms
    n, width = p.shape
    mid = width // 2
    left, right = offsets
    if not all(isinstance(k, (int, np.integer)) and abs(k) < mid for k in (left, right)):
        raise ValueError("Endpoint offsets must lie inside the sampled band")
    if kind == "phase" or kind == "contrast":
        score = _normalize(p)
    elif kind == "m7":
        score = m7
    elif kind == "intensity":
        score = p
    else:
        raise ValueError("Unknown path energy")
    cost = 0.08 + (1 - score) ** 2
    weight = float(kind == "phase")
    period = np.r_[np.arange(0, n - 1, 2), n - 1]
    fw, parent = _sweep(cost, aa, ab, bb, rho, dx, weight, period, 5, left)
    bw, back = _sweep(cost, aa, ab, bb, rho, dx, weight, period[::-1], 5, right)
    y, total = _reconstruct(period, fw, parent, right)
    if total >= 1.0e14:
        raise ValueError("No path reaches this offset")
    a, _ = _reconstruct(period, fw, parent)
    b, _ = _reconstruct(period[::-1], bw, back)
    release = float(max(abs(a - y).max(), abs(b - y).max()))
    # At each station the sum of forward and reverse costs is the best
    # complete path constrained to pass through that station.
    outside = abs(y[period, None] + mid - np.arange(width)) >= 10
    gap = float((fw + bw[::-1] - total)[outside].min())
    center = score[np.arange(n), np.round(y + mid).astype(int)]
    weak = float(uniform_filter1d(center, min(32, n)).min())
    crossing = _crossing(aa, ab, bb, rho, dx, y)
    checks = {
        "short": n < 48,
        "edge": np.max(abs(y)) >= mid - 6,
        "release": release > 6,
        "alternative": gap < 6,
        "support": weak < 0.70,
        "crossing": crossing > 8,
    }
    flags = [k for k, v in checks.items() if v]
    path = coordinates(plane, y)
    path[[0, -1]] = plane["clicks"] + np.array(offsets)[:, None] * plane["v"]
    return {
        "path": path,
        "offset": y,
        "forward": coordinates(plane, a),
        "backward": coordinates(plane, b),
        "cost": float(total / n),
        "release": release,
        "gap": gap,
        "weak": weak,
        "crossing": crossing,
        "flags": flags,
        "accepted": not flags,
    }


def trace(stores, points):
    """Fix the lattice orientation so reversed clicks yield exactly reversed output."""
    points = segment(points)["clicks"]
    reverse = tuple(points[0]) > tuple(points[1])
    r = solve(sample_plane(stores, points[::-1] if reverse else points))
    if reverse:
        r["path"] = r["path"][::-1]
        r["forward"], r["backward"] = r["backward"][::-1], r["forward"][::-1]
        r["offset"] = r["offset"][::-1]
    return r


def sparse(path, step=24):
    """Keep both endpoints and points at most step voxels apart along the path."""
    distances = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    kept = [0]
    while kept[-1] < len(path) - 1:
        idx = np.searchsorted(distances, distances[kept[-1]] + step, side="right") - 1
        kept.append(max(kept[-1] + 1, idx))
    return path[kept]


def collection(records):
    groups = {}
    count = 0
    for name, r in records:
        if not r["accepted"]:
            continue
        pts = {}
        for xyz in sparse(r["path"]):
            count += 1
            pts[str(count)] = {"p": xyz.tolist(), "wind_a": None}
        groups[str(len(groups) + 1)] = {
            "name": str(name),
            "metadata": {"winding_is_absolute": False},
            "color": [0.08, 0.64, 0.57],
            "autoFillMode": 0,
            "autoFillConstant": 0.0,
            "points": pts,
        }
    return {"vc_pointcollections_json_version": "1", "collections": groups}
