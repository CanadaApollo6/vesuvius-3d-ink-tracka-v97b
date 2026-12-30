"""Extract planar recto tracks from a four-voxel surface prediction slab.

There is no thinning of a pooled mask. The Hessian locates the centre of
each bright stripe. Link close, mutually tangent ridges first, then bridge
short gaps between aligned, supported fragments. A wider ridge or sudden
turn can indicate contact with another winding. The default mode splits
there before converting the tracks to the integer grid for spiral fitting.
"""

from __future__ import annotations

import itertools
import math

import cv2 as cv
import numpy as np
from numba import njit
from scipy.spatial import cKDTree


@njit(cache=True)
def _detect(s):
    """Find subpixel ridges using curvature and a Newton step normal to the sheet."""
    h, w = s.shape
    a = np.empty((h * w // 2 + 1, 4), "f")
    loc = np.full((h, w), -1, "i")
    n = 0
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            z = s[y, x]
            if z < 0.165:
                continue
            xx = s[y, x + 1] + s[y, x - 1] - 2 * z
            yy = s[y + 1, x] + s[y - 1, x] - 2 * z
            if xx + yy > -0.02:
                continue
            xy = 0.25 * (s[y + 1, x + 1] - s[y - 1, x + 1] + s[y - 1, x - 1] - s[y + 1, x - 1])
            lam = 0.5 * (xx + yy - math.sqrt((xx - yy) ** 2 + 4 * xy * xy))
            if lam > -0.027 or xx + yy - lam < 0.42 * lam:
                continue
            if xx < yy:
                nx = lam - yy
                ny = xy
            else:
                nx = xy
                ny = lam - xx
            norm = math.sqrt(nx * nx + ny * ny)
            if norm < 1.0e-7:
                continue
            nx /= norm
            ny /= norm
            step = (
                -0.5 * ((s[y, x + 1] - s[y, x - 1]) * nx + (s[y + 1, x] - s[y - 1, x]) * ny) / lam
            )
            if abs(nx * step) > 0.51 or abs(ny * step) > 0.51:
                continue
            if n == len(a):
                raise ValueError("Excessive number of ridge candidates in the slab")
            a[n, 0] = x + nx * step
            a[n, 1] = y + ny * step
            a[n, 2] = -ny
            a[n, 3] = nx
            loc[y, x] = n
            n += 1
    return a[:n].copy(), loc


@njit(cache=True)
def _neighbors(a, loc):
    """Select a reciprocal continuation in either tangent direction. No branching."""
    h, w = loc.shape
    other = np.full((len(a), 2), -1, "i")
    for i in range(len(a)):
        x, y, u, v = a[i]
        best0 = 1.0e9
        best1 = 1.0e9
        for row in range(max(0, round(y) - 3), min(h, round(y) + 4)):
            for k in range(max(0, round(x) - 3), min(w, round(x) + 4)):
                j = loc[row, k]
                if j < 0 or i == j:
                    continue
                xx, yy, uu, vv = a[j]
                dx = xx - x
                dy = yy - y
                d2 = dx * dx + dy * dy
                if d2 > 10 or d2 < 0.04:
                    continue
                c = dx * u + dy * v
                e = dx * uu + dy * vv
                if c * c < 0.55 * d2 or e * e < 0.55 * d2:
                    continue
                if abs(u * uu + v * vv) < 0.73:
                    continue
                cost = d2 + 4 * (2 * d2 - c * c - e * e)
                if c < 0:
                    if cost < best0:
                        best0 = cost
                        other[i, 0] = j
                elif cost < best1:
                    best1 = cost
                    other[i, 1] = j
    for i in range(len(a)):
        for u in range(2):
            j = other[i, u]
            if j >= 0 and other[j, 0] != i and other[j, 1] != i:
                other[i, u] = -1
    return other


@njit(cache=True)
def _chains(a, b, minimum):
    xy = np.empty((len(a), 2), "f")
    sizes = np.zeros(len(a) + 1, "i")
    visited = np.zeros(len(a), "?")
    ix = 0
    count = 0
    for loop in range(2):
        for i in range(len(a)):
            if visited[i]:
                continue
            if loop == 0 and min(b[i, 0], b[i, 1]) >= 0:
                continue
            j = i
            while j >= 0 and not visited[j]:
                visited[j] = True
                xy[ix, 0] = a[j, 0]
                xy[ix, 1] = a[j, 1]
                ix += 1
                j0 = b[j, 0]
                j1 = b[j, 1]
                j = j0 if j0 >= 0 and not visited[j0] else j1
            if ix - sizes[count] >= minimum:
                count += 1
                sizes[count] = ix
            else:
                ix = sizes[count]
    return xy[:ix].copy(), sizes[: count + 1].copy()


def _cut(a, b, n):
    p, i = _chains(a, b, n)
    return [p[j:k] for j, k in itertools.pairwise(i)]


def _bridge(traces):
    """Join one pair at a time, in order of increasing tangent mismatch and gap."""
    maxdist, ang, disp, span = 12, 0.87, 2.0, 7
    if not traces:
        return []
    ends = np.stack([q[[0, -1]] for q in traces]).reshape(-1, 2)
    v = np.stack(
        [q[[0, -1]] - q[[min(span, len(q) - 1), max(0, len(q) - 1 - span)]] for q in traces]
    ).reshape(-1, 2)
    v /= np.maximum(1e-7, np.linalg.norm(v, axis=1, keepdims=True))
    i, j = cKDTree(ends).query_pairs(maxdist, output_type="ndarray").T
    d = ends[j] - ends[i]
    r = np.maximum(np.linalg.norm(d, axis=1), 0.01)
    c = (d * v[i]).sum(1) / r
    e = -(d * v[j]).sum(1) / r
    g = -(v[i] * v[j]).sum(1)
    u = v[i] - v[j]
    delta = abs(u[:, 0] * d[:, 1] - u[:, 1] * d[:, 0]) * 0.5
    score = 0.45 * r + 6 * (2 - c - e) + 4 * (1 - g) + delta
    angle = ang - 0.6 / (r + 1)
    val = (c >= angle) & (e >= angle) & (g > 0.48) & (i // 2 != j // 2) & (delta < disp)
    order = np.nonzero(val)[0]
    order = order[score[order].argsort(kind="stable")]
    nexts = np.full(2 * len(traces), -1, "i")
    for k in order:
        if nexts[i[k]] < 0 and nexts[j[k]] < 0:
            nexts[i[k]] = j[k]
            nexts[j[k]] = i[k]
    tracks = []
    seen = set()
    for x in np.r_[np.nonzero(nexts < 0)[0], np.arange(len(nexts))]:
        if x // 2 in seen:
            continue
        chain = []
        while x >= 0 and x // 2 not in seen:
            chain.append(traces[x // 2][::-1] if x % 2 else traces[x // 2])
            seen.add(x // 2)
            x = nexts[x ^ 1]
        tracks.append(np.vstack(chain))
    return tracks


def _sample(trace, spacing):
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(trace.astype("d"), axis=0), axis=1))]
    arc = np.arange(0, s[-1], spacing)
    return np.column_stack([np.interp(arc, s, axis) for axis in trace.T]).astype("f")


def _split(traces, mask):
    lengths = np.array([len(v) for v in traces])
    boundaries = np.cumsum(lengths)
    points = np.vstack(traces)
    starts = np.r_[True, ~mask[:-1]]
    stops = np.r_[~mask[1:], True]
    starts[boundaries[:-1]] = True
    stops[boundaries - 1] = True
    return [
        points[a : b + 1]
        for a, b in zip(np.flatnonzero(starts & mask), np.flatnonzero(stops & mask), strict=True)
        if b - a >= 7
    ]


def _cut_contacts(plane, traces):
    """Reject high local width (>5.1 occupied pixels) or a rapid change in direction."""
    pts = np.vstack(traces)
    start = np.repeat(np.cumsum([0] + [len(a) for a in traces[:-1]]), [len(a) for a in traces])
    stop = start + np.repeat([len(a) - 1 for a in traces], [len(a) for a in traces])
    j = np.arange(len(pts))
    prev = pts[np.maximum(start, j - 2)]
    follow = pts[np.minimum(stop, j + 2)]
    tangent = follow - prev
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-7)
    n = tangent[:, ::-1] * [-1, 1]
    a = pts - prev
    b = follow - pts
    cos = (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-9)
    cos[(j == start) | (j == stop)] = 1.0
    # Duplicate the endpoint when averaging the turn, never sample another trace.
    bend = (cos[np.maximum(j - 1, start)] + cos + cos[np.minimum(j + 1, stop)]) / 3.0
    # Remap accepts at most 32766 rows. Keep temporary maps small on large slices.
    width = np.empty(len(pts), "f")
    for k in range(0, len(pts), 16384):
        a = pts[k : k + 16384]
        xy = a[:, None] + n[k : k + 16384, None] * np.arange(-4, 5)[None, :, None]
        width[k : k + len(a)] = cv.remap(plane, xy.astype("f"), None, cv.INTER_LINEAR).sum(1)
    return _split(traces, (bend > 0.98) & (width < 5.1))


def trace_ridges(slab: np.ndarray, mode: str = "balanced") -> list[np.ndarray]:
    """Return ordered XY polylines with 4-pixel spacing on a DYX slab.

    The four consecutive planes use zero for background, positive for recto.
    In complete mode the output also includes paths through wide or bent ridges.
    """
    if mode not in ("balanced", "complete"):
        raise ValueError("Expected balanced or complete mode")
    if slab.ndim != 3 or slab.shape[0] != 4 or min(slab.shape[1:]) < 4:
        raise ValueError("Expected a 4 × height × width recto slab")
    if max(slab.shape[1:]) >= 32767:
        raise ValueError("Use an in-plane window smaller than 32767 on each axis")
    plane = (slab > 0).mean(axis=0, dtype=np.float32)
    if not plane.any():
        return []
    blurred = cv.GaussianBlur(plane, (0, 0), 1.45)
    a, loc = _detect(blurred)
    neighbors = _neighbors(a, loc)
    del loc, blurred
    curves = _bridge(_cut(a, neighbors, 7))
    paths = [_sample(q, 4.0) for q in curves if len(q) >= 32]
    paths = [p for p in paths if len(p) >= 8]
    if mode == "complete" or not paths:
        return paths
    return _cut_contacts(plane, paths)


@njit(cache=True)
def _raster(path, width, height):
    # Adjacent samples are at most 4 pixels apart. Densify before rounding
    # so a whole grid crossing cannot fall between consecutive samples.
    result = np.empty((len(path) * 4, 2), np.int32)
    k = 0
    for j in range(1, len(path)):
        for t in range(0 if j == 1 else 1, 5):
            x = path[j - 1, 0] + 0.25 * t * (path[j, 0] - path[j - 1, 0])
            y = path[j - 1, 1] + 0.25 * t * (path[j, 1] - path[j - 1, 1])
            px = min(2 * int((x + 1) / 2), 2 * ((width - 1) // 2))
            py = min(2 * int((y + 1) / 2), 2 * ((height - 1) // 2))
            if not k or result[k - 1, 0] != py or result[k - 1, 1] != px:
                result[k, 0] = py
                result[k, 1] = px
                k += 1
    return result[:k].copy()


def voxel_tracks(
    slab: np.ndarray, axis: int, origin=(0, 0, 0), mode="balanced"
) -> list[np.ndarray]:
    """Convert a ZYX slab into integer ZYX tracks compatible with Villa.

    The slice is anchored two voxels into the slab. Coordinates in both
    other directions lie on the same two-voxel grid for exact crossings.
    """
    if axis not in (0, 1, 2):
        raise ValueError("Invalid slab axis")
    origin = np.asarray(origin)
    if (
        origin.shape != (3,)
        or origin.dtype.kind not in "iu"
        or np.any(origin < 0)
        or np.any(origin % 2)
        or np.any(origin > np.iinfo("i").max - np.asarray(slab.shape))
    ):
        raise ValueError("Expected an even nonnegative ZYX origin within int32 bounds")
    view = np.moveaxis(slab, axis, 0)
    curves = trace_ridges(view, mode)
    remaining = [n for n in range(3) if n != axis]
    tracks = []
    for curve in curves:
        points = _raster(curve, view.shape[2], view.shape[1])
        if len(points) < 10:
            continue
        track = np.empty((len(points), 3), np.int32)
        track[:, axis] = 2
        track[:, remaining] = points
        track += origin.astype(np.int32)
        tracks.append(track)
    return tracks
