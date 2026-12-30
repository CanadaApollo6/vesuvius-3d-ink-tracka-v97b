"""Sparse, compactly supported corrections on a rectangular grid with missing quads."""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from . import render


def vertices(cells):
    """Keep vertices of good quads, excluding contacts across just a corner."""
    a = np.pad(cells, 1)
    nw, ne, sw, se = a[:-1, :-1], a[:-1, 1:], a[1:, :-1], a[1:, 1:]
    pinch = (nw & se & ~(sw | ne)) | (ne & sw & ~(nw | se))
    return (nw | ne | sw | se) & ~pinch


@njit(cache=True)
def _nearest(valid, step):
    """One vertex nearest to each occupied tile's center, breaking ties in row order."""
    h, w = valid.shape
    out = np.empty((((h + step - 1) // step) * ((w + step - 1) // step), 2), np.int32)
    n = 0
    for i in range(0, h, step):
        for j in range(0, w, step):
            a, b = min(h, i + step), min(w, j + step)
            best = 2 * step**2 + 1
            for r in range(i, a):
                for c in range(j, b):
                    if not valid[r, c]:
                        continue
                    dist = (2 * r - i - a + 1) ** 2 + (2 * c - j - b + 1) ** 2
                    if dist < best:
                        out[n, 0], out[n, 1] = r, c
                        best = dist
            if best < 2 * step**2 + 1:
                n += 1
    return out[:n].copy()


def select(valid, minimum, budget):
    """Adapt the interval to the requested maximum number of CT pairs."""
    if (
        valid.ndim != 2
        or valid.dtype != bool
        or not valid.any()
        or type(minimum) is not int
        or minimum <= 0
        or type(budget) is not int
        or budget <= 0
    ):
        raise ValueError("Need eligible vertices, a positive interval and a control budget")
    step = max(minimum, math.ceil(math.sqrt(valid.sum() / budget)))
    while True:
        rc = _nearest(valid, step)
        if len(rc) <= budget:
            return rc, step
        step = min(max(valid.shape), max(step + 1, math.ceil(step * math.sqrt(len(rc) / budget))))


@njit(cache=True)
def _reliability(local, shift):
    """Same robust penalty as the rectangular fit, on reachable controls only."""
    if len(local) < 4:
        return 1.0
    center = np.empty(3)
    for j in range(3):
        center[j] = np.median(local[:, j])
    distances = np.sqrt(((local - center) ** 2).sum(axis=1))
    scale = max(1.5, 3 * np.median(distances))
    distance = np.linalg.norm(shift - center)
    if distance <= scale:
        return 1.0
    return (scale / distance) ** 4


@njit(cache=True)
def _distance(r, c, distance, y, x):
    # For a clear rectangle use Euclidean distance. Going around a hole
    # consumes the extra steps of the shortest path.
    dx, dy = abs(c - x), abs(r - y)
    return math.sqrt(dx * dx + dy * dy) + (distance - dx - dy)


@njit(cache=True)
def _accumulate(points, shifts, step, valid, row, col):
    """Bounded breadth-first walks. Every traversed edge belongs to a shared quad."""
    h, w = valid.shape
    field = np.zeros((h, w, 3), np.float32)
    support = np.zeros((h, w), np.float32)
    # Each visit increments grid L1 by at most one. All paths of interest
    # have length below 2 sqrt(2) intervals, so this bounds the queue.
    cap = min(h, 6 * step + 1) * min(w, 6 * step + 1)
    queue = np.empty((cap, 3), np.int32)
    seen = np.full((h, w), -1, np.int32)
    control = np.full((h, w), -1, np.int32)
    local = np.empty_like(shifts)
    for idx in range(len(points)):
        y, x = points[idx]
        control[y, x] = idx
    for idx in range(len(points)):
        y, x = points[idx]
        seen[y, x] = idx
        queue[0, 0], queue[0, 1], queue[0, 2] = y, x, 0
        head, tail = 0, 1
        n = 0
        while head < tail:
            r, c, distance = queue[head]
            head += 1
            k = control[r, c]
            if k >= 0 and _distance(r, c, distance, y, x) < 1.8 * step:
                local[n] = shifts[k]
                n += 1
            if distance >= 3 * step - 1:
                continue
            for direction in range(4):
                rr = r + (direction == 0) - (direction == 1)
                cc = c + (direction == 2) - (direction == 3)
                if (
                    rr < 0
                    or rr >= h
                    or cc < 0
                    or cc >= w
                    or seen[rr, cc] == idx
                    or not valid[rr, cc]
                ):
                    continue
                if rr != r:
                    if not row[min(r, rr), c]:
                        continue
                elif not col[r, min(c, cc)]:
                    continue
                seen[rr, cc] = idx
                queue[tail, 0], queue[tail, 1], queue[tail, 2] = rr, cc, distance + 1
                tail += 1
        scale = _reliability(local[:n], shifts[idx])
        for i in range(tail):
            r, c, distance = queue[i]
            radius = _distance(r, c, distance, y, x)
            if radius < 2 * step:
                weight = scale * (1 - (radius / (2 * step)) ** 2) ** 3
                support[r, c] += weight
                for j in range(3):
                    field[r, c, j] += weight * shifts[idx, j]
    for r in range(h):
        for c in range(w):
            for j in range(3):
                field[r, c, j] /= max(0.35, support[r, c])
    return field, support


def spread(cells, points, shifts, step):
    """Blend measured XYZ shifts and fade toward the public placement at weak support."""
    rc = np.asarray(points)
    d = np.asarray(shifts, float)
    if (
        cells.ndim != 2
        or cells.dtype != bool
        or type(step) is not int
        or not 1 <= step <= 65536
        or rc.ndim != 2
        or rc.shape[1] != 2
        or rc.dtype.kind not in "iu"
        or d.shape != (len(rc), 3)
        or not (np.abs(d) <= 16).all()
        or len(np.unique(rc, axis=0)) != len(rc)
        or not ((rc >= 0) & (rc <= cells.shape)).all()
    ):
        raise ValueError("Expected unique bounded controls and finite XYZ shifts")
    valid = vertices(cells)
    if not valid[tuple(rc.T)].all():
        raise ValueError("Control is outside paired quads or at a point contact")
    padded = np.pad(cells, 1)
    rows = padded[1:-1, :-1] | padded[1:-1, 1:]
    cols = padded[:-1, 1:-1] | padded[1:, 1:-1]
    return _accumulate(rc.astype(np.int32), d, step, valid, rows, cols)


def bands(height, width):
    """Partition cells into strips. Consecutive strips share a row of vertices."""
    rows = max(1, 131072 // width)
    for first in range(0, height - 1, rows):
        yield slice(first, min(first + rows + 1, height))


def quads(grid, pitch):
    cells = np.empty((grid.shape[0] - 1, grid.shape[1] - 1), bool)
    present = np.empty(grid.shape[:2], bool)
    for s in bands(*grid.shape[:2]):
        cells[s.start : s.stop - 1], present[s] = render._quads(grid[s], pitch)
    return cells, present


def _bad_edges(initial, moved, good, bad):
    actual = moved - initial
    for axis in (0, 1):
        a, b = (np.s_[:-1, :], np.s_[1:, :]) if axis == 0 else (np.s_[:, :-1], np.s_[:, 1:])
        err = np.linalg.norm(actual[a] - actual[b], axis=-1)
        size = np.linalg.norm(initial[a] - initial[b], axis=-1)
        invalid = good[a] & good[b] & (err > 0.25 * size)
        bad[a] |= invalid
        bad[b] |= invalid


def _folds(g, m, active):
    """Test every corner, including the other triangulation of a nonplanar quad."""

    def normal(p):
        return np.cross(p[:-1, 1:] - p[:-1, :-1], p[1:, :-1] - p[:-1, :-1])

    result = np.zeros_like(active)
    g, m = g.astype(float), m.astype(float)
    for row, col in ((1, 1), (-1, -1), (1, -1), (-1, 1)):
        s = np.s_[::row, ::col]
        a = normal(g[s])
        b = normal(m[s])
        result[s] |= (np.sum(a * b, axis=-1) <= 0) & (a != b).any(axis=-1)
    return result & active


def move(fine, pitch, shape, displacement):
    """Halve unsafe moves locally. Preserve the full renderable-quad mask.

    A stubborn violation fails closed to the original surface.
    """
    d = np.asarray(displacement, dtype=np.float32)
    size = np.asarray(shape)
    if (
        fine.dtype != np.float32
        or fine.ndim != 3
        or fine.shape[2] != 3
        or min(fine.shape[:2]) < 2
        or fine.shape != d.shape
        or not np.isfinite(d).all()
        or not math.isfinite(pitch)
        or pitch <= 0
        or not np.isfinite(fine).all()
        or size.shape != (3,)
        or size.dtype.kind not in "iu"
        or not (size > 0).all()
    ):
        raise ValueError("Invalid displacement or grid")
    size = size[::-1]
    active, good = quads(fine, pitch)
    if not active.any() or not (fine < size).all() or (fine[~good] != -1).any():
        raise ValueError("Expected an in-bounds surface with canonical holes")
    d = d.copy()
    d[~good] = 0
    attenuated = np.zeros(good.shape, bool)
    for iteration in range(16):
        m = fine + d
        bad = good & (~(m >= 0).all(-1) | ~(m < size).all(-1) | ~(m > 0).any(-1))
        for s in bands(*good.shape):
            _bad_edges(fine[s], m[s], good[s], bad[s])
            keep = active[s.start : s.stop - 1]
            broken = render._quads(m[s], pitch)[0] ^ keep
            broken |= _folds(fine[s], m[s], keep)
            if broken.any():
                for i, j in ((0, 0), (1, 0), (0, 1), (1, 1)):
                    bad[s][i : i + broken.shape[0], j : j + broken.shape[1]] |= broken
        if not bad.any():
            return m, {"reduced": int(attenuated.sum()), "iterations": iteration, "fallback": False}
        attenuated |= bad
        d[bad] *= 0.5 if iteration < 10 else 0
    return fine.copy(), {"reduced": int(attenuated.sum()), "iterations": 16, "fallback": True}
