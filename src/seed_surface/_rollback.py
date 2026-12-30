"""Preserve complete surface geometry by withdrawing unsafe vertex moves."""

from __future__ import annotations

import math

import numpy as np

from . import _whole, render


def _mark(old, new, pitch, active, good, bad):
    """Mark both ends of each failed edge and all corners of each failed face."""
    a, b = old.astype(float), new.astype(float)
    for axis in (0, 1):
        start = np.diff(a, axis=axis)
        delta = np.diff(b, axis=axis) - start
        left, right = (np.s_[:-1, :], np.s_[1:, :]) if axis == 0 else (np.s_[:, :-1], np.s_[:, 1:])
        broken = good[left] & good[right] & ((delta * delta).sum(-1) > (start * start).sum(-1) / 16)
        bad[left] |= broken
        bad[right] |= broken
    broken = render._quads(new, pitch)[0] != active
    broken |= _whole._folds(a, b, active)
    if broken.any():
        bad[:-1, :-1] |= broken
        bad[:-1, 1:] |= broken
        bad[1:, :-1] |= broken
        bad[1:, 1:] |= broken


def _incident(indices, h, w):
    """Flat upper-left vertex indices of cells incident to this wave."""
    r, c = np.divmod(indices, w)
    return np.unique(
        np.concatenate(
            (
                indices[(r < h - 1) & (c < w - 1)],
                indices[(r > 0) & (c < w - 1)] - w,
                indices[(r < h - 1) & (c > 0)] - 1,
                indices[(r > 0) & (c > 0)] - w - 1,
            )
        )
    )


def _next(old, new, pitch, wave, active, good):
    """Pack 2x2 neighborhoods separated by rows of holes. Include inactive faces.

    A previously invalid quad may become renderable. Also, its edges may
    still carry constraints even if it never becomes renderable.
    """
    h, w = good.shape
    top = _incident(wave, h, w)
    touched = []
    offsets = np.array([[0, 1], [w, w + 1]])
    for start in range(0, len(top), 16384):
        cells = top[start : start + 16384]
        ix = cells[:, None, None] + offsets
        n = len(cells)
        x = np.full((3 * n, 2, 3), -1, dtype=np.float32)
        y = x.copy()
        x.reshape(n, 3, 2, 3)[:, :2] = old[ix]
        y.reshape(n, 3, 2, 3)[:, :2] = new[ix]
        present = np.zeros((3 * n, 2), bool)
        present.reshape(n, 3, 2)[:, :2] = good.ravel()[ix]
        keep = np.zeros((3 * n - 1, 1), bool)
        keep[::3, 0] = active[np.divmod(cells, w)]
        bad = np.zeros_like(present)
        _mark(x, y, pitch, keep, present, bad)
        bad &= (x != y).any(-1)
        touched.append(ix[bad.reshape(n, 3, 2)[:, :2]])
    return np.unique(np.concatenate(touched))


def move(fine, pitch, shape, displacement):
    """Return a safe grid after synchronous local rollback.

    Each output vertex is either its proposed position or its original
    position. A wave permanently restores at least one changed vertex.
    Only incident edges and cells can become unsafe on the next wave.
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
    active, good = _whole.quads(fine, pitch)
    if not active.any() or not (fine < size).all() or (fine[~good] != -1).any():
        raise ValueError("Expected an in-bounds surface with canonical holes")
    moved = np.add(fine, d, order="C")
    moved[~good] = -1
    if not np.isfinite(moved).all():
        raise ValueError("Nonfinite proposed vertex")
    changed = (moved != fine).any(-1)
    proposed = int(changed.sum())
    bad = good & (~(moved >= 0).all(-1) | ~(moved < size).all(-1) | ~(moved > 0).any(-1))
    for s in _whole.bands(*good.shape):
        _mark(fine[s], moved[s], pitch, active[s.start : s.stop - 1], good[s], bad[s])

    initial = int(bad.sum())
    old, new = fine.reshape(-1, 3), moved.reshape(-1, 3)
    wave = np.flatnonzero(bad & changed)
    rounds = reverted = 0
    while wave.size:
        reverted += len(wave)
        rounds += 1
        new[wave] = old[wave]
        wave = _next(old, new, pitch, wave, active, good)
    return moved, {
        "proposed_vertices": proposed,
        "initial_unsafe": initial,
        "reduced": reverted,
        "iterations": rounds,
        "fallback": 0 < proposed == reverted,
    }
