"""Find additional crop-local layers using surface peaks missed by the main traces."""

import numpy as np
from numba import njit

from . import ct_geometry as geo


@njit(cache=True)
def _residual_peaks(profile, fitted, conf):
    depth = profile.shape[-1] // 2
    peaks = np.zeros(profile.shape, np.bool_)
    for y in range(len(profile)):
        for x in range(len(profile)):
            a = profile[y, x]
            for z in range(6, len(a) - 6):
                if a[z] >= .5 and a[z] >= a[z - 1] and a[z] > a[z + 1]:
                    peaks[y, x, z] = True
            for k in range(len(fitted)):
                if conf[k, y, x] < .0625:
                    continue
                t = depth + fitted[k, y, x]
                for z in range(max(0, int(np.ceil(t - 3.5))), min(len(a), int(np.floor(t + 3.5)) + 1)):
                    peaks[y, x, z] = False
    return peaks


@njit(cache=True)
def _seeds(peaks):
    """Order candidates by nearby unexplained peaks, diversifying over position and depth."""
    best = np.zeros((32, 3), np.int64)
    ranks = np.zeros(peaks.shape, np.float32)
    for y in range(4, 61, 4):
        for x in range(4, 61, 4):
            for z in range(6, 507):
                if not peaks[y, x, z]:
                    continue
                count = 0
                for r in range(y - 3, y + 4):
                    for c in range(x - 3, x + 4):
                        for t in range(z - 5, z + 6):
                            if peaks[r, c, t]:
                                count += 1
                                break
                if count >= 10:
                    ranks[y, x, z] = count - .0002 * ((y - 32)**2 + (x - 32)**2)
    for k in range(len(best)):
        score = 0.
        for y in range(4, 61, 4):
            for x in range(4, 61, 4):
                for z in range(6, 507):
                    if ranks[y, x, z] > score:
                        score = ranks[y, x, z]
                        best[k, 0] = y
                        best[k, 1] = x
                        best[k, 2] = z
        if not score:
            return best[:k]
        y, x, z = best[k]
        ranks[max(0, y - 14):y + 15, max(0, x - 14):x + 15, max(0, z - 6):z + 7] = 0
    return best


def _trace(profile, seeds):
    # Translate existing grow() so its central ray lands exactly at this peak.
    # Padding is guaranteed empty and never samples adjacent CT.
    h = np.empty((len(seeds), 65, 65), np.float32)
    v = np.empty_like(h)
    for i, (y, x, z) in enumerate(seeds):
        side = 65 + 2 * max(abs(y - 32), abs(x - 32))
        ay, ax = side // 2 - y, side // 2 - x
        slab = np.zeros((side, side, 513), np.float32)
        box = np.s_[ay:ay + 65, ax:ax + 65]
        slab[box] = profile
        a, w = geo.grow(slab, np.array([z], dtype=np.int64))
        h[i] = a[0][box] - 256
        v[i] = w[0][box]
    return h, v


@njit(cache=True)
def _select(peaks, fitted, conf):
    """Greedily maximize the number of newly covered sites on the 4-voxel lattice."""
    chosen = np.zeros(len(fitted), np.bool_)
    keep = np.zeros((min(len(fitted), 5), 2), np.int64)
    for step in range(len(keep)):
        winner = -1
        top = 47
        for k in range(len(fitted)):
            if chosen[k]:
                continue
            score = 0
            for y in range(65):
                for x in range(65):
                    if conf[k, y, x] < .25:
                        continue
                    t = fitted[k, y, x] + 256
                    for z in range(max(0, int(np.ceil(t - 2))), min(513, int(np.floor(t + 2)) + 1)):
                        if peaks[y, x, z]:
                            score += 1
                            break
            if score > top:
                top, winner = score, k
        if winner < 0:
            return keep[:step]
        keep[step, 0], keep[step, 1] = winner, top
        chosen[winner] = True
        for y in range(65):
            for x in range(65):
                if conf[winner, y, x] >= .0625:
                    t = fitted[winner, y, x] + 256
                    for z in range(max(0, int(np.ceil(t - 3.5))), min(513, int(np.floor(t + 3.5)) + 1)):
                        peaks[y, x, z] = False
    return keep


def additions(profile, h, v):
    """Return up to five extra raw traces, their confidence fields and incremental support counts."""
    if (profile.shape != (65, 65, 513) or h.ndim != 3 or h.shape[1:] != (65, 65)
            or h.shape != v.shape or not len(h) or not np.isfinite(h).all()
            or any(not np.isfinite(a).all() or a.min() < 0 or a.max() > 1 for a in (v, profile))):
        raise ValueError("Expected 256-cube profiles, traces and unit confidence")
    peaks = _residual_peaks(profile, geo.fit_planes(h, v, 4)[0], geo._smooth(v, 2.4))
    seeds = _seeds(peaks)
    if not len(seeds):
        return h[:0], v[:0], []
    extra, w = _trace(profile, seeds)
    order = _select(peaks, geo.fit_planes(extra, w, 4)[0], geo._smooth(w, 2.4))
    return extra[order[:, 0]], w[order[:, 0]], order[:, 1].tolist()
