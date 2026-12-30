"""Coupled sheet reconstruction in coordinates normal to a local surface.

One profile per surface node. Each profile contains a sequence of m7 peaks.
The order constraint applies to positions in a profile. It does not preclude
a fold of the coordinate system away from the seeds. Check the exported meshes.
All positions in this module are in level-1 samples.
"""

import heapq
import math

import numpy as np
from numba import njit, prange
from scipy import ndimage as ndi

from . import _field, _metric


@njit(cache=True)
def intensity(volume, point):
    x, y, z = point
    if (
        min(point) < 0
        or x >= volume.shape[2] - 1
        or y >= volume.shape[1] - 1
        or z >= volume.shape[0] - 1
    ):
        return 0.0
    i, j, k = int(z), int(y), int(x)
    dz, dy, dx = z - i, y - j, x - k
    value = 0.0
    for a in range(2):
        for b in range(2):
            val = volume[i + a, j + b, k] * (1 - dx) + dx * volume[i + a, j + b, k + 1]
            value += val * (dy if b else 1.0 - dy) * (dz if a else 1.0 - dz)
    return value / 255.0


@njit(cache=True, parallel=True)
def _profiles(volume, tensor, grid, normal, mask, radius):
    """Follow the local normal using four-sample midpoint integration."""
    h, w = grid.shape[:2]
    size = radius * 2 + 1
    xyz = np.zeros((h, w, size, 3), np.float32)
    support = np.zeros((h, w, size), np.float32)
    hop = 4
    for i in prange(h):
        for j in range(w):
            if not mask[i, j]:
                continue
            p = grid[i, j].astype(np.float64)
            xyz[i, j, radius] = p
            support[i, j, radius] = intensity(volume, p)
            for sign in [-1, 1]:
                p = grid[i, j].astype(np.float64)
                n = normal[i, j].astype(np.float64)
                for k in range(0, radius, hop):
                    estimate, confidence = _field.guide(tensor, 6, p + n * (sign * hop * 0.5), n)
                    weight = (
                        min(0.93, max(0.0, (confidence - 0.37) * 4.2))
                        if _field.dot(estimate, n) > 0.72
                        else 0.0
                    )
                    n = _field.unit(n * (1.0 - weight) + estimate * weight)
                    delta = n * sign
                    for offset in range(min(hop, radius - k)):
                        p += delta
                        idx = radius + sign * (k + offset + 1)
                        xyz[i, j, idx] = p
                        support[i, j, idx] = intensity(volume, p)
    return xyz, support


def profiles(volume, tensor, grid, origin, radius):
    valid = grid[:, :, 0] >= 0
    # Nearest fill is used for the normal estimate only. Invalid samples stay masked.
    near = ndi.distance_transform_edt(~valid, return_indices=True, return_distances=False)
    positions = (grid[tuple(near)] - origin - 0.5) * 0.5
    dx, dy = _metric.gradients(_metric.gauss(positions, 2.2))
    normal = _metric.normalize(np.cross(dx, dy))
    xyz, support = _profiles(volume, tensor, positions, normal, valid, radius)
    return xyz, support, valid


def _velocity(support):
    """Slope of a peak in profile coordinates, estimated from the local structure tensor."""
    sm = ndi.gaussian_filter(support, (0.65, 0.65, 1.0))

    def smooth(x):
        return ndi.gaussian_filter(x, (1.28, 1.28, 2.8), truncate=2.7)

    d = np.gradient(sm, axis=2)
    dd = smooth(d * d)

    def flow(axis):
        u = np.gradient(sm, axis=axis)
        uu = smooth(u * u)
        du = smooth(d * u)
        den = dd - uu + np.sqrt((dd - uu) ** 2 + 4 * du**2)
        return np.clip(-2 * du / (den + 0.00022), -3.5, 3.5)

    return flow(1), flow(0)


@njit(cache=True, inline="always")
def _sample(row, x):
    i = min(max(0, int(x)), len(row) - 2)
    a = min(1.0, max(0.0, x - i))
    return row[i] * (1.0 - a) + row[i + 1] * a


@njit(cache=True)
def project_order(x, gap, lo, hi):
    """Least-squares projection onto feasible ordered depths in linear time.

    Subtracting a ramp turns the minimum gap into ordinary isotonic regression.
    Merge adjacent blocks with decreasing means, clamp, then restore the ramp.
    """
    n = len(x)
    if hi - lo < (n - 1) * gap:
        raise ValueError("The depth profile is too short for the requested separation")
    mean = np.empty(n, np.float64)
    end = np.empty(n, np.int32)
    j = 0
    for i in range(n):
        mean[j] = x[i] - gap * i
        end[j] = i + 1
        j += 1
        while j > 1 and mean[j - 2] > mean[j - 1]:
            start = end[j - 3] if j >= 3 else 0
            mean[j - 2] = (
                mean[j - 2] * (end[j - 2] - start) + mean[j - 1] * (end[j - 1] - end[j - 2])
            ) / (end[j - 1] - start)
            end[j - 2] = end[j - 1]
            j -= 1
    k = 0
    for b in range(j):
        value = min(max(mean[b], lo), hi - (n - 1) * gap)
        for i in range(k, end[b]):
            x[i] = value + gap * i
        k = end[b]


@njit(cache=True)
def _pull(x, data, sigma):
    """Damped center of mass about the predicted depth."""
    mass = total = 0.0
    denom = 1.0 / (2 * sigma * sigma)
    for k in range(max(0, int(x) - 5), min(len(data), int(x) + 7)):
        d = k - x
        weight = (data[k] * data[k]) * math.exp(-d * d * denom)
        total += weight * d
        mass += weight
    return total / (mass + 0.032)


@njit(cache=True)
def _move(dx, dy, i, j, r, c, t):
    """Transport depth t from (r,c) to a four-connected neighbor (i,j)."""
    if j != c:
        de = (j - c) * _sample(dx[r, c], t)
        return t + 0.5 * (de + (j - c) * _sample(dx[i, j], t + de))
    de = (i - r) * _sample(dy[r, c], t)
    return t + 0.5 * (de + (i - r) * _sample(dy[i, j], t + de))


@njit(cache=True)
def _propagate(dx, dy, signal, mask, seed, gap):
    """Visit low-risk crossings first, moving the complete ordered group at once.

    The path cost depends on the depths carried into the cell. This is a greedy
    best-first approximation with a single retained hypothesis per grid point.
    """
    h, w, d = signal.shape
    count = len(seed)
    y0, x0 = h // 2, w // 2
    depth = np.zeros((h, w, count), np.float32)
    proposed = np.empty(count, np.float64)
    predicted = np.empty(count, np.float64)
    depth[y0, x0] = seed
    done = np.zeros((h, w), np.bool_)
    cost = np.full((h, w), np.inf)
    cost[y0, x0] = 0.0
    queue = [(0.0, y0, x0)]
    travel = 0.02
    while len(queue):
        here, i, j = heapq.heappop(queue)
        if done[i, j]:
            continue
        done[i, j] = True
        for r, c in ((i - 1, j), (i + 1, j), (i, j + 1), (i, j - 1)):
            if r < 0 or c < 0 or r >= h or c >= w or not mask[r, c] or done[r, c]:
                continue
            if cost[r, c] < here + travel:
                continue
            for k in range(count):
                t = _move(dx, dy, r, c, i, j, depth[i, j, k])
                predicted[k] = t
                proposed[k] = t + _pull(t, signal[r, c], 1.12)
            project_order(proposed, gap, 1.0, d - 2.0)
            risk = worst = 0.0
            for k in range(count):
                lack = max(0.0, 1.0 - _sample(signal[r, c], proposed[k]) / 0.59)
                shift = proposed[k] - predicted[k]
                delta = proposed[k] - depth[i, j, k]
                loss = 0.28 * (shift * shift + 0.045 * delta * delta) + lack * lack
                risk += loss
                worst = max(worst, loss)
            distance = here + (travel + risk / count + 0.18 * worst)
            if distance < cost[r, c]:
                cost[r, c] = distance
                depth[r, c] = proposed
                heapq.heappush(queue, (distance, r, c))
    return depth


@njit(cache=True, parallel=True)
def _relax(dx, dy, signal, mask, prior, gap):
    """Re-estimate depth from all four directions, keeping the seed fixed."""
    h, w, count = prior.shape
    out = prior.copy()
    for row in prange(h):
        i = np.int64(row)
        for j in range(w):
            if not mask[i, j] or (i == h // 2 and j == w // 2):
                continue
            v = out[i, j]
            v[:] = 0.0
            used = 0
            for r, c in ((i - 1, j), (i + 1, j), (i, j + 1), (i, j - 1)):
                if r < 0 or c < 0 or r >= h or c >= w or not mask[r, c] or prior[r, c, 0] <= 0:
                    continue
                used += 1
                for k in range(count):
                    v[k] += _move(dx, dy, i, j, r, c, prior[r, c, k])
            if not used:
                continue
            for k in range(count):
                t = v[k] / used
                if prior[i, j, 0] > 0:
                    t = 0.21 * prior[i, j, k] + 0.79 * t
                v[k] = t + 0.52 * _pull(t, signal[i, j], 0.98)
            project_order(v, gap, 1.0, signal.shape[2] - 2.0)
    return out


def depths(support, valid, seeds, gap):
    """Return continuous profile indices for every winding and grid node."""
    dx, dy = _velocity(support)
    signal = ndi.gaussian_filter(support, (0.5, 0.5, 0.46))
    u = _propagate(dx, dy, signal, valid, seeds, gap)
    for _ in range(10):
        u = _relax(dx, dy, signal, valid, u, gap)
    return u
