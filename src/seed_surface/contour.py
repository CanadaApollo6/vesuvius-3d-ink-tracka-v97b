"""Extract one connected section from an unwrapped winding field.

For a target fractional phase, the level sets of radius minus azimuth
modulo one are candidate cross-sections of the recto. Handle the atan2 cut
on each edge. A second contour at half a turn would follow the wrong surface.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates

from .field import STEP, WindingField


def calibrate(field: WindingField, xyz):
    """Estimate the common recto phase and concentration from XYZ ridge samples."""
    q = np.asarray(xyz)
    if q.ndim != 2 or q.shape[1] != 3 or not len(q):
        raise ValueError("Expected at least one XYZ observation")
    moment = 0j
    for i in range(0, len(q), 262144):
        points = q[i : i + 262144]
        turns = field.sample(points) - field.axis.phase(points)
        moment += np.exp(2j * np.pi * turns).sum()
    if abs(moment) < len(q) * 1e-7:
        raise ValueError("No coherent phase signal")
    return float(np.angle(moment) / (2 * np.pi)), float(abs(moment) / len(q))


@njit(cache=True)
def _walk(offset, axis, x, y, side, limit):
    """Enter the neighboring cell, exit via its only other crossed edge."""
    height, width = offset.shape[1:]
    start_axis, start_x, start_y = axis, x, y
    path = []
    closed = False
    for _ in range(limit):
        frac = offset[axis, y, x]
        path.append((x + (1 - axis) * frac, y + axis * frac))
        # Horizontal edges start on the left, vertical edges at the top.
        col = x + (side - 1) * axis
        row = y + (side - 1) * (1 - axis)
        if col < 0 or col >= width - 1 or row < 0 or row >= height - 1:
            break
        # Top, right, bottom, left. At a saddle we stop before the ambiguity.
        entry = (0 if side else 2) if axis == 0 else (3 if side else 1)
        other = -1
        for w in range(4):
            j, i = row + int(w == 2), col + int(w == 1)
            if w != entry and offset[w % 2, j, i] >= 0:
                if other != -1:
                    other = -2
                    break
                other = w
        if other < 0:
            break
        axis = other % 2
        x = col + int(other == 1)
        y = row + int(other == 2)
        side = int(other == 1 or other == 2)
        if x == start_x and y == start_y and axis == start_axis:
            closed = True
            break
    return np.asarray(path), closed


class CrossingGrid:
    """Periodic marching squares on one regular XY plane in fit voxels."""

    def __init__(self, phase, target, origin, step, *, radius=None):
        phase = np.asarray(phase, dtype=float)
        self.origin = np.asarray(origin, dtype=float)
        if (
            phase.ndim != 2
            or min(phase.shape) < 2
            or not np.isfinite(phase).all()
            or self.origin.shape != (2,)
            or not np.isfinite(self.origin).all()
            or not np.isfinite(target)
            or not np.isfinite(step)
            or step <= 0
        ):
            raise ValueError("Invalid phase, origin, target or step")
        if radius is not None and (radius.shape != phase.shape or not np.isfinite(radius).all()):
            raise ValueError("Radius and phase must share a finite grid")
        self.step = float(step)
        fraction = (phase - target) % 1
        # A tiny negative value modulo one can round up to exactly one.
        fraction[fraction >= 1] = 0
        self.offset = np.full((2, *phase.shape), -1, dtype=np.float32)
        for axis in (0, 1):
            change = np.diff(phase, axis=1 - axis)
            if radius is None:
                change -= np.rint(change)
            else:
                # Unwrap only the azimuth, leaving a steep radial gradient detectable.
                change -= np.rint(change - np.diff(radius, axis=1 - axis))
            start = fraction[: change.shape[0], : change.shape[1]]
            # Use the same canonical fraction at both ends of every edge.
            # Reconstructing the end by addition can disagree at a vertex
            # shared with an edge that was rounded to the periodic seam.
            stop = fraction[axis:, 1 - axis :]
            hit = (abs(stop - start) > 0.5) & (abs(change) < 0.5)
            view = self.offset[axis, : change.shape[0], : change.shape[1]]
            a, b = start[hit], stop[hit]
            before = np.minimum(a, 1.0 - a)
            after = np.minimum(b, 1.0 - b)
            view[hit] = before / (before + after)
        self.edges = np.nonzero(self.offset >= 0)
        a, j, i = self.edges
        s = self.offset[self.edges]
        self.points = self.origin + self.step * np.column_stack((i + (1 - a) * s, j + a * s))

    def nearest(self, seed_xy, *, limit=2000000):
        """Follow the component nearest this seed, in both directions."""
        seed = np.asarray(seed_xy, dtype=float)
        if (
            seed.shape != (2,)
            or not np.isfinite(seed).all()
            or not isinstance(limit, int)
            or limit < 1
        ):
            raise ValueError("Expected one XY seed and a positive point limit")
        if not len(self.points):
            raise ValueError("No winding crosses this plane")
        dx, dy = (self.points - seed).T
        index = np.argmin(dx * dx + dy * dy)
        axis, y, x = (int(t[index]) for t in self.edges)
        a, closed = _walk(self.offset, axis, x, y, 0, limit)
        if closed:
            line = np.vstack((a, a[0]))
        else:
            b, _ = _walk(self.offset, axis, x, y, 1, limit)
            line = np.vstack((a[:0:-1], b))
        return self.origin + self.step * line


def plane(field: WindingField, z, target, step=2):
    """Interpolate radius before subtracting the exact signed azimuth."""
    if not np.isfinite(z) or not field.box[2] <= z < field.box[5]:
        raise ValueError("Slice outside the winding field")
    if not isinstance(step, int) or step < 1 or STEP % step:
        raise ValueError("The sampling step must divide the field grid spacing")
    z0, y0, x0 = field.origin
    k = np.clip((z - z0) / STEP, 0, len(field.turns) - 1)
    i = min(int(k), len(field.turns) - 2)
    t = k - i
    scale = STEP // step
    h, w = field.turns.shape[1:]
    if (h - 1) * (w - 1) * scale * scale > 16_000_000:
        raise MemoryError("Sample a smaller box or use a coarser step")
    q = (1 - t) * field.turns[i] + t * field.turns[i + 1]
    y = np.arange((h - 1) * scale)[:, None] / scale
    x = np.arange((w - 1) * scale)[None, :] / scale
    r = map_coordinates(q, np.broadcast_arrays(y, x), order=1)
    cy, cx = field.axis.center(z)
    theta = field.axis.sign * np.arctan2(y * STEP + y0 - cy, x * STEP + x0 - cx) / (2 * math.pi)
    return CrossingGrid(r - theta, target, (x0, y0), step, radius=r)


def resample(line, seed_xy, *, step=4.0, extent=30000.0):
    """Uniform arc length with zero at the closest sampled point to the seed."""
    points = np.asarray(line, float)
    seed = np.asarray(seed_xy, float)
    if (
        points.ndim != 2
        or points.shape[1] != 2
        or not len(points)
        or seed.shape != (2,)
        or not np.isfinite(points).all()
        or not np.isfinite(seed).all()
        or not np.isfinite([step, extent]).all()
        or step <= 0
        or extent < 0
    ):
        raise ValueError("Expected a finite XY polyline and seed, and a positive step")
    i = np.argmin(np.sum((points - seed) ** 2, axis=1))
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    d -= d[i]
    first = math.ceil(max(d[0], -extent) / step)
    last = math.floor(min(d[-1], extent) / step)
    if last - first > 2_000_000:
        raise MemoryError("Resampling exceeds two million steps")
    s = np.arange(first, last + 1) * step
    return np.column_stack([np.interp(s, d, p) for p in points.T])


def refine(line, mask, origin):
    """A small shift toward nearby recto support, bounded by 3.6 voxels."""
    q = np.asarray(line, float)
    a = np.asarray(mask, np.float32)
    xy = np.asarray(origin, float)
    if (
        q.ndim != 2
        or q.shape[1] != 2
        or not np.isfinite(q).all()
        or a.ndim != 2
        or not a.size
        or xy.shape != (2,)
        or not np.isfinite(xy).all()
        or not np.isfinite(a).all()
        or a.min() < 0
        or a.max() > 1
    ):
        raise ValueError("Expected an XY path, a 2D recto probability map and the XY origin")
    if len(q) < 2:
        return q.copy()
    tangent = np.gradient(gaussian_filter1d(q, 1.7, axis=0), axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1.0e-4)
    normal = np.stack((-tangent[:, 1], tangent[:, 0]), axis=1)
    density = gaussian_filter(a, 1.35)
    displacements = np.arange(-6.0, 7.0)
    prior = np.exp(-0.5 * (displacements / 3) ** 2)
    shifts = np.empty(len(q))
    for j in range(0, len(q), 32768):
        part = slice(j, j + 32768)
        candidates = q[part, None, :] - xy + normal[part, None, :] * displacements[None, :, None]
        weights = map_coordinates(density, candidates.transpose(2, 0, 1)[::-1], order=1) * prior
        shifts[part] = (weights @ displacements) / (np.maximum(1.0, weights.sum(1)) + 0.6)
    return q + normal * (gaussian_filter1d(shifts, 1.2) * 0.6)[:, None]
