"""Find consistent placements of two TIFXYZ traces in the same native scan."""

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.spatial import cKDTree

from . import render
from ._bilinear import closest


def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1.e-20)


def _corners(field, ij):
    j, i = ij.T
    return np.stack((field[i, j], field[i, j+1], field[i+1, j], field[i+1, j+1]), 1).astype(float)


def _mix(c, uv):
    u, v = uv.T[:, :, None]
    return (1-v)*((1-u)*c[:, 0] + u*c[:, 1]) + v*((1-u)*c[:, 2] + u*c[:, 3])


def _number(x, low, high):
    if (isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating))
            or not low <= x <= high):
        raise ValueError(f"Expected a number between {low} and {high}")
    return float(x)


@dataclass
class _Hit:
    distance: np.ndarray
    xy: np.ndarray
    xyz: np.ndarray
    normal: np.ndarray
    clear: np.ndarray


@dataclass
class Match:
    """One row per renderable source cell in row-major order.

    xy is the target canvas address in pixels. Distances are native voxels.
    loop is the return error in source pixels (infinite when untested).
    face is +1 for the same depth order, -1 for reversed, zero for rejected.
    """

    distance: np.ndarray
    xy: np.ndarray
    dot: np.ndarray
    clear: np.ndarray
    initial: np.ndarray
    loop: np.ndarray
    face: np.ndarray

    @property
    def keep(self):
        return self.face != 0


@njit
def _choose(points, quads, cell, row, col, bound, pitch, gap):
    """Find the closest point. Flag distant grid branches before discarding any boxes."""
    best = np.full(len(points), np.inf)
    index = np.full(len(points), -1)
    coords = np.zeros((len(points), 2))
    clear = np.ones(len(points), np.bool_)
    for k in range(len(row)):
        i, j = row[k], col[k]
        if bound[k] > best[i] + 1.e-9:
            continue
        d, u, v = closest(points[i], quads[j])
        if d < best[i] or (d == best[i] and j < index[i]):
            best[i], index[i] = d, j
            coords[i, 0], coords[i, 1] = u, v
    for k in range(len(row)):
        i, j = row[k], col[k]
        ref = index[i]
        if not clear[i] or ref < 0:
            continue
        # Use the farthest corner of every box inside the broad search,
        # even if the true bilinear patch is slightly farther away.
        dx = abs(cell[ref, 0] - cell[j, 0] + coords[i, 0] - .5) + .5
        dy = abs(cell[ref, 1] - cell[j, 1] + coords[i, 1] - .5) + .5
        if (dx*dx + dy*dy) * pitch*pitch > gap*gap:
            clear[i] = False
    return best, index, coords, clear


class Grid:
    """Index full valid quads. Inputs must already use a common XYZ voxel frame."""

    def __init__(self, xyz, pitch, *, normal=None, origin=(0., 0.)):
        self.pitch = _number(pitch, .25, 256.)
        origin = np.asarray(origin, dtype=float)
        if origin.shape != (2,) or not np.isfinite(origin).all():
            raise ValueError("Expected a finite canvas origin in XY pixels")
        xyz = np.asarray(xyz)
        if (xyz.ndim != 3 or xyz.shape[2] != 3 or min(xyz.shape[:2]) < 2
                or xyz.dtype.kind not in 'fiu'):
            raise ValueError("Expected a grid of XYZ vertices")
        if xyz.dtype not in (np.float32, np.float64):
            xyz = xyz.astype(float)
        valid, good = render._quads(xyz, self.pitch)
        if not valid.any():
            raise ValueError("No renderable cells")
        if normal is None:
            normal = render._normals(xyz, good, 11.6 / self.pitch)
        else:
            normal = np.asarray(normal, dtype=float)
            if normal.shape != xyz.shape or not np.isfinite(normal[good]).all():
                raise ValueError("Expected one finite normal per vertex")
        self.shape = valid.shape
        self.ij = np.argwhere(valid)[:, ::-1].copy()
        self.xy = (self.ij + .5) * self.pitch + origin
        self._xy0 = self.ij * self.pitch + origin
        self._c = _corners(xyz, self.ij)
        self._n = _corners(normal, self.ij)
        self.normal = _unit(self._n.mean(1))
        self.mid = self._c.mean(1)
        self._tree = cKDTree(self.mid)
        self._rad = np.linalg.norm(self._c - self.mid[:, None], axis=2).max(1)
        self._lo, self._hi = self._c.min(1), self._c.max(1)
        a, b, c, d = self._c.transpose(1, 0, 2)
        self.area = .5 * (np.linalg.norm(np.cross(b-a, d-b), axis=1)
                          + np.linalg.norm(np.cross(d-c, c-a), axis=1))

    def _boxes(self, pts, radius):
        # Convex combinations cannot leave a sphere or axis-aligned box
        # enclosing all four corners. Bound even very crowded queries.
        reach = self._rad.max() + radius + 1.e-7
        sizes = self._tree.query_ball_point(pts, reach, return_length=True)
        if sizes.sum() > 1_000_000:
            if len(pts) == 1:
                raise ValueError("More than a million candidate cells at one scan point")
            cut = len(pts) // 2
            yield from self._boxes(pts[:cut], radius)
            yield from self._boxes(pts[cut:], radius)
            return
        hits = cKDTree(pts).sparse_distance_matrix(self._tree, reach, output_type="coo_matrix")
        mask = hits.data <= self._rad[hits.col] + radius + 1.e-7
        i, j = hits.row[mask], hits.col[mask]
        sep = np.maximum(0., np.maximum(self._lo[j] - pts[i], pts[i] - self._hi[j]))
        lower = (sep * sep).sum(1)
        keep = lower <= radius**2 + 1.e-7
        yield pts, i[keep], j[keep], lower[keep]

    def _project(self, points, radius, gap):
        n = len(points)
        result = _Hit(np.full(n, np.inf), np.full((n, 2), np.nan), np.full((n, 3), np.nan),
                      np.full((n, 3), np.nan), np.zeros(n, dtype=bool))
        base = 0
        for start in range(0, n, 4096):
            for batch, rows, cols, bound in self._boxes(points[start:start+4096], radius):
                d, idx, uv, safe = _choose(batch, self._c, self.ij, rows, cols, bound,
                                            self.pitch, gap)
                take = np.flatnonzero((d <= radius**2 + 1.e-9) & (idx >= 0))
                k = take + base
                cells = idx[take]
                result.distance[k] = np.sqrt(d[take])
                result.xy[k] = self._xy0[cells] + uv[take] * self.pitch
                result.xyz[k] = _mix(self._c[cells], uv[take])
                result.normal[k] = _unit(_mix(self._n[cells], uv[take]))
                result.clear[k] = safe[take]
                base += len(batch)
        return result


def compare(source, target, *, distance=4., radius=8., loop=2., cosine=.9, gap=64.):
    """Project every source cell center onto target, then project the hit back.

    The contact check is conservative and can reject real matches. A return
    test cannot distinguish two adjacent parallel sheets within tolerance.
    """
    radius = _number(radius, 1.e-5, 1.e4)
    distance = _number(distance, 0., radius)
    loop = _number(loop, 0., 1.e6)
    cosine = _number(cosine, 1.e-5, 1.)
    gap = _number(gap, np.sqrt(2.) * max(source.pitch, target.pitch), 1.e6)
    hit = target._project(source.mid, radius, gap)
    dot = np.clip((source.normal * hit.normal).sum(1), -1., 1.)
    idx = hit.clear & (hit.distance <= distance) & (np.abs(dot) >= cosine)
    back = source._project(hit.xyz[idx], radius, gap)
    returned = np.linalg.norm(back.xy - source.xy[idx], axis=1)
    consistent = (np.abs((back.normal * hit.normal[idx]).sum(1)) >= cosine)
    ok = (back.distance <= distance) & back.clear & (returned <= loop) & consistent
    error = np.full_like(dot, np.inf)
    error[idx] = np.where(np.isfinite(returned), returned, np.inf)
    face = np.zeros(len(dot), np.int8)
    face[idx] = np.where(ok, np.sign(dot[idx]), 0)
    return Match(hit.distance, hit.xy, dot, hit.clear, idx, error, face)
