"""Sample native-resolution layers from CT, fetching only the intersected blocks."""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile
from numba import njit, prange
from scipy import ndimage

from .tracer import threads, valid_cells
from .volume import GIB, ChunkStore


def read_surface(path, *, fractional=False):
    """Read an isotropic tifxyz mesh. Only coordinate transfer accepts fractional pitch."""
    path = Path(path)
    scale = np.asarray(json.loads((path / "meta.json").read_bytes()).get("scale"), dtype=float)
    if scale.shape != (2,) or not np.isfinite(scale).all() or min(scale) <= 0:
        raise ValueError("Expected two finite, positive tifxyz scales")
    pitch = 1 / float(scale[0])
    if not math.isfinite(pitch) or not math.isclose(*scale, rel_tol=1e-5):
        raise ValueError("Expected an isotropic tifxyz grid")
    if not fractional:
        pitch = round(pitch)
        if not (1 <= pitch <= 128 and np.allclose(scale, 1 / pitch)):
            raise ValueError("Expected an isotropic tifxyz grid with an integral step")
    g = np.stack([tifffile.imread(path / (k + ".tif")) for k in "xyz"], axis=-1)
    if g.ndim != 3:
        raise ValueError("Expected one two-dimensional TIFF per component")
    return np.ascontiguousarray(g, dtype=np.float32), pitch


def _quads(g, pitch):
    good = np.isfinite(g).all(2) & (g >= 0).all(2) & (g > 0).any(2)
    cells = valid_cells(good)
    a, b, c, d = g[:-1, :-1], g[:-1, 1:], g[1:, :-1], g[1:, 1:]
    for u, v in ((a, b), (a, c), (b, d), (c, d), (a, d), (b, c)):
        cells &= np.linalg.norm(u - v, axis=2) < 2.7 * pitch
    return cells, good


def _normals(xyz, good, blur):
    g = xyz
    if not good.all():
        idx = ndimage.distance_transform_edt(~good, return_distances=False, return_indices=True)
        g = g[tuple(idx)]
    smooth = ndimage.gaussian_filter(g.astype("d"), (blur, blur, 0), mode="nearest")
    n = np.cross(np.gradient(smooth, axis=1), np.gradient(smooth, axis=0))
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)
    return n


@njit(cache=True)
def _indices(xyz, mask, lookup, cz, cy, cx, depth):
    # Every bilinear coordinate lies between the extrema of its four corners.
    # Expand by the maximum normal displacement plus the upper linear sample.
    step = (cx, cy, cz)
    for i in range(mask.shape[0]):
        for j in range(mask.shape[1]):
            if not mask[i, j]:
                continue
            lo = np.empty(3, np.int64)
            hi = np.empty(3, np.int64)
            for k in range(3):
                a, b = xyz[i, j, k], xyz[i, j + 1, k]
                c, d = xyz[i + 1, j, k], xyz[i + 1, j + 1, k]
                lo[k] = max(0, math.floor(min(a, b, c, d) - depth) // step[k])
                hi[k] = min(
                    lookup.shape[2 - k], (math.floor(max(a, b, c, d) + depth) + 1) // step[k] + 1
                )
            for z in range(lo[2], hi[2]):
                for y in range(lo[1], hi[1]):
                    for x in range(lo[0], hi[0]):
                        lookup[z, y, x] = 0


def blocks(grid, mask, volume, depth):
    counts = tuple((n + c - 1) // c for n, c in zip(volume.shape, volume.chunks))
    if math.prod(counts) > 16_000_000:
        raise MemoryError("More than 16 million source blocks in volume")
    lookup = np.full(counts, -1, dtype=np.int32)
    _indices(grid, mask, lookup, *volume.chunks, depth)
    idx = np.argwhere(lookup == 0)
    lookup[tuple(idx.T)] = np.arange(len(idx), dtype=np.int32)
    return lookup, idx


def _pieces(grid, mask, volume, depth, block_bytes):
    """Split the raster until each piece fits its required decoded chunks."""
    capacity = block_bytes // math.prod(volume.chunks)

    def split(i, j, h, w):
        keep = mask[i : i + h, j : j + w]
        if not keep.any():
            return
        part = np.s_[i : i + h + 1, j : j + w + 1]
        lookup, keys = blocks(grid[part], keep, volume, depth)
        if len(keys) <= capacity:
            yield part, keep, lookup, keys
            return
        if h == 1 and w == 1:
            raise MemoryError("The block budget cannot render a single cell")
        del lookup, keys
        if h >= w:
            yield from split(i, j, h // 2, w)
            yield from split(i + h // 2, j, h - h // 2, w)
        else:
            yield from split(i, j, h, w // 2)
            yield from split(i, j + w // 2, h, w - w // 2)

    yield from split(0, 0, *mask.shape)


def _load(volume, keys, lookup, pool):
    if pool is None:
        data = np.empty((len(keys), *volume.chunks), np.uint8)
        reads = enumerate(range(len(keys)))
    else:
        data, reads = pool.assign(keys, lookup)

    def read(pair):
        i, slot = pair
        v = volume.chunk(keys[i])
        data[slot] = v if v is not None else 0

    with ThreadPoolExecutor(volume.workers) as executor:
        for _ in executor.map(read, reads):
            pass
    return data


@njit(cache=True, inline="always")
def _voxel(data, ix, x, y, z):
    cz, cy, cx = data.shape[1:]
    j = ix[z // cz, y // cy, x // cx]
    if j < 0:
        return 0.0
    return float(data[j, z % cz, y % cy, x % cx])


@njit(cache=True, inline="always")
def _trilinear(data, ix, shape, x, y, z):
    if x < 0 or y < 0 or z < 0 or x > shape[2] - 1 or y > shape[1] - 1 or z > shape[0] - 1:
        return 0.0
    i, j, k = int(x), int(y), int(z)
    a, b, c = x - i, y - j, z - k
    cz, cy, cx = data.shape[1:]
    ii, jj, kk = i % cx, j % cy, k % cz
    if ii + 1 < cx and jj + 1 < cy and kk + 1 < cz:
        ind = ix[k // cz, j // cy, i // cx]
        if ind < 0:
            return 0.0
        l0 = ((1 - a) * data[ind, kk, jj, ii] + a * data[ind, kk, jj, ii + 1]) * (1 - b) + (
            (1 - a) * data[ind, kk, jj + 1, ii] + a * data[ind, kk, jj + 1, ii + 1]
        ) * b
        l1 = ((1 - a) * data[ind, kk + 1, jj, ii] + a * data[ind, kk + 1, jj, ii + 1]) * (1 - b) + (
            (1 - a) * data[ind, kk + 1, jj + 1, ii] + a * data[ind, kk + 1, jj + 1, ii + 1]
        ) * b
        return l0 * (1 - c) + l1 * c
    v = 0.0
    for dz in range(2):
        for dy in range(2):
            z0 = min(k + dz, shape[0] - 1)
            y0 = min(j + dy, shape[1] - 1)
            xx = (
                _voxel(data, ix, i, y0, z0) * (1 - a)
                + _voxel(data, ix, min(i + 1, shape[2] - 1), y0, z0) * a
            )
            v += xx * (b if dy else 1 - b) * (c if dz else 1 - c)
    return v


@njit(cache=True, inline="always")
def _interp(g, i, j, k, a, b):
    return ((1 - a) * g[i, j, k] + a * g[i, j + 1, k]) * (1 - b) + (
        (1 - a) * g[i + 1, j, k] + a * g[i + 1, j + 1, k]
    ) * b


@njit(cache=True, parallel=True)
def _raster(xyz, n, mask, ix, data, pitch, depths, shape, out):
    h, w = mask.shape
    for iy in prange(h * pitch):
        i = iy // pitch
        b = (iy % pitch) / pitch
        for x in range(w * pitch):
            j = x // pitch
            if not mask[i, j]:
                continue
            a = (x % pitch) / pitch
            u = _interp(xyz, i, j, 0, a, b)
            v = _interp(xyz, i, j, 1, a, b)
            z = _interp(xyz, i, j, 2, a, b)
            nu = _interp(n, i, j, 0, a, b)
            nv = _interp(n, i, j, 1, a, b)
            nz = _interp(n, i, j, 2, a, b)
            norm = (nu * nu + nv * nv + nz * nz) ** 0.5
            if norm < 0.01:
                continue
            for k in range(len(depths)):
                d = depths[k] / norm
                out[k, iy, x] = int(
                    0.5 + _trilinear(data, ix, shape, u - d * nu, v - d * nv, z - d * nz)
                )


def sample(
    source: ChunkStore,
    xyz,
    pitch,
    *,
    band=8,
    reverse=False,
    blur=0.7,
    workers=4,
    block_bytes=4 * GIB,
    max_output=3 * GIB,
    _pool=None,
):
    """Return an odd uint8 depth × height × width stack in Reader depth order.

    The first layer lies on the side of the column-cross-row normal. Reverse
    changes layer order. No interpolation is performed across missing corners.
    The block budget applies to live decoded CT chunks, not the output stack.
    """
    if (
        not isinstance(pitch, int)
        or not 1 <= pitch <= 128
        or not isinstance(band, int)
        or not 0 <= band <= 128
    ):
        raise ValueError("Invalid pitch or sampling depth")
    if not math.isfinite(blur) or blur < 0 or blur > 16 or not 1 <= workers <= 64:
        raise ValueError("Invalid smoothing or thread count")
    if xyz.ndim != 3 or xyz.shape[2] != 3 or min(xyz.shape[:2]) < 2:
        raise ValueError("Expected an H x W x 3 surface grid")
    shape = (2 * band + 1, (xyz.shape[0] - 1) * pitch, (xyz.shape[1] - 1) * pitch)
    if math.prod(shape) > max_output or block_bytes < math.prod(source.chunks):
        raise MemoryError("Cannot fit layer stack or a CT chunk within the specified limits")
    g = np.ascontiguousarray(xyz, dtype="f")
    mask, good = _quads(g, pitch)
    if not mask.any():
        raise ValueError("Surface contains no usable cells")
    normals = _normals(g, good, blur)
    result = np.zeros(shape, dtype=np.uint8)
    depths = np.arange(-band, band + 1) * (-1 if reverse else 1)

    with threads(workers):
        for part, keep, lookup, keys in _pieces(g, mask, source, band, block_bytes):
            data = _load(source, keys, lookup, _pool)
            i, j = part[0].start, part[1].start
            h, w = keep.shape
            where = result[:, i * pitch : (i + h) * pitch, j * pitch : (j + w) * pitch]
            _raster(g[part], normals[part], keep, lookup, data, pitch, depths, source.shape, where)
            del data, lookup, keys
    return result
