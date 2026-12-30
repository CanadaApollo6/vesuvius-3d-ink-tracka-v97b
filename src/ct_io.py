"""Standalone Zarr v2 S3/local volume reader, tifxyz surface reader, and trilinear normal-band sampler."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from urllib.parse import urlsplit

import numcodecs
import numpy as np
import requests
import tifffile
from numba import get_num_threads, njit, prange, set_num_threads
from scipy import ndimage

GIB = 1 << 30


def _triple(values, kind):
    try:
        out = tuple(values)
    except TypeError:
        raise ValueError(f"Expected three integer {kind} values") from None
    if len(out) != 3 or not all(isinstance(x, (int, np.integer)) for x in out):
        raise ValueError(f"Expected three integer {kind} values")
    return tuple(map(int, out))


def _write_cache(path, content, reserve):
    if shutil.disk_usage(path.parent).free <= reserve + len(content):
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            out.write(hashlib.sha256(content).digest())
            out.write(content)
            out.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


class ChunkStore:
    """Read uint8 Zarr v2 arrays from public HTTPS/S3 or local directories."""

    def __init__(self, location, *, workers=8, cache=None, cache_bytes=4 * GIB, reserve_bytes=4 * GIB, max_bytes=12 * GIB):
        self.location = os.fspath(location).rstrip("/")
        self.remote = self.location.startswith(("https://", "http://"))
        if self.remote and (urlsplit(self.location).query or urlsplit(self.location).fragment):
            raise ValueError("Use a public Zarr array URL without query parameters or fragments")
        self.workers = workers
        self.max_bytes = max_bytes
        self.cache_dir = None
        self.cache_remaining = 0
        self.reserve_bytes = reserve_bytes
        self._state = threading.local()
        self._lock = threading.Lock()
        self.chunks_read = 0
        self.cache_hits = 0
        self.bytes_fetched = 0
        self.missing = 0
        if self.remote and cache is not None and cache_bytes:
            token = hashlib.sha256(self.location.encode()).hexdigest()
            self.cache_dir = Path(cache) / token
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self.cache_remaining = max(0, cache_bytes - sum(p.stat().st_size for p in self.cache_dir.glob("*.chunk")))
        info = json.loads(self._fetch(".zarray", 1 << 20))
        self.shape = _triple(info["shape"], "shape")
        self.chunks = _triple(info["chunks"], "chunk")
        self.separator = info.get("dimension_separator", ".")
        self._codec = numcodecs.get_codec(info["compressor"]) if info.get("compressor") else None

    def _fetch(self, key, limit):
        if not self.remote:
            path = Path(self.location) / key
            if not path.exists():
                if key == ".zarray":
                    raise FileNotFoundError(path)
                return None
            return path.read_bytes()
        if not hasattr(self._state, "session"):
            self._state.session = requests.Session()
        for attempt in range(4):
            try:
                with self._state.session.get(f"{self.location}/{key}", stream=True, timeout=(10, 45)) as response:
                    if response.status_code == 404 and key != ".zarray":
                        error = next(response.iter_content(65536), b"")
                        if b"<Code>NoSuchKey</Code>" in error:
                            return None
                    response.raise_for_status()
                    body = bytearray()
                    for piece in response.iter_content(1 << 18):
                        if len(body) + len(piece) > limit:
                            raise ValueError(f"Oversized Zarr chunk {key}")
                        body.extend(piece)
                    if not body:
                        raise OSError(f"Empty response for Zarr chunk {key}")
                    with self._lock:
                        self.bytes_fetched += len(body)
                    return bytes(body)
            except (requests.HTTPError, OSError):
                if attempt == 3:
                    raise
                time.sleep(0.5 * 2**attempt)
        raise AssertionError("unreachable")

    def chunk(self, idx):
        idx = _triple(idx, "index")
        with self._lock:
            self.chunks_read += 1
        key = self.separator.join(map(str, idx))
        size = math.prod(self.chunks)
        path = None
        content = None
        if self.cache_dir:
            path = self.cache_dir / (key.replace("/", ".") + ".chunk")
            if path.exists():
                cached = path.read_bytes()
                if len(cached) >= 32 and hashlib.sha256(cached[32:]).digest() == cached[:32]:
                    content = cached[32:]
                    with self._lock:
                        self.cache_hits += 1
        if content is None:
            content = self._fetch(key, 2 * size + 65536)
            if content is None:
                with self._lock:
                    self.missing += 1
                return None
            save = path is not None
        else:
            save = False
        raw = self._codec.decode(content) if self._codec else content
        a = np.frombuffer(raw, np.uint8).reshape(self.chunks)
        if save:
            with self._lock:
                save = self.cache_remaining >= len(content) + 32
                if save:
                    self.cache_remaining -= len(content) + 32
            if save:
                _write_cache(path, content, self.reserve_bytes)
        return a


@contextlib.contextmanager
def threads(workers: int):
    prev = get_num_threads()
    set_num_threads(max(1, min(workers, os.cpu_count() or 1)))
    try:
        yield
    finally:
        set_num_threads(prev)


def read_surface(path: Path | str):
    path = Path(path)
    meta = json.loads((path / "meta.json").read_bytes())
    scale = np.asarray(meta.get("scale"), dtype=float)
    pitch = round(1.0 / float(scale[0]))
    if not (1 <= pitch <= 128 and np.allclose(scale, 1.0 / pitch, rtol=1e-4)):
        raise ValueError(f"Expected isotropic integer-step tifxyz grid, got scale={scale}")
    g = np.stack([tifffile.imread(path / (k + ".tif")) for k in "xyz"], axis=-1)
    return np.ascontiguousarray(g, dtype=np.float32), pitch, meta


def _quads(g, pitch):
    good = np.isfinite(g).all(2) & (g >= 0).all(2) & (g > 0).any(2)
    cells = good[:-1, :-1] & good[:-1, 1:] & good[1:, :-1] & good[1:, 1:]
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
                hi[k] = min(lookup.shape[2 - k], (math.floor(max(a, b, c, d) + depth) + 1) // step[k] + 1)
            for z in range(lo[2], hi[2]):
                for y in range(lo[1], hi[1]):
                    for x in range(lo[0], hi[0]):
                        lookup[z, y, x] = 0


def _blocks(grid, mask, volume, depth):
    counts = tuple((n + c - 1) // c for n, c in zip(volume.shape, volume.chunks))
    lookup = np.full(counts, -1, dtype=np.int32)
    _indices(grid, mask, lookup, *volume.chunks, depth)
    idx = np.argwhere(lookup == 0)
    lookup[tuple(idx.T)] = np.arange(len(idx), dtype=np.int32)
    return lookup, idx


def _pieces(grid, mask, volume, depth, block_bytes):
    capacity = block_bytes // math.prod(volume.chunks)

    def split(i, j, h, w):
        keep = mask[i : i + h, j : j + w]
        if not keep.any():
            return
        part = np.s_[i : i + h + 1, j : j + w + 1]
        lookup, keys = _blocks(grid[part], keep, volume, depth)
        if len(keys) <= capacity:
            yield part, keep, lookup, keys
            return
        del lookup, keys
        if h >= w:
            yield from split(i, j, h // 2, w)
            yield from split(i + h // 2, j, h - h // 2, w)
        else:
            yield from split(i, j, h, w // 2)
            yield from split(i, j + w // 2, h, w - w // 2)

    yield from split(0, 0, *mask.shape)


def _load(volume, keys):
    data = np.empty((len(keys), *volume.chunks), np.uint8)

    def read(i):
        v = volume.chunk(keys[i])
        data[i] = v if v is not None else 0

    with ThreadPoolExecutor(volume.workers) as executor:
        for _ in executor.map(read, range(len(keys))):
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
            xx = _voxel(data, ix, i, y0, z0) * (1 - a) + _voxel(data, ix, min(i + 1, shape[2] - 1), y0, z0) * a
            v += xx * (b if dy else 1 - b) * (c if dz else 1 - c)
    return v


@njit(cache=True, inline="always")
def _interp(g, i, j, k, a, b):
    return ((1 - a) * g[i, j, k] + a * g[i, j + 1, k]) * (1 - b) + ((1 - a) * g[i + 1, j, k] + a * g[i + 1, j + 1, k]) * b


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
                out[k, iy, x] = int(0.5 + _trilinear(data, ix, shape, u - d * nu, v - d * nv, z - d * nz))


def sample(source: ChunkStore, xyz, pitch, *, band=11, blur=11.6 / 4, workers=8, block_bytes=4 * GIB):
    g = np.ascontiguousarray(xyz, dtype="f")
    mask, good = _quads(g, pitch)
    normals = _normals(g, good, blur)
    result = np.zeros((2 * band + 1, (g.shape[0] - 1) * pitch, (g.shape[1] - 1) * pitch), dtype=np.uint8)
    depths = np.arange(-band, band + 1)
    with threads(workers):
        for part, keep, lookup, keys in _pieces(g, mask, source, band, block_bytes):
            data = _load(source, keys)
            i, j = part[0].start, part[1].start
            h, w = keep.shape
            where = result[:, i * pitch : (i + h) * pitch, j * pitch : (j + w) * pitch]
            _raster(g[part], normals[part], keep, lookup, data, pitch, depths, source.shape, where)
            del data, lookup, keys
    return result
