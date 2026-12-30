"""Bounded random reads from Vesuvius Zarr v2 arrays.

The public arrays are sparse. Only an affirmative NoSuchKey response means
a missing chunk on S3. A transport error must never turn into blank papyrus.
"""

from __future__ import annotations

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
    """Cache writes are optional. Skip one if the disk is at its reserve."""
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
    """One level of a uint8 volume. Inputs are XYZ bounds. Arrays are ZYX.

    The optional cache holds only chunks this instance reads. It is isolated
    by dataset URL and fills up to a per-array budget. The default is no cache.
    """

    def __init__(
        self,
        location,
        *,
        workers=4,
        cache=None,
        cache_bytes=2 * GIB,
        reserve_bytes=8 * GIB,
        max_bytes=12 * GIB,
    ):
        self.location = os.fspath(location).rstrip("/")
        self.remote = self.location.startswith(("https://", "http://"))
        if self.remote and (urlsplit(self.location).query or urlsplit(self.location).fragment):
            raise ValueError("Use a public Zarr array URL without query parameters or fragments")
        if workers < 1 or workers > 64 or min(cache_bytes, reserve_bytes, max_bytes) < 0:
            raise ValueError("Invalid worker count or byte budget")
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
            self.cache_remaining = max(
                0, cache_bytes - sum(p.stat().st_size for p in self.cache_dir.glob("*.chunk"))
            )
        info = json.loads(self._fetch(".zarray", 1 << 20))
        for key, allowed in {
            "zarr_format": (2,),
            "dtype": ("|u1", "<u1"),
            "order": ("C",),
            "filters": (None, []),
            "fill_value": (0,),
            "dimension_separator": (".", "/"),
        }.items():
            actual = info.get(key, "." if key == "dimension_separator" else None)
            if actual not in allowed:
                raise ValueError(f"Unsupported Zarr {key} {actual!r}")
        self.shape = _triple(info["shape"], "shape")
        self.chunks = _triple(info["chunks"], "chunk")
        if min(*self.shape, *self.chunks) <= 0 or math.prod(self.chunks) > 256 * (1 << 20):
            raise ValueError("Wrong shape or excessive chunk size")
        self.separator = info.get("dimension_separator", ".")
        self._codec = numcodecs.get_codec(info["compressor"]) if info["compressor"] else None

    def _fetch(self, key, limit):
        if not self.remote:
            try:
                path = Path(self.location) / key
                if path.stat().st_size > limit:
                    raise ValueError(f"Oversized Zarr chunk {key}")
                return path.read_bytes()
            except FileNotFoundError:
                if key == ".zarray":
                    raise
                return None
        if not hasattr(self._state, "session"):
            self._state.session = requests.Session()
        for attempt in range(4):
            try:
                with self._state.session.get(
                    f"{self.location}/{key}", stream=True, timeout=(8, 45)
                ) as response:
                    status = response.status_code
                    if status == 404 and key != ".zarray":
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
                    etag = response.headers.get("ETag", "").strip('"')
                    if (
                        len(etag) == 32
                        and hashlib.md5(body, usedforsecurity=False).hexdigest() != etag
                    ):
                        raise OSError(f"Checksum mismatch for Zarr chunk {key}")
                    with self._lock:
                        self.bytes_fetched += len(body)
                    return bytes(body)
            except requests.HTTPError as e:
                if e.response.status_code not in (408, 429, 500, 502, 503, 504) or attempt == 3:
                    raise
            except OSError:
                if attempt == 3:
                    raise
            time.sleep(0.5 * 2**attempt)
        raise AssertionError("unreachable")

    def chunk(self, idx):
        """Read one stored chunk by ZYX index, including its edge padding."""
        idx = _triple(idx, "index")
        if any(i < 0 or i * d >= s for i, d, s in zip(idx, self.chunks, self.shape)):
            raise IndexError(idx)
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
        try:
            raw = self._codec.decode(content) if self._codec else content
            a = np.frombuffer(raw, np.uint8).reshape(self.chunks)
        except (ValueError, RuntimeError, TypeError) as exc:
            raise ValueError(f"Invalid Zarr chunk {key}") from exc
        if save:
            with self._lock:
                save = self.cache_remaining >= len(content) + 32
                if save:
                    self.cache_remaining -= len(content) + 32
            if save:
                _write_cache(path, content, self.reserve_bytes)
        return a

    def blocks(self, start, stop):
        spans = []
        for lo, hi, extent, step in zip(reversed(start), reversed(stop), self.shape, self.chunks):
            first, end = max(0, lo), min(hi, extent)
            if first >= end:
                return iter(())
            spans.append(range(first // step, (end + step - 1) // step))
        return product(*spans)

    def crop(self, start, stop):
        """Read a half-open XYZ box, padding positions outside the volume with zero."""
        start = _triple(start, "start")
        stop = _triple(stop, "stop")
        shape = tuple(b - a for a, b in zip(start[::-1], stop[::-1]))
        if min(shape) <= 0:
            raise ValueError("Empty or inverted crop")
        if math.prod(shape) > self.max_bytes:
            raise MemoryError(
                f"Requested {math.prod(shape) / GIB:.2f} GiB, crop budget is {self.max_bytes / GIB:.2f} GiB"
            )
        out = np.zeros(shape, np.uint8)
        a = np.array(start[::-1])
        b = np.array(stop[::-1])

        def copy(idx):
            block = self.chunk(idx)
            if block is None:
                return
            origin = np.multiply(idx, self.chunks)
            lo = np.maximum(a, origin)
            hi = np.minimum(np.minimum(b, origin + self.chunks), self.shape)
            out[tuple(map(slice, lo - a, hi - a))] = block[
                tuple(map(slice, lo - origin, hi - origin))
            ]

        with ThreadPoolExecutor(self.workers) as pool:
            for _ in pool.map(copy, self.blocks(start, stop)):
                pass
        return out


def catalog():
    return json.loads(Path(__file__).with_name("volumes.json").read_text())
