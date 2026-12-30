"""Trace a recto surface from a single click, without consulting an ink model."""

from __future__ import annotations

import json
import math
import shutil
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numba
import numpy as np
import tifffile

from . import _field, _metric
from .packed import PackedMask
from .volume import ChunkStore


@dataclass(frozen=True)
class TraceOptions:
    """All three lengths are in native CT voxels. The fitted grid has an odd shape."""

    width: int = 3400
    height: int = 1800
    step: int = 10
    pixel_um: float = 8.64
    workers: int = 4

    def __post_init__(self):
        if not all(isinstance(d, int) for d in (self.step, self.width, self.height, self.workers)):
            raise ValueError("Grid and worker counts must be integers")
        if not (6 <= self.step <= 16 and 1 <= self.workers <= 64):
            raise ValueError("Expected a step of 6 to 16 voxels and 1 to 64 workers")
        if min(self.width, self.height) < 8 * self.step:
            raise ValueError("A patch must span at least eight steps along each dimension")
        if math.prod(self.shape) > 1500000:
            raise ValueError("More than 1.5 million vertices. Reduce the extent or increase step")
        if not math.isfinite(self.pixel_um) or self.pixel_um <= 0:
            raise ValueError("Invalid CT voxel size")

    @property
    def shape(self):
        return tuple(2 * (n // (2 * self.step)) + 1 for n in (self.height, self.width))


def valid_cells(valid):
    return valid[1:, 1:] & valid[1:, :-1] & valid[:-1, 1:] & valid[:-1, :-1]


class Sampling(Protocol):
    """Mesh pitch and physical size of one voxel in the exported frame."""

    @property
    def step(self) -> int: ...

    @property
    def pixel_um(self) -> float: ...


@dataclass
class Surface:
    xyz: np.ndarray
    options: Sampling
    seed: tuple[float, ...]
    details: dict = field(default_factory=dict)

    @property
    def valid(self):
        return (self.xyz >= 0).all(axis=-1) & np.isfinite(self.xyz).all(axis=-1)

    @property
    def area_cm2(self):
        mask = valid_cells(self.valid)
        a, b, c, d = (
            self.xyz[y : y + len(mask), x : x + mask.shape[1]][mask]
            for x, y in ((0, 0), (1, 0), (0, 1), (1, 1))
        )
        twice = np.linalg.norm(np.cross(b - a, c - a), axis=-1) + np.linalg.norm(
            np.cross(d - c, d - b), axis=-1
        )
        return float(twice.sum(dtype="d")) * 0.5 * (self.options.pixel_um / 10000) ** 2

    def metadata(self, name):
        mask = valid_cells(self.valid)
        if not mask.any():
            raise ValueError("No valid cells")
        points = self.xyz[self.valid]
        _, strain, edge, area, _, _ = _metric.stats(self.xyz, self.options.step)
        return {
            "format": "tifxyz",
            "type": "seg",
            "name": name,
            "uuid": name,
            "scale": [1.0 / self.options.step] * 2,
            "bbox": [points.min(0).tolist(), points.max(0).tolist()],
            "area_cm2": self.area_cm2,
            "voxelsize": self.options.pixel_um,
            "seed": list(self.seed),
            "source": "seed-surface",
            "seed_surface": dict(
                **self.details,
                valid_cells=int(mask.sum()),
                cell_fraction=float(mask.mean()),
                edge_error_gt_5pct=float((edge[mask] > 0.05).mean()),
                area_error_gt_10pct=float((np.abs(area[mask] - 1) > 0.10).mean()),
                principal_error_gt_10pct=float((strain[mask] > 0.10).mean()),
            ),
        }

    def save(self, path):
        """Write XYZ float32 TIFFs, with -1 in all channels outside the surface."""
        dest = Path(path)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        meta = self.metadata(dest.name)
        out = np.where(self.valid[..., None], self.xyz, -1).astype("f")
        dest.parent.mkdir(exist_ok=True, parents=True)
        tmp = Path(tempfile.mkdtemp(dir=dest.parent, prefix=".seed-"))
        try:
            for i, k in enumerate("xyz"):
                tifffile.imwrite(
                    tmp / (k + ".tif"), np.ascontiguousarray(out[..., i]), metadata=None
                )
            (tmp / "meta.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
            if dest.exists():
                raise FileExistsError(dest)
            tmp.rename(dest)
        finally:
            if tmp.exists():
                shutil.rmtree(tmp)


@contextmanager
def threads(requested):
    previous = numba.get_num_threads()
    numba.set_num_threads(min(requested, numba.config.NUMBA_NUM_THREADS))
    try:
        yield
    finally:
        numba.set_num_threads(previous)


def _point(value, count=3):
    a = np.asarray(value, dtype="d")
    if a.shape != (count,) or not np.isfinite(a).all():
        raise ValueError(f"Expected {count} finite coordinates")
    return a


def _normal(tensor, pos, radial):
    n = np.array((radial[0], radial[1], 0.0))
    length = np.linalg.norm(n)
    if length < 1.0e-6:
        n[0] = 1.0
    else:
        n /= length
    direction, confidence = _field.guide(tensor, 6, pos, n)
    # A seed on a radial fold may have a normal orthogonal to the guessed radius.
    if confidence < 0.5:
        alternative, strength = _field.guide(tensor, 6, pos, np.array([-n[1], n[0], 0.0]))
        if strength > confidence:
            direction = alternative if alternative @ n >= 0 else -alternative
    return direction


def _seed_component(valid, anchor=None, *, allow_adjacent=False):
    """Keep only the edge-connected quads associated with the seed."""
    if anchor is None:
        anchor = np.asarray(valid.shape) // 2
    cells = _metric.incident_component(valid_cells(valid), anchor, allow_adjacent=allow_adjacent)
    mask = np.zeros_like(valid)
    for i in range(2):
        for j in range(2):
            mask[i : i + cells.shape[0], j : j + cells.shape[1]] |= cells
    if mask.sum() < 16:
        raise ValueError("Too few connected cells at the seed")
    return mask


def trace_array(volume, seed, *, origin=(0, 0, 0), axis_xy=None, options=TraceOptions()):
    """Trace a uint8 m7 level-1 array in ZYX order.

    Seed and origin use full-resolution XYZ coordinates. Each level-1 sample
    represents a 2×2×2 block, centered at (2x + 0.5, 2y + 0.5, 2z + 0.5).
    The axis gives a sign for the outward normal. It is not a winding path.
    """
    return PreparedVolume(volume, origin=origin, axis_xy=axis_xy).trace(seed, options=options)


class PreparedVolume:
    """Share the local orientation field between sequential clicks on a region.

    This keeps a reference to the caller's m7 array or PackedMask. Keep it
    unchanged until the last trace. No mesh or ink state is shared across seeds.
    """

    def __init__(self, volume, *, origin=(0, 0, 0), axis_xy=None):
        if isinstance(volume, PackedMask):
            volume.validate()
        elif volume.dtype != np.uint8 or volume.ndim != 3:
            raise ValueError("Expected a three-dimensional uint8 prediction")
        if min(volume.shape) < 24:
            raise ValueError(
                "Expected a three-dimensional uint8 prediction, minimum 24 samples per axis"
            )
        base = _point(origin)
        axis = (
            _point(axis_xy, 2)
            if axis_xy is not None
            else base[:2] + np.array(volume.shape[::-1][:2]) - 0.5
        )
        self.volume = volume
        self.origin = base.copy()
        self.axis_xy = axis.copy()
        self._tensor = None

    def trace(self, seed, *, options=TraceOptions()):
        volume = self.volume
        base = self.origin
        axis = self.axis_xy
        xyz = _point(seed)
        pos = (xyz - base - 0.5) / 2
        if np.any(pos < 5) or np.any(pos > np.array(volume.shape[::-1]) - 6):
            raise ValueError("Seed lies outside the input or too close to its edge")
        x, y, z = np.rint(pos).astype(int)
        if isinstance(volume, PackedMask):
            supported = volume.near_seed(z, y, x)
        else:
            supported = volume[z - 2 : z + 3, y - 2 : y + 3, x - 2 : x + 3].max() >= 70
        if not supported:
            raise ValueError("No local m7 surface support at seed")
        start = time.monotonic()
        h, w = options.shape
        step = options.step / 2
        with threads(options.workers):
            if self._tensor is None:
                self._tensor = _field.tensor(volume, workers=options.workers)
            field = self._tensor
            direction = _normal(field, pos, xyz[:2] - axis)
            ready = time.monotonic()
            state = _field.march(volume, field, 6, pos, direction, h // 2, w // 2, step)
            if state[h // 2, w // 2, 9] == 0 or np.count_nonzero(state[:, :, 10] > 0.08) < 12:
                raise ValueError("Cannot follow a supported sheet from the seed")
            traced = time.monotonic()
            points, normals, mask = _metric.relax(volume, field, state, step, options.workers)
        del field, state
        solved = time.monotonic()
        points = (points * 2 + base + 0.5).astype("f")
        points[~mask] = -1
        grid = _metric.flatten(points, options.step, normals, options.workers)
        inside = (
            (grid >= np.maximum(0, base)) & (grid < base + 2 * np.array(volume.shape[::-1]))
        ).all(2)
        grid[~_seed_component(inside)] = -1
        done = time.monotonic()
        stats = {
            "origin_xyz": base.tolist(),
            "input_shape_zyx": list(volume.shape),
            "axis_xy": axis.tolist(),
            "step": options.step,
            "orientation": "column cross row points approximately away from the axis",
            "tensor_s": ready - start,
            "trace_s": traced - ready,
            "relax_s": solved - traced,
            "flatten_s": done - solved,
        }
        return Surface(grid, options, tuple(map(float, xyz)), stats)


def trace(
    source: ChunkStore, seed, *, options=TraceOptions(), axis_xy=None, bounds=None, pack_mask=False
):
    """Trace one seed, optionally storing a binary 0/255 mask in one bit per sample."""
    xyz = _point(seed)
    start = time.monotonic()
    if bounds is None:
        half = np.array([options.width, options.width, options.height]) / 2 + 160
        lo = np.floor((xyz - half) / 2).astype(int)
        hi = np.ceil((xyz + half) / 2).astype(int)
    else:
        lo = np.floor(_point(bounds[0]) / 2).astype(int)
        hi = np.ceil(_point(bounds[1]) / 2).astype(int)
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, source.shape[::-1])
    if np.any(xyz < lo * 2) or np.any(xyz >= hi * 2):
        raise ValueError("Seed outside requested volume")
    if axis_xy is None:
        axis_xy = np.array(source.shape[::-1][:2]) - 0.5
    fetched, hits = source.bytes_fetched, source.cache_hits
    missing, chunks = source.missing, source.chunks_read
    buf = PackedMask.from_store(source, lo, hi) if pack_mask else source.crop(lo, hi)
    loaded = time.monotonic()
    surface = trace_array(buf, xyz, origin=2 * lo, axis_xy=axis_xy, options=options)
    if pack_mask:
        surface.details["packed_mask_bytes"] = buf.bits.nbytes
    surface.details.update(
        load_s=loaded - start,
        total_s=time.monotonic() - start,
        fetched_bytes=source.bytes_fetched - fetched,
        cache_hits=source.cache_hits - hits,
        missing_chunks=source.missing - missing,
        chunks=source.chunks_read - chunks,
    )
    return surface
