"""Trace ordered neighboring layers using a single local frame.

Use floating point XYZ seeds in the native CT coordinate system. The nearest
traceable seed to the middle defines the chart. For a line, the seeds are m7 peaks.
Inspect the profile for duplicate or missing peaks before trusting IDs.
"""

from __future__ import annotations

import json
import math
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi
from scipy.signal import find_peaks

from . import _metric, _order
from .tracer import (
    PreparedVolume,
    Surface,
    TraceOptions,
    _point,
    _seed_component,
    threads,
)
from .volume import GIB

DEFAULT = TraceOptions(width=2240, height=2240)
MAX_LAYERS = 25
GAP = 3.0  # half-resolution samples


@dataclass
class Layer:
    surface: Surface | None
    support: np.ndarray | None
    reason: str | None = None


@dataclass
class Stack:
    seeds: np.ndarray
    layers: list[Layer]
    details: dict

    def save(self, path):
        """Commit the whole directory once. Preserve order even for rejected layers."""
        dest = Path(path)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        dest.parent.mkdir(exist_ok=True, parents=True)
        tmp = Path(tempfile.mkdtemp(dir=dest.parent, prefix=".stack-"))
        records = []
        try:
            for i, layer in enumerate(self.layers):
                if layer.surface is None:
                    records.append({"mesh": None, "support": None, "reason": layer.reason})
                    continue
                mesh = f"layer-{i:02d}.tifxyz"
                filename = f"layer-{i:02d}.support.tif"
                layer.surface.save(tmp / mesh)
                tifffile.imwrite(tmp / filename, layer.support, metadata=None)
                records.append(
                    {"mesh": mesh, "support": filename, "area_cm2": layer.surface.area_cm2}
                )
            summary = dict(
                **self.details,
                seeds=self.seeds.tolist(),
                layers=records,
                completed=sum(r["mesh"] is not None for r in records),
            )
            (tmp / "stack.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
            if dest.exists() or dest.is_symlink():
                raise FileExistsError(dest)
            tmp.rename(dest)
            return summary
        finally:
            if tmp.is_dir():
                shutil.rmtree(tmp)


def _check_depth(depth):
    if not isinstance(depth, int) or not (24 <= depth <= 512) or depth % 2:
        raise ValueError("Depth is an even native half-width from 24 to 512 voxels")


def stack_layout(shape, center, options=DEFAULT, *, depth=208, max_work_bytes=12 * GIB):
    """Estimate working set before large reads. Excludes JIT, network buffers and libraries."""
    _check_depth(depth)
    center = _point(center)
    half = np.array([options.width, options.width, options.height]) / 2 + max(280, depth + 72)
    lo = np.maximum(0, np.floor((center - half) * 0.5).astype(int))
    hi = np.minimum(np.ceil((center + half) * 0.5).astype(int), shape[::-1])
    if np.any(center < 2 * lo) or np.any(center >= 2 * hi):
        raise ValueError("Stack center outside volume")
    count = math.prod(options.shape)
    need = math.prod(map(int, hi - lo)) * 1.25 + count * ((depth + 1) * 48 + 1024)
    if need > max_work_bytes:
        raise MemoryError(f"Estimated {need / GIB:.2f} GiB for stack. Reduce depth or patch size")
    return lo, hi


def crossing_seeds(ctx: PreparedVolume, start, stop):
    """Propose the m7 peaks on a short oriented line. Input and result are XYZ."""
    a, b = _point(start), _point(stop)
    length = float(np.linalg.norm(a - b))
    if not 6 <= length <= 1024:
        raise ValueError("Draw a line between 6 and 1024 native voxels long")
    points = np.linspace(a, b, math.ceil(length * 2) + 1)
    local = (points - ctx.origin - 0.5) / 2
    if np.any(local < 0) or np.any(local > np.array(ctx.volume.shape[::-1]) - 1):
        raise ValueError("Line endpoint outside input")
    profile = ndi.map_coordinates(ctx.volume, local.T[::-1], order=1, output=np.float32)
    profile = ndi.gaussian_filter1d(profile, 1.6)
    peaks, _ = find_peaks(profile, height=70, prominence=35, distance=12)
    return points[peaks]


def _seeds(value):
    points = np.asarray(value, dtype=float)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or not 2 <= len(points) <= MAX_LAYERS
        or not np.isfinite(points).all()
    ):
        raise ValueError(f"Provide 2 to {MAX_LAYERS} ordered finite XYZ seeds")
    direction = points[-1] - points[0]
    distance = np.linalg.norm(direction)
    if not distance > 0:
        raise ValueError("Duplicate seeds")
    axis = direction / distance
    along = (points - points[0]) @ axis
    offset = points - points[0] - along[:, None] * axis
    if np.min(np.diff(along)) < 2.0 or np.max(np.linalg.norm(offset, axis=1)) > 4:
        raise ValueError("Seeds must be in sequence along a single line")
    return points


def _anchors(xyz, origin, seeds):
    h, w, d, _ = xyz.shape
    chord = xyz[h // 2, w // 2] * 2 + origin + 0.5
    ix = np.linalg.norm(chord[None] - seeds[:, None], axis=2).argmin(1)
    sequence = np.arange(len(ix))
    if ix[-1] < ix[0]:
        sequence = sequence[::-1]
    values = ix[sequence].astype(float)
    if np.any(np.diff(values) <= 0) or values[0] < 1 or values[-1] > d - 2:
        raise ValueError("Seeds project to duplicate or unordered depths. Check line and depth")
    _order.project_order(values, GAP, 1.0, d - 2.0)
    return sequence, values


def _layer(ctx, grid, seed, options, index, depth):
    # Discard folded or collapsed cells before computing the inverse UV map.
    cells = _metric.clean(grid, options.step, None, limit=(0.32, 2.45))
    if not cells.any():
        return Layer(None, None, "No usable cells")
    uv = _metric.uv_fit(grid, options.step, cells, options.workers, iters=22, lam=0.0005, th=0.42)
    out = _metric.remap(grid, uv, cells)
    valid = (
        (out >= np.maximum(ctx.origin, 0))
        & (out < ctx.origin + 2 * np.array(ctx.volume.shape[::-1]))
    ).all(axis=2)
    support = np.zeros(valid.shape, np.uint8)
    local = (out[valid] - ctx.origin - 0.5) * 0.5
    support[valid] = ndi.map_coordinates(ctx.volume, local.T[::-1], order=1)
    # Any region beyond four grid intervals from surface evidence is a hole.
    backed = support >= 51
    if backed.sum() < 16:
        return Layer(None, None, "Insufficient m7 evidence")
    valid &= ndi.distance_transform_edt(~backed) <= 4.0
    try:
        valid = _seed_component(valid)
    except ValueError as exc:
        return Layer(None, None, str(exc))
    support[~valid] = 0
    out[~valid] = -1
    details = {
        "mode": "stack",
        "index": index,
        "depth": depth,
        "step": options.step,
        "support_fraction": float(backed[valid].mean()),
        "axis_xy": ctx.axis_xy.tolist(),
        "origin_xyz": ctx.origin.tolist(),
        "input_shape_zyx": list(ctx.volume.shape),
    }
    return Layer(Surface(out, options, tuple(map(float, seed)), details), support)


def reconstruct(ctx: PreparedVolume, seeds, *, options=DEFAULT, depth=208):
    """Jointly trace an ordered row. A rejected layer keeps its original index."""
    _check_depth(depth)
    points = _seeds(seeds)
    middle = len(points) // 2
    if np.max(np.linalg.norm(points - points[middle], axis=1)) > depth - 2:
        raise ValueError("Increase depth or use a shorter line")
    coords = (points - ctx.origin - 0.5) / 2
    if np.any(coords < 0) or np.any(coords > np.array(ctx.volume.shape[::-1]) - 1):
        raise ValueError("A seed is outside the input")
    begin = time.monotonic()
    rejected = []
    for frame in sorted(range(len(points)), key=lambda i: abs(i - middle)):
        if np.max(np.linalg.norm(points - points[frame], axis=1)) > depth - 2:
            continue
        try:
            reference = ctx.trace(points[frame], options=options)
        except ValueError as exc:
            rejected.append({"index": frame, "reason": str(exc)})
            continue
        break
    else:
        raise ValueError(f"No continuous chart at any eligible seed. {rejected}")
    ready = time.monotonic()
    with threads(options.workers):
        xyz, signals, mask = _order.profiles(
            ctx.volume, ctx._tensor, reference.xyz, ctx.origin, depth // 2
        )
        sequence, anchors = _anchors(xyz, ctx.origin, points)
        sampled = time.monotonic()
        u = _order.depths(signals, mask, anchors, GAP)
        del signals
        solved = time.monotonic()
        h, w, d, _ = xyz.shape
        r, c = np.mgrid[:h, :w]
        valid = (u[:, :, 0] > 0) & mask
        layers = [Layer(None, None, "No surface") for _ in points]
        for k, label in enumerate(sequence):
            t = u[:, :, k]
            i = np.clip(t.astype(int), 0, d - 2)
            a = (t - i)[:, :, None]
            grid = ((xyz[r, c, i] * (1 - a) + xyz[r, c, i + 1] * a) * 2 + ctx.origin + 0.5).astype(
                "f"
            )
            grid[~(valid & (t > 1.3) & (t < d - 2.3))] = -1
            layers[label] = _layer(ctx, grid, points[label], options, int(label), depth)
    end = time.monotonic()
    return Stack(
        points.copy(),
        layers,
        {
            "middle": middle,
            "frame_index": frame,
            "rejections": rejected,
            "step": options.step,
            "depth": depth,
            "pixel_um": options.pixel_um,
            "axis_xy": ctx.axis_xy.tolist(),
            "init_s": ready - begin,
            "sample_s": sampled - ready,
            "propagate_s": solved - sampled,
            "flatten_s": end - solved,
            "total_s": end - begin,
        },
    )
