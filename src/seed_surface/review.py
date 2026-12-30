"""Inspect a patch in the unmodified CT volume and render aligned fiber images."""

from __future__ import annotations

import json
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

import cv2 as cv
import numpy as np
import tifffile

from . import render, support


@contextmanager
def new_folder(path, reserve, required):
    dest = Path(path)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(exist_ok=True, parents=True)
    if shutil.disk_usage(dest.parent).free < reserve + required + (2 << 20):
        raise OSError("Insufficient space above output reserve")
    tmp = Path(tempfile.mkdtemp(prefix=".render-", dir=dest.parent))
    try:
        yield tmp
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        tmp.rename(dest)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def write_png(path, image):
    if not cv.imwrite(str(path), image):
        raise OSError(f"Could not write {path}")


def fibers(layers):
    """High-pass display of the five central CT layers. No ink predictions."""
    mid = len(layers) // 2
    plane = layers[max(mid - 2, 0) : mid + 3].mean(0, dtype="f")
    valid = (plane > 0).astype("f")
    blur = cv.GaussianBlur(plane, (0, 0), 9)
    weights = cv.GaussianBlur(valid, (0, 0), 9)
    value = 128 + 8 * (plane - blur / np.maximum(weights, 0.001))
    return np.where(valid > 0, value, 0).clip(0, 255).astype("u1")


def at_plane(xyz, center, axis, pitch):
    """Intersect valid mesh triangles with an axis-aligned CT slice."""
    good, _ = render._quads(xyz, pitch)
    y, x = np.where(good)
    if not len(x):
        return np.empty((0, 2, 3))
    a, b, c, d = (xyz[y + i, x + j] - center for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)))
    faces = np.concatenate((np.stack([a, b, c], 1), np.stack([d, c, b], 1)))
    v = faces[:, :, axis]
    tri = faces[(v.min(1) <= 0) & (v.max(1) > 0)]
    ends = np.roll(tri, -1, axis=1)
    take = (tri[:, :, axis] <= 0) != (ends[:, :, axis] <= 0)
    p, q = tri[take], ends[take]
    alpha = -p[:, axis] / (q[:, axis] - p[:, axis])
    return (p + alpha[:, None] * (q - p)).reshape(-1, 2, 3)


def cross_sections(source, xyz, pitch, point, radius):
    """Render three orthogonal CT planes with side-by-side plain and overlaid views."""
    if not 32 <= radius <= 1024:
        raise ValueError("Slice radius must be 32 to 1024 native voxels")
    center = np.rint(point).astype(int)
    if center.shape != (3,) or np.any(center < 0) or np.any(center >= source.shape[::-1]):
        raise ValueError("Cross-section center is outside the CT volume")
    rows = []
    scale = 2 if radius < 256 else 1
    for horizontal, vertical, axis, label in [(0, 1, 2, "XY"), (0, 2, 1, "XZ"), (1, 2, 0, "YZ")]:
        half = np.full(3, radius)
        half[axis] = 0
        plane = source.crop(center - half, center + half + 1).squeeze()
        values = plane[plane > 0]
        lo, hi = np.percentile(values, [1, 99.8]) if len(values) else (0, 255)
        grey = ((plane.astype("f") - lo) * 246 / max(1.0, hi - lo)).clip(0, 255).astype("u1")
        image = cv.cvtColor(
            cv.resize(grey, None, fx=scale, fy=scale, interpolation=cv.INTER_LINEAR),
            cv.COLOR_GRAY2BGR,
        )
        overlay = image.copy()
        for line in at_plane(xyz, center, axis, pitch):
            pts = (line[:, [horizontal, vertical]] + radius + 0.5) * scale - 0.5
            start, end = np.rint(pts).astype(int)
            cv.line(overlay, start, end, (30, 176, 255), scale, cv.LINE_AA)
        cv.circle(
            overlay, (scale * radius, scale * radius), 5 * scale, (237, 244, 50), 1, cv.LINE_AA
        )
        row = np.hstack([image, overlay])
        bar = np.zeros((28, row.shape[1], 3), "u1")
        cv.putText(
            bar,
            f"{label}    {center[axis]}  CT",
            (6, 20),
            cv.FONT_HERSHEY_SIMPLEX,
            0.5,
            (234, 234, 234),
            1,
            cv.LINE_AA,
        )
        cv.putText(
            bar,
            "CT + mesh",
            (image.shape[1] + 6, 20),
            cv.FONT_HERSHEY_SIMPLEX,
            0.5,
            (30, 176, 255),
            1,
            cv.LINE_AA,
        )
        rows.extend([bar, row])
    return np.vstack(rows)


def inspect_patch(src, path, dest, *, limit, radius, point=None):
    grid, pitch = render.read_surface(path)
    if point is None:
        meta = json.loads((Path(path) / "meta.json").read_bytes())
        point = meta.get("seed")
    if point is None:
        _, good = render._quads(grid, pitch)
        i, j = np.where(good)
        if len(i) == 0:
            raise ValueError("No usable vertices in surface")
        k = np.argmin((i - len(grid) // 2) ** 2 + (j - grid.shape[1] // 2) ** 2)
        point = grid[i[k], j[k]]
    with new_folder(dest, src.reserve_bytes, 64 * radius**2) as folder:
        record = support.inspect(src, grid, limit=limit)
        image = cross_sections(src, grid, pitch, point, radius)
        write_png(folder / "cross-sections.png", image)
        record.update(
            center_xyz=np.rint(point).astype(int).tolist(),
            radius=radius,
            chunks=src.chunks_read,
            fetched_bytes=src.bytes_fetched,
        )
        (folder / "probes.json").write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")
    return {k: v for k, v in record.items() if k != "probes"}


def export_layers(src, path, dest, *, band, reverse, blur, workers, block_bytes, pixel_um):
    grid, pitch = render.read_surface(path)
    if not np.isfinite(pixel_um) or pixel_um <= 0:
        raise ValueError("Expected a positive voxel size")
    pixels = (grid.shape[0] - 1) * (grid.shape[1] - 1) * pitch**2
    reserve = (band * 2 + 3) * pixels
    with new_folder(dest, src.reserve_bytes, reserve) as folder:
        data = render.sample(
            src,
            grid,
            pitch,
            band=band,
            reverse=reverse,
            blur=blur,
            workers=workers,
            max_output=src.max_bytes,
            block_bytes=block_bytes,
        )
        tifffile.imwrite(
            folder / "layers.tif",
            data,
            photometric="minisblack",
            metadata={"axes": "ZYX"},
            bigtiff=data.nbytes >= (4 << 30) - (64 << 20),
            resolution=(1e4 / pixel_um, 1e4 / pixel_um),
            resolutionunit="CENTIMETER",
        )
        write_png(folder / "fibers.png", fibers(data))
        meta = {
            "shape_zyx": list(data.shape),
            "pitch": pitch,
            "reverse": reverse,
            "depth_start": -band if reverse else band,
            "center_index": band,
            "blur": blur,
            "pixel_um": pixel_um,
            "missing_chunks": src.missing,
            "fetched_bytes": src.bytes_fetched,
            "chunks": src.chunks_read,
            "cache_hits": src.cache_hits,
        }
        (folder / "render.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    return meta
