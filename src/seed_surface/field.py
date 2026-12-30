"""Local winding coordinates from subpixel recto tracks with optional Lasagna predictions.

A field gives relative turns within a single block. It has no absolute winding
number and does not assume that a fitted sheet has integer phase. Input meshes
and reference annotations play no role in the fit.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import zipfile
import zlib
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix

from . import _winding as alg
from .ridges import trace_ridges
from .track_store import slabs

STEP = 8


@contextmanager
def field_archive(file):
    """Read both parts of a strip bundle from the same NPZ handle."""
    try:
        data = np.load(file, allow_pickle=False)
        if not isinstance(data, np.lib.npyio.NpzFile):
            raise TypeError("Expected an NPZ winding field")
        with data:
            yield data
    # NPZ members without an NPY header can be returned as untyped bytes.
    except (zipfile.BadZipFile, zlib.error, EOFError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"Invalid winding field archive: {exc}") from exc


def version_one(tag):
    return tag.shape == () and tag.dtype.kind in "iu" and tag.item() == 1


def check_box(box):
    a = np.asarray(box)
    if (
        a.shape != (6,)
        or a.dtype.kind not in "iu"
        or (a < 0).any()
        or (a > 2**24).any()
        or (a % STEP).any()
        or (a[:3] + 2 * STEP > a[3:]).any()
    ):
        raise ValueError(
            "Expected two nonnegative XYZ corners on the 8-voxel grid, at least 16 apart"
        )
    return tuple(int(x) for x in a)


@dataclass(frozen=True)
class Axis:
    """Umbilicus in fit voxels, with the outward winding sense in array coordinates."""

    zyx: np.ndarray
    sense: str

    def __post_init__(self):
        a = np.array(self.zyx, dtype=float)
        if (
            a.ndim != 2
            or a.shape[1] != 3
            or not len(a)
            or not np.isfinite(a).all()
            or np.any(np.diff(a[:, 0]) <= 0)
        ):
            raise ValueError(
                "Expected one or more finite ZYX control points ordered by increasing z"
            )
        if self.sense not in ("CW", "ACW"):
            raise ValueError("Expected CW or ACW")
        a.flags.writeable = False
        object.__setattr__(self, "zyx", a)

    @classmethod
    def read(cls, file, sense, divisor=1):
        if not np.isfinite(divisor) or divisor <= 0:
            raise ValueError("Expected a positive coordinate divisor")
        try:
            obj = json.loads(Path(file).read_bytes())
            rows = np.array([[p[k] for k in "zyx"] for p in obj["control_points"]], float)
        except (KeyError, TypeError) as e:
            raise ValueError("Expected an umbilicus JSON with control_points") from e
        return cls(rows / divisor, sense)

    @property
    def sign(self):
        return 1 if self.sense == "CW" else -1

    def center(self, z):
        return tuple(np.interp(z, self.zyx[:, 0], self.zyx[:, i]) for i in [1, 2])

    def phase(self, xyz):
        points = np.asarray(xyz, float)
        cy, cx = self.center(points[..., 2])
        return self.sign * np.arctan2(points[..., 1] - cy, points[..., 0] - cx) / (2 * math.pi)


@dataclass(frozen=True)
class WindingField:
    """Radius in turns, sampled on a ZYX grid starting 2 fit voxels into the box."""

    turns: np.ndarray
    box: tuple
    axis: Axis

    def __post_init__(self):
        box = check_box(self.box)
        shape = tuple((hi - lo) // STEP for lo, hi in zip(box[2::-1], box[5:2:-1]))
        if (
            self.turns.shape != shape
            or self.turns.dtype != np.float32
            or not np.isfinite(self.turns).all()
        ):
            raise ValueError("Expected a finite float32 ZYX field matching the box")
        object.__setattr__(self, "box", box)

    @property
    def origin(self):
        return np.array(self.box[2::-1]) + 2

    def sample(self, xyz):
        """Interpolate winding radius at XYZ positions. Outside the box is an error."""
        p = np.asarray(xyz, dtype=np.float64)
        if (
            p.shape[-1:] != (3,)
            or not np.isfinite(p).all()
            or (p < self.box[:3]).any()
            or (p >= self.box[3:]).any()
        ):
            raise ValueError("Expected finite XYZ points inside the field")
        coords = (p.reshape(-1, 3)[:, ::-1] - self.origin) / STEP
        return ndi.map_coordinates(self.turns, coords.T, order=1, mode="nearest").reshape(
            p.shape[:-1]
        )

    def increments(self, xyz):
        """Signed winding changes on a path with successive angles less than half a turn apart."""
        r = self.sample(xyz).astype(float)
        a = np.diff(self.axis.phase(xyz), axis=-1)
        return np.diff(r, axis=-1) - (a - np.rint(a))

    def save(self, file):
        self._save(file)

    def _save(self, file, **auxiliary):
        file = Path(file)
        with tempfile.TemporaryDirectory(dir=file.parent) as tmp:
            t = Path(tmp) / "field.npz"
            np.savez(
                t,
                version=1,
                box=self.box,
                axis_zyx=self.axis.zyx,
                sense=self.axis.sense,
                turns=self.turns,
                **auxiliary,
            )
            os.link(t, file)

    @classmethod
    def load(cls, file):
        with field_archive(file) as data:
            return cls.from_archive(data)

    @classmethod
    def from_archive(cls, data):
        if not version_one(data["version"]):
            raise ValueError("Unsupported winding field format")
        return cls(data["turns"], data["box"], Axis(data["axis_zyx"], str(data["sense"])))


def ridge_samples(mask, box):
    """Yield ZYX polylines at the true center of each four-slice slab.

    Two interleaved sets offset by 8 voxels supply independent subpixel positions.
    They never need to land on the same voxel to count as local observations.
    """
    box = check_box(box)
    start = np.array(box[2::-1])
    stop = np.array(box[5:2:-1])
    if tuple(stop - start) != mask.shape or mask.dtype != np.uint8:
        raise ValueError("Expected a ZYX uint8 recto volume matching the box")
    for delta in (0, 8):
        for _, axis, lo, hi in slabs(box, stop, ("h", "vy", "vx")):
            lo[axis] += delta
            hi[axis] += delta
            if hi[axis] > stop[axis]:
                continue
            index = tuple(slice(i, j) for i, j in zip(lo - start, hi - start))
            view = np.moveaxis(mask[index], axis, 0)
            for curve in trace_ridges(view, mode="balanced"):
                q = np.empty((len(curve), 3), "f")
                q[:, axis] = 1.5
                q[:, [d for d in range(3) if d != axis]] = curve[:, ::-1]
                q += np.asarray(lo, dtype="f")
                yield q


def _subsample(tracks, box, max_samples):
    groups = [0]
    pts = []
    for curve in tracks:
        q = np.asarray(curve, dtype="f")
        if (
            q.ndim != 2
            or q.shape[1] != 3
            or not np.isfinite(q).all()
            or (q < box[2::-1]).any()
            or (q >= box[5:2:-1]).any()
        ):
            raise ValueError("Expected a finite ZYX polyline inside the field")
        if len(q) < 5:
            continue
        # Paths from trace_ridges have approximately four voxels per segment.
        count = max(2, 1 + round((len(q) - 1) / 4))
        chunks = math.ceil(count / 384)
        for i in range(chunks):
            a = (count - 1) * i // chunks
            b = (count - 1) * (i + 1) // chunks
            if groups[-1] + b - a + 1 > max_samples:
                raise MemoryError(
                    f"Exceeded {max_samples:,} ridge samples. Use a smaller box or increase "
                    "the sample limit if memory permits"
                )
            take = np.rint(np.arange(a, b + 1) * (len(q) - 1) / (count - 1)).astype(np.int64)
            pts.append(q[take])
            groups.append(groups[-1] + len(take))
    return (np.vstack(pts) if pts else np.empty((0, 3), "f")), np.asarray(groups, dtype=np.int64)


def _observations(q, groups, axis, origin, shape):
    # Track angles are continuous within each independent group across the atan2 cut.
    angle = axis.phase(q[:, ::-1])
    d = np.diff(angle)
    d[groups[1:-1] - 1] = 0
    jumps = np.cumsum(np.r_[0, np.rint(d)])
    theta = (angle - jumps + np.repeat(jumps[groups[:-1]], np.diff(groups))).astype("f")

    pos = np.clip(((q - origin) / STEP).astype("f"), 0, np.array(shape, dtype="f") - 1)
    idx = np.minimum(pos.astype("i"), np.array(shape) - 2)
    v = pos - idx
    weights = np.empty((len(q), 8), "f")
    cells = np.empty((len(q), 8), "i")
    flat = np.ravel_multi_index(idx.T, shape)
    for i, direction in enumerate(np.ndindex(2, 2, 2)):
        cells[:, i] = flat + np.ravel_multi_index(direction, shape)
        weights[:, i] = np.where(direction, v, 1 - v).prod(1)
    ptr = np.arange(0, 8 * len(q) + 1, 8, dtype="i")
    matrix = csr_matrix((weights.ravel(), cells.ravel(), ptr), shape=(len(q), math.prod(shape)))
    return matrix, theta


def fit(box, axis, nx, ny, grad_mag, cosine, tracks, *, workers=4, max_samples=8_000_000):
    """Solve for a local winding field. Arrays are uint8 in ZYX order.

    Normals and gradient magnitude use a stride of 4 fit voxels, cosine 2.
    Gradient magnitude encodes 1000 times the turns per fit voxel. Tracks
    contain ZYX polylines in the same absolute voxel coordinates as the box.
    """
    field, stats, _ = fit_with_samples(
        box, axis, nx, ny, grad_mag, cosine, tracks, workers=workers, max_samples=max_samples
    )
    return field, stats


def fit_with_samples(
    box, axis, nx, ny, grad_mag, cosine, tracks, *, workers=4, max_samples=8_000_000
):
    """Like fit, also return (ZYX samples, track offsets) for relative line proposals."""
    return _solve(box, axis, tracks, workers, max_samples, lasagna=(nx, ny, grad_mag, cosine))


def fit_recto(box, axis, mask, *, workers=4, max_samples=8_000_000):
    """Fit from a packed recto mask without precomputed normals, density or phase."""
    return _solve(box, axis, ridge_samples(mask, box), workers, max_samples, mask=mask)


def _solve(box, axis, tracks, workers, max_samples, *, lasagna=None, mask=None):
    box = check_box(box)
    start = np.array(box[2::-1])
    lengths = np.array(box[5:2:-1]) - start
    shape = tuple(lengths // STEP)
    if math.prod(shape) > 32_000_000 or max_samples > 32_000_000:
        raise MemoryError("Field too large. Divide the volume into smaller blocks")
    if not (1 <= workers <= 64 and max_samples >= 0):
        raise ValueError("Invalid worker or sample limit")
    origin = start + 2
    z, y, x = np.ogrid[tuple(slice(0, n) for n in shape)]
    cy, cx = axis.center(z.ravel() * STEP + origin[0])
    stats = {}
    if lasagna is None:
        from . import _mask_normals
        from ._recto import PackedRecto

        if (
            not isinstance(mask, PackedRecto)
            or not isinstance(mask.bits, np.ndarray)
            or mask.bits.dtype != np.uint8
            or mask.bits.shape != tuple(lengths // [1, 1, 8])
        ):
            raise ValueError("Expected packed recto bits matching the box")
        n = _mask_normals.gather(mask.bits, origin[1], origin[2], cy, cx)
        stats["turns_per_cell"] = _mask_normals.TURNS_PER_CELL
    else:
        nx, ny, grad_mag, cosine = lasagna
        for arr, stride in [(nx, 4), (ny, 4), (grad_mag, 4), (cosine, 2)]:
            if arr.shape != tuple(lengths // stride) or arr.dtype != np.uint8:
                raise ValueError(
                    "Expected registered uint8 Lasagna arrays at strides 4, 4, 4 and 2"
                )
        n = alg.gather(nx, ny, grad_mag, origin[1], origin[2], cy, cx)
    covered = np.count_nonzero(n[3])
    if not covered:
        raise ValueError("No nonzero normal and density measurements in the box")
    dy = (y * STEP + origin[1] - cy[:, None, None]).astype("f")
    dx = (x * STEP + origin[2] - cx[:, None, None]).astype("f")
    angle = axis.sign * np.arctan2(dy, dx) / (2 * np.pi)
    r = alg.integrate(n, angle, workers)
    del n, angle
    if lasagna is not None:
        cy, cx = axis.center(np.arange(len(cosine)) * 2 + start[0])
        r = alg.correct(cosine, r, cx - start[2], cy - start[1], axis.sign, workers)
    q, groups = _subsample(tracks, box, max_samples)
    if len(q):
        matrix, theta = _observations(q, groups, axis, origin, shape)
        r = alg.align(r, matrix, groups, theta, workers)
    stats = {
        **stats,
        "samples": len(q),
        "groups": len(groups) - 1,
        "observed_cells": int(covered),
    }
    return WindingField(r, box, axis), stats, (q, groups)
