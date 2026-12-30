"""Automatic registration of two masked CT scans of the same scroll.

The fit never opens a segmentation or an ink prediction. Use the spline
solver from Villa so the output works with its registration review tools.
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from . import _interior, _micro, _residual
from . import _registration as reg
from .volume import ChunkStore


@dataclass(frozen=True)
class Scan:
    id: str
    um: float
    shape: tuple[int, int, int]
    url: str
    left_handed_coordinates: bool = False

    @property
    def filename(self):
        return self.url.rstrip("/").rsplit("/", 1)[-1]

    def level(self, i, mirror=None):
        if mirror is not None:
            return str(Path(mirror) / self.filename / str(i))
        return self.url.rstrip("/") + f"/{i}"


@dataclass(frozen=True)
class ScanPair:
    name: str
    fixed: Scan
    moving: Scan

    @classmethod
    def named(cls, name):
        pairs = json.loads(Path(__file__).with_name("scan_pairs.json").read_bytes())
        if name not in pairs:
            raise ValueError(f"No scan pair configured for {name}")
        return cls(name, *(Scan(**{**d, "shape": tuple(d["shape"])}) for d in pairs[name]))

    @property
    def scale(self):
        return self.moving.um / self.fixed.um

    @property
    def reflection(self):
        return self.fixed.left_handed_coordinates != self.moving.left_handed_coordinates

    def valid_linear(self, a):
        return np.sign(np.linalg.det(a)) == (-1 if self.reflection else 1) and np.allclose(
            np.linalg.svd(a, compute_uv=False), self.scale, rtol=0.1
        )


def align_overview(pair, fixed, moving, workers):
    """Estimate the pose in a common coordinate system, then restore native XYZ."""
    source = moving[:, :, ::-1] if pair.reflection else moving
    try:
        matrix, stats = reg.align(fixed, source, pair.scale)
        stats["method"] = "silhouette"
    except ValueError:
        if not 0.16 <= pair.scale <= 0.34:
            raise
        matrix, stats = _interior.overview(fixed, source, pair.scale, workers)
        stats["method"] = "texture"
    stats["reflection"] = pair.reflection
    if pair.reflection:
        # Reverse the centres of the level-5 array we actually read. The
        # final cell may be padded to a multiple of 32 native voxels.
        matrix[:, 3] += matrix[:, 0] * (32 * moving.shape[2] - 1)
        matrix[:, 0] *= -1
    return matrix, stats


def resolution(scan, level, workers, mirror=None):
    source = ChunkStore(scan.level(level, mirror), workers=workers, max_bytes=3 << 30)
    step = 1 << level
    expected = tuple((n + step - 1) // step for n in scan.shape)
    if source.shape != expected:
        raise ValueError(f"Unexpected shape for {scan.id} level {level}, expected {expected}")
    return source


def _spot_locations(pair, rows, moving, model, even_only):
    matches = reg.accepted(rows)
    index = np.unique((matches[:, :3] // 512).astype(int), axis=0)
    valid = ((index + 1) * 512 <= pair.moving.shape[::-1]).all(-1)
    if even_only:
        # Reserve the other four bands for a higher-resolution check.
        valid &= (8 * (index[:, 2] * 512 + 256) // pair.moving.shape[0]) % 2 == 0
    cutoff = reg.tissue_floor(moving)
    centres = []
    for point in index[valid]:
        cell = moving[tuple(slice(16 * q, 16 * q + 16) for q in point[::-1])]
        if (cell > cutoff).mean() > 0.78:
            centres.append(point * 512 + 255.5)
    if len(centres) < 16:
        raise ValueError("Too little native tissue for calibration")
    x = np.array(centres)
    y = x @ model[:, :3].T + model[:, 3]
    ids = reg.cover(y, 450 * min(1.0, 10 / pair.fixed.um), 280)
    return x[ids], y[ids] + reg.local_fit(matches, y[ids])


def _spot(fixed, moving, centre, estimate, inverse, step=4, *, tissue_only=False):
    """One pitch-matched moving chunk against an independently read native CT box."""
    where = (centre // (128 * step)).astype(int)
    # A coarse overview can span most of the finer chunk in fewer than
    # 96 voxels. Keep space for interpolation and modest angular offsets.
    width = min(96, 2 * int(54 / np.linalg.norm(inverse, ord=2)))
    start = np.rint(estimate - (width - 1) / 2).astype(int)
    raw = moving.chunk(tuple(where[::-1]))
    if raw is None:
        return np.zeros(4)
    target = fixed.crop(start, start + width)
    sample = ndi.affine_transform(
        raw,
        inverse[::-1, ::-1],
        offset=(inverse @ (start - estimate) + 63.5)[::-1],
        output_shape=target.shape,
        order=1,
        output="f",
    )
    delta, score = reg.correlation_shift(
        target, sample, radius=18 if tissue_only else 5, steps=5, tissue_only=tissue_only
    )
    return np.r_[delta, score]


def observe_spots(pair, rows, moving, model, sources, workers, even_only):
    x, y = _spot_locations(pair, rows, moving, model, even_only)
    return _match_spots(x, y, model[:, :3], sources, workers, step=4)


def _match_spots(x, y, linear, sources, workers, step, *, tissue_only=False):
    a, b = sources
    if b.chunks != (128, 128, 128):
        raise ValueError("The native correction requires 128³ moving chunks")
    inverse = np.linalg.inv(linear) / step

    def one(i):
        return _spot(a, b, x[i], y[i], inverse, step, tissue_only=tissue_only)

    with ThreadPoolExecutor(max_workers=min(workers, 3)) as pool:
        observations = list(pool.map(one, range(len(x))))
    return np.column_stack([x, y, observations])


def native_offsets(spots, *, rigid_start=False):
    mask = (spots[:, 9] > 0.72) & np.isfinite(spots).all(1)
    if mask.sum() >= 16:
        if rigid_start:
            # Account for a global strain before testing local disagreement.
            affine = reg.affine(spots[mask, :3], spots[mask, 3:6] + spots[mask, 6:9])
            offset = spots[:, :3] @ affine[:, :3].T + affine[:, 3] - spots[:, 3:6]
        else:
            offset = np.median(spots[mask, 6:9], axis=0)
        mask &= np.linalg.norm(spots[:, 6:9] - offset, axis=1) < 2.25
    if mask.sum() < max(16, len(spots) // 3):
        raise ValueError(f"Native CT did not confirm registration ({mask.sum()} of {len(spots)})")
    return spots[mask]


def refine(spots, points):
    """Interpolate residual bias with a robust prior away from measured CT."""
    d, indices = cKDTree(spots[:, 3:6]).query(points, k=min(24, len(spots)))
    near = spots[indices]
    delta = near[:, :, 6:9]
    prior = np.median(spots[:, 6:9], axis=0)
    w = near[:, :, 9] ** 3 / (1 + (d / 680) ** 3)
    w /= np.sqrt(1 + np.square((delta - prior) / 0.8).sum(2))
    return ((delta * w[:, :, None]).sum(1) + 0.05 * prior) / (w.sum(1, keepdims=True) + 0.05)


def solver():
    try:
        from volreg.cores import deformable
    except ImportError as error:
        raise RuntimeError(
            "Put Villa's foundation/volume-registration/pipeline on PYTHONPATH"
        ) from error
    return deformable


def fit_spline(pair, moving, fixed, *, lam=0.0, weights=None):
    """Write automatically estimated landmarks and the fitted bend in Villa format."""
    if (
        moving.ndim != 2
        or moving.shape[1] != 3
        or moving.shape != fixed.shape
        or len(moving) < 16
        or not (np.isfinite(moving).all() and np.isfinite(fixed).all())
    ):
        raise ValueError("Invalid spline landmarks")
    m = reg.affine(moving, fixed)
    if not pair.valid_linear(m[:, :3]):
        raise ValueError("Implausible fitted orientation or scale")
    correction = solver().fit_correction(
        fixed, moving, m, lam, with_inverse=True, point_weights=weights
    )
    return {
        "schema_version": "1.3.0",
        "fixed_volume": pair.fixed.filename,
        "transformation_matrix": m.tolist(),
        "moving_landmarks": moving.tolist(),
        "fixed_landmarks": fixed.tolist(),
        "deformation": correction.to_json(),
    }


def calibrated_spline(pair, moving, fixed, spots):
    """Choose smoothing on unseen CT probes, then refit with all observations.

    The coarse measurements capture broad warps. Give a native measurement
    six times the weight of one coarse knot. The four folds leave out the
    residual of the native probe from both the bias estimate and the fit.
    """
    if len(spots) < 16:
        raise ValueError("Too few native CT measurements to calibrate the deformation")
    core = solver()

    def together(train):
        if not len(moving):
            return train[:, :3], train[:, 3:6] + train[:, 6:9], None
        x = np.vstack((moving, train[:, :3]))
        y = np.vstack((fixed + refine(train, fixed), train[:, 3:6] + train[:, 6:9]))
        weights = np.r_[np.ones(len(moving)), np.full(len(train), 6.0)]
        return x, y, weights

    costs = {str(lam): 0.0 for lam in (0.01, 0.1, 1.0, 10.0)}
    for fold in range(4):
        test = np.arange(len(spots)) % 4 == fold
        x, y, weights = together(spots[~test])
        affine = reg.affine(x, y)
        for lam in costs:
            fit = core.fit_correction(
                y, x, affine, float(lam), with_edf=False, with_inverse=True, point_weights=weights
            )
            target = spots[test, 3:6] + spots[test, 6:9]
            diff = fit.inverted().apply(target) - spots[test, :3]
            loss = np.hypot(np.linalg.norm(diff, axis=1), 1) - 1
            costs[lam] += float(loss.sum() / len(spots))
    x, y, weights = together(spots)
    best = float(min(costs, key=costs.get))
    return fit_spline(pair, x, y, lam=best, weights=weights), costs


def _fetch(source, report, start=0, stop=None):
    stop = source.shape[0] if stop is None else stop
    data = source.crop((0, 0, start), (*source.shape[:0:-1], stop))
    report["thumbnails"].append(
        {
            "z": [start, stop],
            "shape": list(data.shape),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    )
    return data


def register(
    pair,
    *,
    workers=4,
    mirror=None,
    even_only=False,
    extra_native=None,
    progress=lambda message: None,
):
    """Read two coarse pyramids, register, fit local deformation, and check native CT."""
    core = solver()
    if not 1 <= workers <= 32:
        raise ValueError("Use 1 to 32 workers")
    if extra_native is not None and not 0 <= extra_native <= 6000:
        raise ValueError("Use a budget of 0 to 6000 additional native locations")
    insert = pair.name == _micro.NAME
    twofold = 0.40 <= pair.scale <= 0.56
    if extra_native is None:
        extra_native = 1700 if twofold else 0
    if insert and extra_native:
        raise ValueError("The micro insert uses a dedicated refinement procedure")
    if insert and even_only:
        raise ValueError("The micro insert already reserves odd chunk planes, not axial eighths")
    report = {
        "sample": pair.name,
        "fixed": pair.fixed.id,
        "moving": pair.moving.id,
        "even_bands_only": even_only,
        "thumbnails": [],
    }
    inputs = []

    def level(scan, index, count):
        s = resolution(scan, index, count, mirror)
        inputs.append(s)
        return s

    progress("Reading masked level-5 CT")
    fixed = _fetch(level(pair.fixed, 5, workers), report)
    moving = _fetch(level(pair.moving, 5, workers), report)
    if insert:
        start, rows, centres, linear = _micro.estimate(
            pair, fixed, moving, level(pair.fixed, 3, workers), workers, progress
        )
        report.update(start=start, native_split="even_chunk_planes")
        # Fringe polarity differs between scans. The intermediate tiles only
        # identify the footprint. Fit on native CT at the same physical pitch.
        m = f = np.empty((0, 3))
        moving_level = 2
        del fixed
    elif twofold:
        start, crop, rows, m, f, centres, linear = _interior.estimate(
            pair, fixed, moving, level(pair.fixed, 4, workers), workers, even_only, progress
        )
        report["start"] = start
        if crop is not None:
            report["thumbnails"].append(crop)
        report["row_fixed_step"] = 4 if start["thin"] else 2
        report["row_moving_step"] = 2 if start["thin"] else 1
        moving_level = 1
        del fixed
    else:
        model, stats = align_overview(pair, fixed, moving, workers)
        del fixed
        report["start"] = {**stats, "matrix": model.tolist()}
        progress(f"Matched {stats['method']} with yaw {stats['yaw']} degrees")
        dst = level(pair.fixed, 3, workers)
        corners = np.indices((2, 2, 2)).reshape(3, -1).T * pair.moving.shape[::-1]
        z = (corners @ model[2, :3] + model[2, 3]) / 8
        first, last = max(0, int(z.min()) - 2), min(dst.shape[0], int(z.max()) + 3)
        data = _fetch(dst, report, first, last)
        rows = reg.measure(
            data, moving, model, first, workers, partial_fixed=stats.get("partial_fixed", False)
        )
        del data
        m, f = reg.landmarks(rows)
        centres = _spot_locations(pair, rows, moving, model, even_only)
        linear = model[:, :3]
        moving_level = 2
    accepted = start["inliers"] if insert else len(reg.accepted(rows))
    report.update(tiles=len(rows), accepted=accepted, landmarks=len(m))
    progress(f"Checking {len(centres[0])} native CT patches after matching {accepted} tiles")
    native = (level(pair.fixed, 0, min(3, workers)), level(pair.moving, moving_level, 1))
    spots = _match_spots(
        *centres,
        linear,
        native,
        workers,
        step=1 << moving_level,
        tissue_only=report["start"].get("thin", False),
    )
    if insert:
        valid = spots[(spots[:, 9] > 0.72) & np.isfinite(spots).all(1)]
        if len(valid) < max(16, len(spots) // 3):
            raise ValueError(f"Native CT did not confirm micro CT alignment ({len(valid)} matches)")
    else:
        valid = native_offsets(spots, rigid_start=report["start"].get("thin", False))
    report.update(
        native=len(spots), confirmed=len(valid), native_median=np.median(valid[:, 6:9], 0).tolist()
    )
    doc, costs = calibrated_spline(pair, m, f, valid)
    report["initial_smoothing"] = doc["deformation"]["regularisation"]
    if extra_native:
        progress(f"Testing the fit on up to {extra_native} additional native CT locations")
        extra, warp = _residual.observe(
            pair,
            moving,
            spots,
            doc,
            core,
            native,
            workers,
            extra_native,
            even_only,
            step=1 << moving_level,
        )
        old = np.column_stack((doc["moving_landmarks"], doc["fixed_landmarks"]))
        choice, report["additional"] = _residual.select(core, old, extra, warp.inverted().apply)
        if choice is not None:
            x, y, weights, lam = choice
            doc = fit_spline(pair, x, y, lam=lam, weights=weights)
        spots = np.vstack((spots, extra))
    report["reads"] = [
        {
            "array": src.location,
            "chunks": src.chunks_read,
            "missing": src.missing,
            "bytes": src.bytes_fetched,
        }
        for src in inputs
    ]
    report.update(
        calibration_costs=costs,
        smoothing=doc["deformation"]["regularisation"],
        tissue_threshold=None if insert else reg.tissue_floor(moving),
    )
    return doc, report, rows, spots
