"""Cross-check a coarse-to-detail warp with a second set of native CT observations.

The first pass finds the scroll and estimates its strain. This pass measures
what is left between those knots. Each new measurement costs two chunk reads
regardless of orientation, one from each of the two scans.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from . import _registration as reg


def _occupancy(moving, width):
    """Fraction of tissue at level 5 inside each complete moving chunk."""
    nz, ny, nx = np.array(moving.shape) // width
    out = np.empty((nz, ny, nx), dtype="f")
    for i in range(nz):
        row = moving[i * width : (i + 1) * width, : ny * width, : nx * width]
        tissue = (row > 25).reshape(width, ny, width, nx, width)
        out[i] = tissue.mean((0, 2, 4), dtype="f")
    return out


def locate(pair, moving, first, predict, limit, even_only, *, step=2):
    """Cover the material while preferring overlap between the two native chunks."""
    pitch = 128 * step
    index = np.argwhere(_occupancy(moving, pitch // 32) > 0.84)[:, ::-1].copy()
    index = index[((index + 1) * pitch <= pair.moving.shape[::-1]).all(1)]
    if even_only:
        band = (index[:, 2] * pitch + pitch // 2) * 8 // pair.moving.shape[0]
        index = index[band % 2 == 0]
    x = index * pitch + (pitch - 1) * 0.5
    x = x[cKDTree(first).query(x)[0] > 0.8 * pitch]
    if not len(x):
        return x, x.copy()
    if len(x) > 60_000:
        # Bound work and memory on the largest mosaics. A fixed seed keeps
        # the prefix identical when the user increases the sampling budget.
        x = x[np.random.default_rng(3021).choice(len(x), 60_000, replace=False)]
    y = np.concatenate([predict(x[i : i + 1500]) for i in range(0, len(x), 1500)])
    target = (y + 0.5) // 128
    valid = ((target >= 0) & ((target + 1) * 128 <= pair.fixed.shape[::-1])).all(1)
    x, y = x[valid], y[valid]
    if not len(x):
        return x, y
    offset = np.max(np.abs((y + 0.5) % 128 - 64), axis=1)
    penalty = np.maximum(offset - 14, 0) / 50
    points = y.astype("f")
    priority = (1 - 0.35 * penalty).astype("f")
    i = np.argmin(penalty + np.linalg.norm(y - y.mean(0), axis=1) / 5000)
    d2 = np.full(len(y), np.inf, dtype="f")
    keep = []
    for _ in range(min(limit, len(x))):
        keep.append(i)
        delta = points - points[i]
        np.minimum(d2, np.einsum("ij,ij->i", delta, delta), out=d2)
        i = np.argmax(priority * d2)
        if d2[i] < 155**2:
            break
    return x[keep], y[keep]


def measure(x, y, inverse, fixed, moving, *, step=2):
    """Correlate inside one chunk on each side, in the coordinate system of fixed."""
    source = (x // (step * 128)).astype(int)
    dest = ((y + 0.5) // 128).astype(int)
    raw = moving.chunk(tuple(source[::-1]))
    ref = fixed.chunk(tuple(dest[::-1]))
    if raw is None or ref is None:
        return np.zeros(4)
    start = np.clip(np.rint(y - 39.5) - dest * 128, 0, 48).astype(int)
    target = ref[tuple(slice(i, i + 80) for i in start[::-1])]
    # x is the centre of the moving chunk. y need not be the centre
    # of its fixed counterpart, so translate both arrays by the same offset.
    sample = ndi.affine_transform(
        raw,
        inverse[::-1, ::-1],
        offset=(inverse @ (start + 128 * dest - y) + 63.5)[::-1],
        output_shape=target.shape,
        order=1,
        output="f",
    )
    delta, score = reg.correlation_shift(target, sample, radius=10, steps=5, tissue_only=True)
    return np.r_[delta, score]


def observe(pair, moving, previous, doc, core, sources, workers, limit, even_only, *, step):
    fixed, fine = sources
    if fixed.chunks != (128,) * 3 or fine.chunks != (128,) * 3:
        raise ValueError("Expected 128³ chunks for both native inputs")
    matrix = np.asarray(doc["transformation_matrix"])
    warp = core.correction_from_json(matrix, doc["deformation"])
    x, y = locate(pair, moving, previous[:, :3], warp.apply, limit, even_only, step=step)
    inverse = np.linalg.inv(matrix[:, :3]) / step

    def one(i):
        return measure(x[i], y[i], inverse, fixed, fine, step=step)

    with ThreadPoolExecutor(max_workers=min(5, workers)) as pool:
        offsets = list(pool.map(one, range(len(x))))
    return np.column_stack([x, y, np.asarray(offsets).reshape(-1, 4)]), warp


def _observations(old, observations, prior):
    x = np.vstack((old[:, :3], observations[:, :3]))
    y = np.vstack((old[:, 3:], observations[:, 3:6] + observations[:, 6:9]))
    confidence = np.clip((observations[:, 9] - 0.60) / 0.24, 0.05, 1.0)
    weights = np.r_[np.full(len(old), prior), confidence**2]
    return x, y, weights


def _error(core, train, check, prior, lam, old):
    x, y, weights = _observations(old, train, prior)
    # Villa fits the inverse spline separately in fixed coordinates. Omit
    # the unused forward solve and degrees of freedom during validation.
    affine = reg.affine(y, x)
    shift = x - (y @ affine[:, :3].T + affine[:, 3])
    fit = core.fit_deformable(shift, y, lam, with_edf=False, point_weights=weights)
    target = check[:, 3:6] + check[:, 6:9]
    pred = target @ affine[:, :3].T + affine[:, 3] + fit.apply(target)
    return np.linalg.norm(pred - check[:, :3], axis=1)


def select(core, old, extra, inverse):
    """Keep a change only for a >=5% improvement on independent CT probes.

    The original fit did not use any of the new displacement measurements.
    For a candidate fit, each validation point is left out of its training
    fold. Scores are in fine voxels even if the two scanners differ in pitch.
    """
    finite = np.isfinite(extra).all(1)
    training = finite & (extra[:, 9] > 0.72)
    validation = finite & (extra[:, 9] > 0.78)
    info = {
        "observed": len(extra),
        "training": int(training.sum()),
        "validation": int(validation.sum()),
        "refitted": False,
    }
    if training.sum() < 256 or validation.sum() < 80:
        return None, info
    checked = extra[validation]
    target = checked[:, 3:6] + checked[:, 6:9]

    def loss(error):
        return float(np.mean(np.hypot(error, 1) - 1))

    initial = loss(np.linalg.norm(inverse(target) - checked[:, :3], axis=1))
    folds = np.arange(len(extra)) % 4
    trials = []
    for prior in (0.05, 0.25, 1.0):
        for lam in (0.01, 0.1, 0.5):
            errors = []
            for k in range(4):
                train = extra[training & (folds != k)]
                check = extra[validation & (folds == k)]
                if len(check):
                    errors.append(_error(core, train, check, prior, lam, old))
            trials.append({"prior": prior, "smoothing": lam, "loss": loss(np.concatenate(errors))})
    best = min(trials, key=lambda t: t["loss"])
    info.update(initial_loss=initial, trials=trials, selected_loss=initial)
    if initial <= 0 or best["loss"] > 0.95 * initial:
        return None, info
    info.update(refitted=True, prior=best["prior"], selected_loss=best["loss"])
    observations = _observations(old, extra[training], best["prior"])
    return (*observations, best["smoothing"]), info
