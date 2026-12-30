"""Align a short, laterally truncated high-resolution scan from the texture inside it.

In a mosaic the silhouette can be almost entirely the instrument's aperture.
Look for interior contrast at the same physical scale in the two volumes.
The two scans can have opposite ends up, but may not be mirror images.
"""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import fft
from scipy import ndimage as ndi
from scipy.spatial.transform import Rotation

from . import _registration as reg


def _shrink(volume, k):
    z, y, x = np.array(volume.shape) // k
    if min(x, y, z) < 1:
        raise ValueError("Empty thumbnail")
    blocks = volume[: z * k, : y * k, : x * k].reshape(z, k, y, k, x, k)
    return np.rint(blocks.mean((1, 3, 5), dtype="f")).astype("u1")


def _texture(image, radius, sigma):
    """Local difference of means. Exclude air from both averages."""
    v = image.astype("f")
    paper = v > 25
    if not paper.any():
        raise ValueError("No visible tissue for interior registration")
    v = (v / np.median(v[paper])).clip(0, 1.8)
    mask = paper.astype("f")

    def blur(a, width):
        return ndi.gaussian_filter(a, width, mode="constant")

    def mean(s):
        return blur(v * mask, s) / blur(mask, s).clip(0.05)

    diff = mean(sigma) - mean(radius)
    weight = np.clip((blur(mask, 0.8) - 0.62) / 0.25, 0, 1)
    scale = np.sqrt(blur(weight * diff * diff, 2) + 0.001)
    return np.clip(diff / scale, -2, 2) * weight


def _coarse(fixed, moving, scale, workers):
    """Search translations by FFT for each candidate yaw and orientation."""
    a = _texture(_shrink(fixed, 2), 2, 0.48)
    b = _texture(_shrink(moving, 2), 2, 0.48)
    radius = int(np.ceil(np.linalg.norm(b.shape[1:]) * scale / 2 + 1))
    depth = int(np.ceil(len(b) * scale / 2 + 1))
    mid = np.array([radius, radius, depth])
    shape = tuple(2 * mid[::-1])
    # A small overhang can wrap in this proposal pass. Evaluate only in-bounds
    # centres. The rigid solver and all patch checks below use zero padding.
    size = tuple(fft.next_fast_len(max(n, k)) for n, k in zip(a.shape, shape, strict=True))
    if np.prod(size) > 24_000_000:
        raise ValueError("Interior registration overview is too large")
    spectrum = fft.rfftn(a, s=size, workers=workers)
    pivot = np.array(b.shape[::-1]) / 2 - 0.5
    guard = min(max(0, depth - 5), (len(a) - 1) // 2)
    best = None
    for flip in (False, True):
        for angle in range(0, 360, 6):
            rot = Rotation.from_rotvec([0, 0, np.deg2rad(angle)]).as_matrix()
            if flip:
                rot[:, 1:] *= -1
            rev = rot.T / scale
            target = ndi.affine_transform(
                b,
                rev[::-1, ::-1],
                offset=(pivot - rev @ mid)[::-1],
                output_shape=shape,
                order=1,
            )
            ft = fft.rfftn(target, s=size, workers=workers)
            cc = fft.irfftn(spectrum * ft.conj(), s=size, workers=workers)
            cc = np.roll(cc, mid[::-1], (0, 1, 2))
            interior = cc[guard : len(a) - guard, : a.shape[1], : a.shape[2]]
            pos = np.unravel_index(interior.argmax(), interior.shape)
            score = float(interior[pos]) / max(float((target**2).sum()), 1e-6)
            if best is None or score > best[0]:
                centre = np.array(pos[::-1]) + [0, 0, guard] + 0.5
                shift = (centre - rot @ (pivot + 0.5) * scale) * 2
                best = score, rot, shift, angle, flip
    return best


def _refine(fixed, moving, scale, rot, translation):
    """Estimate tilt and subvoxel translation using a robust loss on interior tissue."""
    mass = ndi.gaussian_filter((moving > 28).astype("f"), 1.2, mode="constant")
    points = np.argwhere(mass > 0.85)
    if len(points) < 64:
        raise ValueError("Too little interior tissue")
    points = points[:: max(1, len(points) // 62000)]
    positions = (points[:, ::-1] + 0.5) * scale
    centre = positions.mean(0)
    offsets = positions - centre
    origin = rot @ centre + translation
    scores = []
    for radius, sigma in ((4, 1.6), (2.5, 0.82), (1.7, 0.54)):
        a = _texture(fixed, radius, sigma)
        b = _texture(moving, radius / scale, sigma / scale)[tuple(points.T)].astype(float)
        arrays = [a, *np.gradient(a)[::-1]]
        for _ in range(20):
            dirs = offsets @ rot.T
            xyz = (dirs + origin - 0.5).T[::-1]
            pred, *grad = [ndi.map_coordinates(u, xyz, order=1) for u in arrays]
            residual = pred - b
            w = 1 / np.sqrt(1 + np.square(residual / 0.8))
            jac = np.stack(grad, axis=1)
            q = np.column_stack([np.cross(dirs, jac), jac])
            step = -np.linalg.solve((q.T * w) @ q + np.eye(6) * 1e-4, (q.T * w) @ residual)
            rot = Rotation.from_rotvec(0.68 * step[:3]).as_matrix() @ rot
            origin += 0.68 * step[3:]
            if max(abs(step[:3])) < 1e-5 and max(abs(step[3:])) < 0.001:
                break
        corr = float(np.corrcoef(pred, b)[0, 1]) if pred.std() and b.std() else 0.0
        scores.append(corr)
        del arrays, a
    if not np.isfinite(scores).all() or scores[-1] < 0.52:
        raise ValueError("Could not match the interiors of the two scans")
    return rot, origin - rot @ centre, scores


def overview(fixed, moving, ratio, workers):
    """Fallback when the fine scan omits part of the specimen's outer edge."""
    source = _shrink(moving, 4)
    scale = ratio * 4
    peak, rot, shift, yaw, flip = _coarse(fixed, source, scale, min(4, workers))
    rot, shift, scores = _refine(fixed, source, scale, rot, shift)
    model = np.c_[rot * ratio, 32 * shift + rot.sum(1) * (0.5 * ratio) - 0.5]
    return model, {"yaw": yaw, "end_for_end": flip, "peak": peak, "correlations": scores}


def align(fixed, moving, ratio, workers):
    """Input level 5. Return a matrix in virtual voxel units (4 fixed, 2 moving)."""
    f, m = _shrink(fixed, 4), _shrink(moving, 8)
    scale = 2 * ratio
    peak, rot, shift, yaw, flip = _coarse(f, m, scale, min(4, workers))
    rot, shift, scores = _refine(f, m, scale, rot, shift)
    model = np.c_[rot * (ratio / 2), 32 * shift + rot.sum(1) * (ratio / 4) - 0.5]
    return model, {"yaw": yaw, "end_for_end": flip, "peak": peak, "correlations": scores}


def _rescale(model):
    """Halve the virtual unit in both scans, preserving the half-voxel origin."""
    mat = model.copy()
    mat[:, 3] = 2 * model[:, 3] + 0.5 - model[:, :3].sum(1) * 0.5
    return mat


def _closer(pair, model, previous, moving, dest, workers):
    """Match at levels 4 and 5, initialized from a lower-resolution displacement field."""
    mat = _rescale(model)
    corners = np.indices((2, 2, 2)).reshape(3, -1).T * pair.moving.shape[::-1]
    box = (corners @ mat[:, :3].T + mat[:, 3]) / 8
    low = np.maximum(0, np.floor(box.min(0) - 4).astype(int))
    high = np.minimum(dest.shape[::-1], np.ceil(box.max(0) + 4).astype(int))
    fixed = dest.crop(low, high)
    report = {
        "origin": low.tolist(),
        "shape": list(fixed.shape),
        "sha256": hashlib.sha256(fixed).hexdigest(),
    }
    threshold = reg.tissue_floor(moving)
    points = []
    for ijk in np.ndindex(*(n // 48 for n in moving.shape[::-1])):
        pt = np.array(ijk) * 48 + 24
        tissue = moving[tuple(slice(i - 20, i + 21, 2) for i in pt[::-1])]
        if (tissue > threshold).mean() > 0.60:
            points.append(pt)
    if not points:
        raise ValueError("No finer CT matches to check")
    pts = np.array(points)
    loc = (pts * 32 + 15.5) @ mat[:, :3].T + mat[:, 3]
    estimates = 2 * reg.local_fit(reg.accepted(previous), (loc - 0.5) / 2)

    def one(i):
        local = mat.copy()
        local[:, 3] += estimates[i] - 8 * low
        row = reg.observe(fixed, moving, local, pts[i])
        row[3:6] += 8 * low - estimates[i]
        row[6:9] += estimates[i]
        row[11:] += estimates[i]
        return row

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(one, range(len(pts))))
    return np.array(rows), report


def probe_centres(rows, moving, model, even_only, depth, *, thin=False):
    """Choose level-1 fine chunks on tissue, then predict native fixed centres."""
    good = reg.accepted(rows)
    index = (good[:, :3] / 128).astype(int)
    centers = []
    threshold = min(35, reg.tissue_floor(moving))
    for point in index:
        if even_only and (8 * (point[2] * 256 + 128) // depth) % 2:
            continue
        mid = point * 4 + 2
        cell = moving[tuple(slice(i - 3, i + 3) for i in mid[::-1])]
        if (cell > threshold).mean() > 0.91:
            centers.append(point * 256 + 127.5)
    if len(centers) < 16:
        raise ValueError("Too little native tissue for calibration")
    x = np.array(centers)
    y = ((x - 0.5) / 2) @ model[:, :3].T + model[:, 3]
    ids = reg.cover(y, 120 if thin else 320, 420)
    if thin:
        # On fragments the perimeter dominates local shifts in the pyramid.
        # Use only the global prediction, then measure directly on native CT.
        return x[ids], 4 * y[ids] + 1.5
    return x[ids], 4 * (y[ids] + reg.local_fit(good, y[ids])) + 1.5


def strain_start(pair, model, rows):
    """Recenter the native search when coherent strain exceeds its 18-voxel radius.

    A small number of observations can also come from a long, narrow scan.
    Even 1% scale drift can move the ends outside the native search box.
    Pyramid units here span four fixed and two moving voxels.
    """
    good = reg.accepted(rows)
    if len(good) < 24 or np.linalg.matrix_rank(good[:, :3] - good[:, :3].mean(0)) < 3:
        return model
    before = np.median(np.linalg.norm(good[:, 6:9], axis=1))
    if before * 4 <= 18:
        return model
    targets = good[:, 3:6] + good[:, 6:9]
    fit = reg.affine(good[:, :3], targets)
    errors = targets - (good[:, :3] @ fit[:, :3].T + fit[:, 3])
    after = np.median(np.linalg.norm(errors, axis=1))
    if 3 * after >= before or not pair.valid_linear(2 * fit[:, :3]):
        return model
    return fit


def estimate(pair, fixed, moving, level4, workers, even_only, progress):
    """Return knots and native probe locations in level-zero XYZ units."""
    model, start = align(fixed, moving, pair.scale, workers)
    progress(f"Matched interior texture at yaw {start['yaw']} degrees")
    half = _shrink(moving, 2)
    rough = reg.measure(fixed, half, model, 0, workers)
    # A thin fragment can leave every box mostly empty. Measure overlapping
    # boxes if tissue is sparse, retaining the same correlation and native
    # confirmation thresholds. A poor correlation never selects this branch.
    thin = len(rough) < 96
    start["thin"] = thin
    if thin:
        progress("Sparse tissue. Measuring overlapping regions.")
        rough = reg.measure(fixed, half, model, 0, workers, sparse=True)
    reg.landmarks(rough)
    if thin:
        prior = strain_start(pair, model, rough)
        if not np.array_equal(prior, model):
            start["rigid_virtual_matrix"] = model.tolist()
            model = prior
            progress("Recentered the native search using coherent CT displacements")
    centres = probe_centres(rough, half, model, even_only, pair.moving.shape[0], thin=thin)
    start["virtual_matrix"] = model.tolist()
    start["virtual_fixed_step"] = 4
    start["virtual_moving_step"] = 2
    start["coarse_tiles"] = len(rough)
    if thin:
        empty = np.empty((0, 3))
        return start, None, rough, empty, empty, centres, 2 * model[:, :3]
    rows, thumbnail = _closer(pair, model, rough, moving, level4, workers)
    x, y = reg.landmarks(rows)
    return start, thumbnail, rows, x, 2 * y + 0.5, centres, 2 * model[:, :3]
