"""Start a scan registration using CT only. Coordinates in transforms are native XYZ.

The first pass matches the silhouette, then the density, of two masked
level-5 scans. The second measures local translations on a grid where
level 5 of the moving scan and level 3 of the fixed scan have similar
physical pitch. Only this module knows about the thumbnail levels.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import fft
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def _rays(img):
    """Occupancy along rays about the section centroid, normalized per section."""
    n, h, w = img.shape
    y, x = np.ogrid[:h, :w]
    angle = (np.pi / 180) * np.arange(360, dtype="f")
    ray = np.arange(1, max(h, w), dtype="f")[:, None] * np.exp(1j * angle)
    centres, profiles = [], []
    for i in range(0, n, 12):
        mask = np.clip((img[i : i + 12].astype("f") - 28) / 48, 0, 1)
        weight = mask.sum((-2, -1)).clip(1)
        cx = mask.sum(-2) @ x[0] / weight
        cy = mask.sum(-1) @ y[:, 0] / weight
        centres.append(np.stack([cx, cy], 1))
        for a, b, section in zip(cx, cy, mask, strict=True):
            values = ndi.map_coordinates(section, [b + ray.imag, a + ray.real], order=1)
            profiles.append(values.sum(0))
    features = np.stack(profiles)
    features -= features.mean(-1, keepdims=True)
    features /= np.linalg.norm(features, axis=-1, keepdims=True).clip(0.1)
    return np.concatenate(centres), features


def _locate(fixed, source, scale):
    """Correlate radial profiles, allowing partial Z overlap and both end orientations."""
    shape = tuple(np.floor(np.array(source.shape) * 4 * scale).astype(int))
    small = ndi.affine_transform(
        source,
        np.eye(3) / (4 * scale),
        offset=0.5 / (4 * scale) - 0.5,
        output_shape=shape,
        order=1,
    )
    p, f = _rays(fixed)
    n, m = len(fixed), len(small)
    options = []
    for flip in (False, True):
        q, g = _rays(small[::-1, ::-1] if flip else small)
        scores = fftconvolve(np.tile(f, (1, 2)), g[::-1, ::-1], mode="full")[:, 359:719]
        i, yaw = np.unravel_index(scores.argmax(), scores.shape)
        z = int(i) - m + 1
        peak = float(scores[i, yaw] / min(n, m))
        options.append((peak, int(yaw), z, flip, q, g))
    peak, yaw, z, flip, q, g = max(options, key=lambda item: item[0])
    if peak < 0.35:
        raise ValueError(f"No reliable axial match (peak {peak:.3f})")
    rotation = Rotation.from_rotvec([0, 0, np.deg2rad(yaw)]).as_matrix()
    a, b = max(z, 0), max(-z, 0)
    overlap = min(n - a, m - b)
    valid = (np.linalg.norm(f[a : a + overlap], axis=1) > 0.7) & (
        np.linalg.norm(g[b : b + overlap], axis=1) > 0.7
    )
    if not valid.any():
        raise ValueError("No common axial profile")
    delta = p[a : a + overlap] + 0.5 - (q[b : b + overlap] + 0.5) @ rotation[:2, :2].T
    translation = np.r_[np.median(delta[valid], axis=0), z]
    if flip:
        # Rotating about X also reverses Y. Never reflect the papyrus.
        translation += rotation @ [0, small.shape[1], small.shape[0]]
        rotation[:, 1:] *= -1
    return rotation, translation, {"z": z, "yaw": yaw, "end_for_end": flip, "silhouette": peak}


def _occupancy(img):
    return ((img - 16) / 46).clip(0, 1)


def _density(img):
    papyrus = img[img > 40]
    if not papyrus.size:
        raise ValueError("No papyrus to register")
    return (img / np.median(papyrus)).clip(0, 1.5)


def _rigid(fixed, source, scale, rotation, translation):
    """Fit tilt and translation without allowing a thin fragment to collapse."""
    a = ndi.gaussian_filter(fixed.astype("f"), 0.67)
    b = ndi.gaussian_filter(source, 0.67)
    # Include the air on both sides. A small rotation can move a thin
    # fragment right out of a sample consisting only of tissue.
    select = np.argwhere(ndi.maximum_filter(b, size=9) > 30)
    select = select[:: max(1, len(select) // 63000)]
    if len(select) < 32:
        raise ValueError("No papyrus to register")
    xyz = (select[:, ::-1] + 0.5) * (scale * 4)
    centre = xyz.mean(0)
    axis = xyz - centre
    target = rotation @ centre + translation
    for sigma, mask in ((4, True), (2, True), (1, True), (0.65, True), (1.5, False), (0.68, False)):
        ref = ndi.gaussian_filter(_occupancy(a) if mask else _density(fixed.astype("f")), sigma)
        val = ndi.gaussian_filter(_occupancy(b) if mask else _density(source), sigma)[
            tuple(select.T)
        ]
        arrays = [ref, *np.gradient(ref)[::-1]]
        tolerance = 0.3 if mask and sigma >= 1.1 else 0.15
        for _ in range(21):
            rel = axis @ rotation.T
            loc = (rel + target - 0.5).T[::-1]
            dst, *grad = [ndi.map_coordinates(img, loc, order=1) for img in arrays]
            residual = dst - val
            w = 1 / np.sqrt(1 + np.square(residual / tolerance))
            gradient = np.stack(grad, axis=1)
            jac = np.column_stack([np.cross(rel, gradient), gradient])
            jt = jac.T * w
            step = -np.linalg.solve(jt @ jac + np.eye(6) * 0.01, jt @ residual)
            rotation = Rotation.from_rotvec(0.85 * step[:3]).as_matrix() @ rotation
            target += 0.85 * step[3:]
            if max(abs(step[:3])) < 1e-5 and max(abs(step[3:])) < 0.001:
                break
        del arrays, ref
    corr = float(np.corrcoef(dst, val)[0, 1]) if dst.std() and val.std() else 0.0
    if not np.isfinite(corr) or corr < 0.6:
        raise ValueError("The two thumbnails did not register reliably")
    return rotation, target - rotation @ centre, corr


def align(fixed, moving, scale):
    """Find a proper moving → fixed transform from masked level-5 scans.

    Scale is moving voxel size divided by fixed voxel size. Positions
    in the fit use voxel corners. Return centre-based native XYZ.
    """
    if not 0.16 <= scale <= 0.34:
        raise ValueError("Expected a threefold to sixfold difference in voxel size")
    n, h, w = [i // 4 for i in moving.shape]
    if min(*fixed.shape, min(n, h, w) * scale * 4) < 8:
        raise ValueError("Scan too small for a registration")
    source = moving[: n * 4, : h * 4, : w * 4].reshape(n, 4, h, 4, w, 4).mean((1, 3, 5), dtype="f")
    rotation, translation, report = _locate(fixed, source, scale)
    # Fit on the shorter physical span when the coarse acquisition cuts
    # through the scroll. Including out-of-view tissue as air in the loss
    # depresses the correlation and biases the axial displacement.
    pitch = 4 * scale
    if n * pitch > 1.25 * len(fixed):
        # _rigid takes source coordinates in units of four target voxels
        # at scale 1. Invert the pose in corner coordinates, then undo it.
        inverse, offset, corr = _rigid(
            source, fixed.astype("f"), 0.25 / pitch, rotation.T, -rotation.T @ translation / pitch
        )
        rotation = inverse.T
        translation = -pitch * rotation @ offset
        report["partial_fixed"] = True
    else:
        rotation, translation, corr = _rigid(fixed, source, scale, rotation, translation)
    report["correlation"] = corr
    return np.c_[rotation * scale, 32 * translation + rotation.sum(1) * (0.5 * scale) - 0.5], report


def tissue_floor(moving):
    """Avoid starving dark scans of probes while excluding empty space."""
    values = moving[::7, ::7, ::7]
    positive = values[values > 0]
    return max(25, min(55, int(0.72 * np.median(positive)))) if positive.size else 55


def _features(img, tissue_only=False):
    q = img.astype("f")
    if tissue_only:
        # The two sides of a thin strip can dominate the spectrum even
        # when its interior has been replaced by unrelated CT.
        mask = (q > 25).astype("f")
        q *= mask
        inner = ndi.gaussian_filter(mask, 0.98)
        outer = ndi.gaussian_filter(mask, 3.8)
        contrast = ndi.gaussian_filter(q, 0.98) / inner.clip(0.05)
        contrast -= ndi.gaussian_filter(q, 3.8) / outer.clip(0.05)
        contrast *= ((inner - 0.8) / 0.19).clip(0, 1)
        contrast[abs(contrast) < 0.01] = 0
    else:
        contrast = ndi.gaussian_filter(q, 0.98) - ndi.gaussian_filter(q, 3.8)
    w = np.hanning(img.shape[0]).astype("f") ** 0.62
    result = np.clip(contrast, -35, 35) * w[:, None, None] * w[None, :, None] * w[None, None, :]
    return result / np.linalg.norm(result).clip(1e-6)


def correlation_shift(fixed, moving, radius, steps=10, *, tissue_only=False):
    """Return XYZ displacement to add to moving points and normalized correlation.

    Search whole voxels with an FFT, then evaluate a small joint 3D grid
    around that peak by separable matrix multiplication. Sheets give
    oblique, highly elongated peaks that three independent 1D fits miss.
    """
    n = len(fixed)
    spectrum = (
        fft.fftn(_features(fixed, tissue_only)) * fft.fftn(_features(moving, tissue_only)).conj()
    )
    if radius:
        ii = np.arange(-radius, radius + 1)
        scores = fft.ifftn(spectrum).real[np.ix_(ii, ii, ii)]
        peak = np.array(np.unravel_index(scores.argmax(), scores.shape)) - radius
    else:
        peak = np.zeros(3)
    region = np.arange(-steps, steps + 1, dtype="f") / steps
    position = peak.astype("f")[:, None] + region
    kernel = np.exp(2j * np.pi * (position[:, :, None] * fft.fftfreq(n).astype("f")))
    tmp = kernel[0] @ spectrum.reshape(n, n * n)
    tmp = tmp.reshape(len(region), n, n) @ kernel[2].T
    values = (kernel[1] @ tmp).real / n**3
    pos = np.array(np.unravel_index(values.argmax(), values.shape))
    score = values[tuple(pos)]
    eye = np.eye(3, dtype=int)
    lo = values[tuple(np.clip(pos - eye, 0, 2 * steps).T)]
    hi = values[tuple(np.clip(pos + eye, 0, 2 * steps).T)]
    frac = 0.5 * (hi - lo) / np.maximum(2 * score - hi - lo, 1e-7)
    return (peak + (pos - steps + frac.clip(-0.5, 0.5)) / steps)[::-1], float(score)


def observe(fixed, moving, model, centre, fixed_z=0, *, tissue_only=False):
    """Match a 48³ tile, then resample at the corrected centre.

    Rows hold moving XYZ, initial fixed XYZ, final displacement, two
    correlations, and the first displacement. All positions and offsets
    are in native voxels. fixed_z is the first slice at fixed level 3.
    """
    b = centre * 32 + 15.5
    a = model[:, :3] @ b + model[:, 3]
    start = centre - 24
    tile = moving[tuple(slice(i, i + 48) for i in start[::-1])]
    matrix = model[:, :3] * 4
    first = (a - 3.5) / 8 - [0, 0, fixed_z] + matrix @ (start - centre)
    delta = np.zeros(3)
    scores = []
    for radius in (13, 0):
        ref = ndi.affine_transform(
            fixed,
            matrix[::-1, ::-1],
            offset=(first + delta / 8)[::-1],
            output_shape=tile.shape,
            order=1,
            output="f",
        )
        shift, score = correlation_shift(ref, tile, radius, tissue_only=tissue_only)
        delta += 32 * (model[:, :3] @ shift)
        if radius:
            initial = delta.copy()
        scores.append(score)
    return np.r_[b, a, delta, scores, initial]


def measure(fixed, moving, model, fixed_z, workers, *, sparse=False, partial_fixed=False):
    cutoff = tissue_floor(moving)
    stride, fraction = (16, 0.25) if sparse else (32, 0.62)
    if partial_fixed:
        origin = np.array([0, 0, fixed_z]) * 8
        extent = np.array(fixed.shape[::-1]) * 8
        margin = 20 * 32 * np.linalg.norm(model[:, 0])

    def centres():
        for ijk in np.ndindex(*[max(0, (n - 48) // stride + 1) for n in moving.shape[::-1]]):
            p = np.array(ijk) * stride + 24
            if partial_fixed:
                location = model[:, :3] @ (p * 32 + 15.5) + model[:, 3] - origin
                if np.any((location < margin) | (location >= extent - margin)):
                    continue
            tissue = moving[tuple(slice(u - 20, u + 21, 2) for u in p[::-1])]
            if (tissue > cutoff).mean() > fraction:
                yield p

    def one(point):
        return observe(fixed, moving, model, point, fixed_z, tissue_only=sparse)

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(one, centres()))
    return np.array(rows).reshape(-1, 14)


def accepted(rows):
    """Filter weak and inconsistent matches without using a test surface."""
    change = np.linalg.norm(rows[:, 6:9] - rows[:, 11:], axis=1)
    return rows[(rows[:, 10] > 0.72) & (change < 8) & np.isfinite(rows).all(1)]


def local_fit(matches, points):
    """Robust local linear displacement in the initial fixed frame."""
    if len(matches) < 16:
        raise ValueError("Too few correlated tiles to measure deformation")
    distance, ix = cKDTree(matches[:, 3:6]).query(points, k=16)
    near = matches[ix]
    offsets = (near[:, :, 3:6] - points[:, None, :]) / 310
    delta = near[:, :, 6:9]
    q = np.concatenate((np.ones_like(delta[:, :, :1]), offsets), 2)
    w = (1 / (1 + (distance / 310) ** 2)) ** 2 * near[:, :, 10] ** 3
    weights = w
    for _ in range(3):
        m = q.transpose(0, 2, 1) * weights[:, None, :]
        v = np.linalg.solve(m @ q + np.diag([0.00001, 0.001, 0.001, 0.001]), m @ delta)
        weights = w / np.sqrt(1 + ((q @ v - delta) ** 2).sum(2))
    return v[:, 0, :]


def cover(points, spacing, limit):
    """Cover even thin regions using a deterministic farthest-point subset."""
    keep = []
    i = int(np.argmin(np.linalg.norm(points - points.mean(0), axis=1)))
    distance = np.full(len(points), np.inf)
    for _ in range(min(len(points), limit)):
        keep.append(i)
        distance = np.minimum(distance, np.square(points - points[i]).sum(1))
        i = int(np.argmax(distance))
        if distance[i] < spacing**2:
            break
    return keep


def landmarks(rows):
    """Compress a dense displacement field to a manageable set of spline knots."""
    matches = accepted(rows)
    if len(matches) < max(24, len(rows) // 3):
        raise ValueError(f"Unreliable matches ({len(matches)} of {len(rows)} tiles)")
    knots = matches[cover(matches[:, 3:6], 310, 880)]
    if len(knots) < 16 or np.linalg.matrix_rank(knots[:, :3] - knots[:, :3].mean(0)) < 3:
        raise ValueError("The scan overlap has insufficient 3D extent")
    return knots[:, :3], knots[:, 3:6] + local_fit(matches, knots[:, 3:6])


def affine(moving, fixed):
    design = np.column_stack([moving, np.ones(len(moving))])
    p = np.linalg.lstsq(design, fixed, rcond=None)[0]
    for _ in range(7):
        norm = np.linalg.norm(design @ p - fixed, axis=1)
        w = (1 + (norm / 3) ** 2) ** (-0.25)
        p = np.linalg.lstsq(design * w[:, None], fixed * w[:, None], rcond=None)[0]
    return p.T
