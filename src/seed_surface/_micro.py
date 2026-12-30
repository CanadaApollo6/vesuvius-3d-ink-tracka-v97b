"""Find the reflected 0.55 µm insert inside the 2.215 µm PHerc. 500 P2 scan.

This acquisition shows a support and has air centred on 103. Its bright
and dark fringes cancel under ordinary pooling. Use unsigned activity for
the global pose only. All local displacements come from signed, original CT.
"""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy import fft
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import _registration as reg

NAME = "PHerc0500P2-micro"
AIR = 103


def _pool(data, size):
    z, y, x = np.array(data.shape) // size
    blocks = data[: z * size, : y * size, : x * size].reshape(z, size, y, size, x, size)
    return blocks.mean(axis=(1, 3, 5), dtype="f")


def activity(source, size):
    return _pool(np.abs(source.astype("f") - AIR), size)


@dataclass(frozen=True)
class Pose:
    peak: float
    yaw: int
    flip: bool
    rotation: np.ndarray
    shift: np.ndarray


def _feature(data, insert):
    high = data - ndi.gaussian_filter(data, 2.8, mode="nearest")
    power = ndi.gaussian_filter(high**2, 2.3 if insert else 1.5, mode="nearest")
    floor = 0.15 * power.mean() + 1e-7 if insert else 60
    return high / np.sqrt(power + floor)


def screen(fixed, moving, scale, workers, angles=range(0, 360, 5)):
    """Rank translation peaks for each orientation on a common coarse lattice.

    Pose coordinates refer to voxel centres at index + 0.5. The insert is
    left-handed. Try both directions along its long axis.
    """
    shape = tuple(fft.next_fast_len(n) for n in fixed.shape)
    anchor = np.array([26, 26, 25])
    if np.any(shape[::-1] < 2 * anchor + 1) or np.ptp(moving) == 0 or np.ptp(fixed) == 0:
        raise ValueError("Insufficient field of view or texture for insert alignment")
    f = _feature((fixed - 29.0).clip(0, 125), False)
    spectrum = fft.rfftn(f, s=shape, workers=workers)
    template = _feature(moving, True)
    z, y, x = [np.hanning(n).astype("f") ** 0.42 for n in moving.shape]
    template *= z[:, None, None] * y[None, :, None] * x[None, None, :]
    pivot = np.array(moving.shape[::-1]) / 2
    poses = []
    for angle in angles:
        for sign in (-1, 1):
            rot = Rotation.from_rotvec([0, 0, np.deg2rad(angle)]).as_matrix()
            rot[:, 0] *= -sign
            rot[:, 2] *= sign
            rev = rot.T / scale
            target = ndi.affine_transform(
                template,
                rev[::-1, ::-1],
                offset=(pivot - 0.5 - rev @ anchor)[::-1],
                output_shape=tuple(2 * anchor[::-1] + 1),
                order=1,
            )
            target /= max(1e-5, float(np.linalg.norm(target)))
            ft = fft.rfftn(target, s=shape, workers=workers)
            cc = fft.irfftn(spectrum * ft.conj(), s=shape, workers=workers)
            cc = cc[tuple(slice(0, n) for n in fixed.shape)]
            hit = np.unravel_index(cc.argmax(), cc.shape)
            xyz = (np.array(hit)[::-1] + anchor) % np.array(shape[::-1])
            shift = xyz + 0.5 - rot @ pivot * scale
            poses.append(Pose(float(cc[hit]), angle, sign < 0, rot, shift))
    return sorted(poses, key=lambda p: -p.peak)


def _band(data, width):
    return ndi.gaussian_filter(data, width * 0.33, mode="nearest") - ndi.gaussian_filter(
        data, width, mode="nearest"
    )


def _refine(fixed, rot, shift, centre, offsets, observations):
    """Fit rotation and translation against three bands of normalized CT texture."""
    origin = rot @ centre + shift
    extent = np.array([88, 88, 96])
    start = np.maximum(np.floor(origin - extent).astype(int), 0)
    stop = np.ceil(origin + extent).astype(int)
    box = fixed[tuple(slice(s, t) for s, t in zip(start[::-1], stop[::-1]))]
    if min(box.shape) < 3:
        return None
    data = (box.astype("f") - 29).clip(0, 125)
    for width, expected in observations:
        signal = _band(data, width)
        images = [signal, *np.gradient(signal)[::-1]]
        for j in range(16):
            dirs = offsets @ rot.T
            at = (dirs + origin - start - 0.5).T[::-1]
            x, *grad = [ndi.map_coordinates(image, at, order=1, output="d") for image in images]
            rms = x.std()
            if rms < 1e-6:
                return None
            x = (x - x.mean()) / rms
            if j == 15:
                break
            residual = x - expected
            weight = 1 / np.sqrt(1 + (residual / 1.25) ** 2)
            g = np.stack(grad, axis=1)
            jac = np.column_stack([np.cross(dirs, g), g]) / rms
            jac -= jac.mean(0)
            jac -= x[:, None] * (x @ jac / len(x))
            step = -np.linalg.solve(
                (jac.T * weight) @ jac + np.eye(6) * 2, (jac.T * weight) @ residual
            )
            rot = Rotation.from_rotvec(0.82 * step[:3]).as_matrix() @ rot
            origin += 0.82 * step[3:]
    return float(np.mean(x * expected)), rot, origin - rot @ centre


def pose(pair, fixed, moving, workers):
    # Middle half of this sparse volume in Y, rounded to even indices.
    # The translation search works at 64 fixed vs 256 moving voxels.
    y0 = 144
    candidates = screen(_pool(fixed[:, y0:432], 2), activity(moving, 8), 4 * pair.scale, workers)
    signal = activity(moving, 4)
    _, y, x = np.indices(signal.shape)
    # Keep papyrus on the tissue side of the oblique support, in level-5 units.
    paper = (x + 0.5) * 4 + 0.196 * (y + 0.5) * 4 < 146
    pts = np.argwhere((ndi.gaussian_filter(signal, 2.0) > 1.9) & paper & (signal > 1.3))
    if len(pts) < 250:
        raise ValueError("Too little insert texture")
    pts = pts[:: max(1, len(pts) // 5500)]
    pos = (pts[:, ::-1] + 0.5) * pair.scale * 4
    centre = pos.mean(0)
    offsets = pos - centre
    observations = []
    for width in [4.4, 2.4, 1.4]:
        v = _band(signal, width / (4 * pair.scale))[tuple(pts.T)]
        if v.std() < 1e-6:
            raise ValueError("Uniform insert texture")
        observations.append((width, v / v.std()))

    def refine(c):
        shift = c.shift * 2 + [0, y0, 0]
        return _refine(fixed, c.rotation, shift, centre, offsets, observations)

    with ThreadPoolExecutor(max_workers=min(3, workers)) as pool:
        fits = list(pool.map(refine, candidates[:22]))
    keep = [i for i, f in enumerate(fits) if f is not None and np.isfinite(f[0])]
    if not keep or max(fits[i][0] for i in keep) < 0.2:
        raise ValueError("No consistent micro CT pose")
    k = max(keep, key=lambda i: fits[i][0])
    score, rot, offset = fits[k]
    a = pair.scale * rot
    matrix = np.c_[a, 32 * offset + a.sum(1) * 0.5 - 0.5]
    return matrix, {
        "method": "activity",
        "yaw": candidates[k].yaw,
        "reflection": True,
        "end_for_end": candidates[k].flip,
        "score": score,
        "peak": candidates[k].peak,
        "matrix": matrix.tolist(),
    }


def trim(rows):
    """Trim the tile correspondences before using them to locate native chunks."""
    q = rows[
        (rows[:, 10] > 0.52)
        & (np.linalg.norm(rows[:, 6:9], axis=1) < 32)
        & np.isfinite(rows).all(1)
    ]
    for _ in range(4):
        if len(q) < max(24, len(rows) // 4):
            raise ValueError("Too few micro CT correspondences")
        k = reg.affine(q[:, :3], q[:, 3:6] + q[:, 6:9])
        e = np.linalg.norm(q[:, :3] @ k[:, :3].T + k[:, 3] - q[:, 3:6] - q[:, 6:9], axis=1)
        q = q[e < max(3.0, 3 * np.median(e))]
    if len(q) < max(24, len(rows) // 4):
        raise ValueError("Too few micro CT inliers")
    return k, len(q)


def probes(mat, moving):
    """Nonoverlapping moving level-2 chunks. Reserve odd chunk planes for checks."""
    grid = np.array(list(np.ndindex(*[v // 16 for v in moving.shape[::-1]])))
    x = grid * 512 + 255.5
    z = x @ mat[:, :3].T + mat[:, 3]
    texture = []
    for i, j, k in grid * 16:
        tile = moving[k + 2 : k + 14, j + 2 : j + 14, i + 2 : i + 14]
        texture.append(np.mean(np.abs(tile.astype("f") - AIR) > 5))
    ok = (np.array(texture) > 0.25) & (grid[:, 0] + grid[:, 1] * 0.196 < 7.9)
    hold = ok & (grid[:, 2] % 2 == 1)
    train = ok & ~hold
    if min(hold.sum(), train.sum()) < 32:
        raise ValueError("Too few textured micro CT chunks")
    i = reg.cover(z[train], 139, 200)
    free = cKDTree(z[train][i]).query(z[hold], p=np.inf)[0] > 105
    if not free.any():
        raise ValueError("No separate native check locations")
    j = reg.cover(z[hold][free], 142, 122)
    return (x[train][i], z[train][i]), (x[hold][free][j], z[hold][free][j])


def estimate(pair, fixed, moving, source, workers, progress):
    matrix, stats = pose(pair, fixed, moving, workers)
    progress(f"Matched micro CT activity at yaw {stats['yaw']} degrees")
    corners = np.indices((2, 2, 2)).reshape(3, -1).T * pair.moving.shape[::-1]
    box = (corners @ matrix[:, :3].T + matrix[:, 3]) / 8
    lo = np.maximum(0, np.floor(box.min(0) - 8).astype(int))
    hi = np.minimum(source.shape[::-1], np.ceil(box.max(0) + 8).astype(int))
    if np.any(hi <= lo) or np.prod(hi - lo) > 256 << 20:
        raise ValueError("Unexpected micro CT footprint")
    crop = source.crop(lo, hi)
    stats["crop"] = {
        "xyz": lo.tolist(),
        "shape": list(crop.shape),
        "sha256": hashlib.sha256(crop).hexdigest(),
    }
    local = matrix.copy()
    local[:, 3] -= lo * 8
    activity_map = ndi.gaussian_filter(np.abs(moving.astype("f") - AIR), 1.05)
    grid = []
    for z in range(24, len(moving) - 24, 36):
        for y in range(24, moving.shape[1] - 24, 36):
            for x in range(24, moving.shape[2] - 24, 26):
                patch = activity_map[z - 15 : z + 15, y - 15 : y + 15, x - 15 : x + 15]
                if x + y * 0.196 <= 141 and np.mean(patch > 3.3) >= 0.21:
                    grid.append(np.array([x, y, z]))
    if len(grid) < 24:
        raise ValueError("Insufficient micro CT overlap")
    raw = moving.astype("f")

    def observe(point):
        return reg.observe(crop, raw, local, point)

    with ThreadPoolExecutor(max_workers=min(3, workers)) as pool:
        rows = np.array(list(pool.map(observe, grid)))
    rows[:, 3:6] += lo * 8
    k, stats["inliers"] = trim(rows)
    if not pair.valid_linear(k[:, :3]):
        raise ValueError("Incorrect micro CT handedness or scale")
    stats["tile_affine"] = k.tolist()
    fit, _ = probes(k, moving)
    return stats, rows, fit, k[:, :3]
