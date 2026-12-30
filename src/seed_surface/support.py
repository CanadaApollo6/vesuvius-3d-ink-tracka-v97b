"""Check surface orientation against raw CT gradients, independent of m7 and ink."""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

SIZE = 16


@dataclass(frozen=True)
class Probe:
    block: tuple[int, int, int]
    point: np.ndarray
    normal: np.ndarray


def probes(xyz, shape, chunks, *, limit=48, seed=20261211):
    """Sample at most one interior mesh vertex per source block without replacement."""
    if limit < 1 or any(n <= 2 * SIZE for n in chunks):
        raise ValueError("Need a positive probe count and chunks at least 33 voxels on each side")
    valid = (xyz >= 0).all(2) & np.isfinite(xyz).all(2) & (xyz > 0).any(2)
    rows, cols = np.nonzero(ndimage.binary_erosion(valid))
    points = xyz[rows, cols].astype("d")
    directions = np.cross(
        xyz[rows, cols + 1] - xyz[rows, cols - 1], xyz[rows + 1, cols] - xyz[rows - 1, cols]
    )
    lengths = np.linalg.norm(directions, axis=1)
    sample = np.rint(points[:, ::-1]).astype(np.int64)
    offset = sample % chunks
    keep = (
        (offset >= SIZE)
        & (offset < np.subtract(chunks, SIZE))
        & (sample >= SIZE)
        & (sample < np.subtract(shape, SIZE))
    ).all(1)
    keep &= np.isfinite(lengths) & (lengths > 1e-5)
    positions = np.flatnonzero(keep)
    rng = np.random.default_rng(seed)
    rng.shuffle(positions)
    if not len(positions):
        return []
    blocks = sample[positions] // chunks
    _, first = np.unique(blocks, axis=0, return_index=True)
    chosen = rng.permutation(first)[:limit]
    return [
        Probe(tuple(map(int, blocks[i])), points[k], directions[k] / lengths[k])
        for i, k in zip(chosen, positions[chosen])
    ]


def agreement(cube, normal):
    """Fraction of local smoothed CT gradient energy along a unit sheet normal.

    A dark mask or constant block carries no orientation information. A fixed
    isotropic Gaussian weights the 33³ cube about its central voxel.
    """
    if cube.shape != (2 * SIZE + 1,) * 3:
        raise ValueError("Expected a centered 33³ CT cube")
    if not np.ptp(cube):
        return None
    smooth = ndimage.gaussian_filter(cube.astype("f"), sigma=1.4)
    grad = np.column_stack([g.ravel() for g in np.gradient(smooth)[::-1]])
    x = np.exp(-0.5 * (np.arange(-SIZE, SIZE + 1) / 6.0) ** 2)
    w = (x[:, None, None] * x[None, :, None] * x[None, None, :]).ravel()
    tensor = grad.T @ (grad * w[:, None])
    energy = float(np.trace(tensor))
    n = np.asarray(normal, dtype=float)
    if energy < 1e-8 or np.linalg.norm(n) < 1e-6:
        return None
    return float((n @ tensor @ n) / (n @ n) / energy)


def inspect(source, xyz, *, limit=48, seed=20261211):
    """Return the score and location of every probe, including empty blocks."""
    pts = probes(xyz, source.shape, source.chunks, limit=limit, seed=seed)

    def read(p):
        block = source.chunk(p.block)
        a = np.rint(p.point[::-1]).astype(int) % source.chunks
        score = digest = None
        if block is not None:
            cube = block[tuple(slice(x - SIZE, x + SIZE + 1) for x in a)]
            digest = hashlib.sha256(cube.tobytes()).hexdigest()
            score = agreement(cube, p.normal)
        return {
            "block": list(p.block),
            "point": p.point.tolist(),
            "normal": p.normal.tolist(),
            "gradient_fraction": score,
            "cube_sha256": digest,
        }

    with ThreadPoolExecutor(source.workers) as pool:
        records = list(pool.map(read, pts))
    scores = [r["gradient_fraction"] for r in records if r["gradient_fraction"] is not None]
    valid = (xyz >= 0).all(2) & np.isfinite(xyz).all(2) & (xyz > 0).any(2)
    outside = (xyz > np.subtract(source.shape[::-1], 1)).any(2) & valid
    return {
        "grid_points": int(valid.sum()),
        "outside": int(outside.sum()),
        "seed": seed,
        "measured": len(scores),
        "unmeasured": len(pts) - len(scores),
        "median": float(np.median(scores)) if scores else None,
        "mean": float(np.mean(scores)) if scores else None,
        "probes": records,
    }
