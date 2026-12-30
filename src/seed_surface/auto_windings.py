"""Select consecutive relative winding constraints from a local winding field.

The field suggests which measured ridge points to associate. No point is
interpolated between sheets. These are automatic proposals for review.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from .field import STEP, WindingField

GRID = 72
TOLERANCE = 0.13
WIDTH = 20
SPAN = 160
MAX_TURNS = 7


def _track_errors(radius, angle, offsets):
    """Center the phase on each track, using its first point as the angular branch."""
    length = np.diff(offsets)
    track = np.repeat(np.arange(len(length), dtype="i"), length)
    rel = radius - angle + np.rint(angle - angle[offsets[:-1]][track])
    center = np.add.reduceat(rel, offsets[:-1]) / length
    error = np.abs(rel - center[track])
    spread = np.add.reduceat(error, offsets[:-1]) / length
    position = np.arange(len(track)) - offsets[track]
    margin = np.minimum(position, length[track] - 1 - position)
    usable = (error < TOLERANCE) & (length[track] >= 7) & (margin > 0) & (spread[track] < TOLERANCE)
    return error, spread[track], margin, np.flatnonzero(usable)


def _seeds(field, points, error, spread, margin, usable):
    cells = ((points - field.box[:3]) / GRID).astype(np.int64)
    key = np.ravel_multi_index(cells.T, cells.max(0) + 1)
    distance = np.linalg.norm((points - field.box[:3]) - (cells + 0.5) * GRID, axis=1)
    cost = (
        distance
        + np.minimum(2, error / TOLERANCE) * 15
        + np.maximum(5 - margin, 0) * 2
        + np.minimum(2, spread / TOLERANCE) * 10
    )
    order = usable[np.argsort(cost[usable])]
    seeds = order[np.unique(key[order], return_index=True)[1]]
    coords = ((points[seeds, ::-1] - field.origin) / STEP).T
    # Smooth away local variations in depth without following a single track tangent.
    gradient = np.array(
        [
            ndi.map_coordinates(component, coords, order=1, mode="nearest")
            for component in np.gradient(ndi.gaussian_filter(field.turns, 0.85))
        ]
    )[::-1].T
    density = np.linalg.norm(gradient, axis=1) / STEP
    keep = (density > 0.016) & (density < 0.13)
    return seeds[keep], gradient[keep] / (density[keep, None] * STEP), density[keep]


def _line(points, ids, seed, normal, density, phase, angle, spread, margin):
    change = phase[ids] - phase[seed] + np.rint(angle[ids] - angle[seed])
    label = np.rint(change).astype("i")
    delta = points[ids] - points[seed]
    axial = delta @ normal
    lateral = np.linalg.norm(delta - axial[:, None] * normal, axis=1)
    good = (
        (np.abs(label) <= MAX_TURNS)
        & (np.abs(change - label) < TOLERANCE)
        & (np.abs(axial) <= SPAN)
        & (lateral <= WIDTH)
    )
    ids, axial, lateral, change, label = (a[good] for a in (ids, axial, lateral, change, label))
    if len(ids) < 4:
        return None

    # Only one measured point per proposed winding. Prefer a central,
    # low-dispersion observation away from the end of its support track.
    cost = (
        lateral
        + np.abs(change - label) / TOLERANCE * 7
        + 8 * spread[ids] / TOLERANCE
        + np.maximum(4 - margin[ids], 0)
    )
    order = np.argsort(cost)
    levels, first = np.unique(label[order], return_index=True)
    best = order[first]
    gap = np.diff(axial[best])
    joined = (
        (np.diff(levels) == 1)
        & (gap > 8)
        & (gap < 42)
        & (gap * density > 0.51)
        & (gap * density < 1.61)
    )
    runs = np.r_[0, np.cumsum(~joined)]
    take = best[runs == np.bincount(runs).argmax()]
    if len(take) < 4 or np.ptp(change[take] - label[take]) > TOLERANCE * 1.6:
        return None
    return points[ids[take]]


def propose(field: WindingField, zyx, offsets, *, workers=4):
    """Return XYZ point arrays in order of increasing relative winding.

    The ZYX ridge samples and cumulative offsets must come from the same
    box as the field. Each track occupies [offsets[i], offsets[i+1]).
    """
    if not 1 <= workers <= 64:
        raise ValueError("Expected 1 to 64 workers")
    obs = np.asarray(zyx, dtype="f")
    off = np.asarray(offsets)
    if (
        obs.ndim != 2
        or obs.shape[1] != 3
        or off.ndim != 1
        or not len(off)
        or off.dtype.kind not in "iu"
        or off[0] != 0
        or off[-1] != len(obs)
        or np.any(off[1:] <= off[:-1])
    ):
        raise ValueError("Invalid ZYX ridge samples or track offsets")
    if not len(obs):
        return []
    points = obs[:, ::-1].copy()
    radius = field.sample(points)
    angle = field.axis.phase(points).astype("f")
    error, spread, margin, usable = _track_errors(radius, angle, off.astype(np.int64))
    if not len(usable):
        return []
    phase = radius - angle
    tree = cKDTree(points[usable])
    seeds, normals, density = _seeds(field, points, error, spread, margin, usable)
    result = []
    # Overlapping balls cover the finite search tube. Screen by exact
    # lateral and axial distance in _line after discarding repetitions.
    positions = np.arange(-SPAN, SPAN + 1, 16)
    for start in range(0, len(seeds), 256):
        block = slice(start, start + 256)
        rays = points[seeds[block], None, :] + normals[block, None, :] * positions[None, :, None]
        near = tree.query_ball_point(rays, WIDTH + 2, workers=workers)
        for j, row in enumerate(near):
            i = start + j
            ids = usable[np.unique(np.concatenate(row).astype(np.int64))]
            line = _line(
                points, ids, seeds[i], normals[i], density[i], phase, angle, spread, margin
            )
            if line is not None:
                result.append(line)
    return result


def relative_document(lines, volume_uuid, level, prefix):
    """Encode unverified VC3D lines in the field's coordinate frame."""
    if not isinstance(volume_uuid, str) or not volume_uuid.strip():
        raise ValueError("Supply the volume UUID of the input voxels")
    if type(level) is not int or not 0 <= level <= 8:
        raise ValueError("Invalid pyramid level")
    groups = {}
    point_id = 0
    for i, line in enumerate(lines):
        xyz = np.asarray(line)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 4 or not np.isfinite(xyz).all():
            raise ValueError("Invalid line geometry")
        points = {}
        for turn, p in enumerate(xyz, start=1):
            point_id += 1
            points[str(point_id)] = {"p": p.tolist(), "wind_a": float(turn)}
        groups[str(i + 1)] = {
            "name": f"{prefix}-{i}",
            "metadata": {"winding_is_absolute": False},
            "color": [0.05, 0.6, 0.72],
            "autoFillMode": 0,
            "autoFillConstant": 0.0,
            "points": points,
        }
    return {
        "vc_pointcollections_json_version": "1",
        "collections": groups,
        "coordinates": {"volume_uuid": volume_uuid, "scale_factor": 2.0**-level},
    }


def write_lines(file, document):
    """Publish a complete document, refusing to replace any existing path."""
    path = Path(file)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        candidate = Path(tmp) / "lines.json"
        with candidate.open("x") as stream:
            json.dump(document, stream, allow_nan=False)
        os.link(candidate, path)
