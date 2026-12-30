"""Estimate relative winding between two clicks on distinct rectos.

All distances are in the input frame (9.6 µm voxels for PHercParis4). A
bundle probes sensitivity to the choice of chord and detector. Vote fractions
are descriptive. The paths overlap and do not give independent trials.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.signal import find_peaks

from .volume import ChunkStore

FIELDS = ("m7", "recto", "cos", "nx", "ny")
RADII = (6, 14, 26, 42)
ANGLES = 12
EXTEND = 12


def _points(points):
    points = np.asarray(points, dtype=float)
    if points.shape != (2, 3) or not np.isfinite(points).all() or np.any(points < 0):
        raise ValueError("Expected two finite nonnegative XYZ endpoints")
    length = np.linalg.norm(points[1] - points[0])
    if not 4 <= length <= 4096:
        raise ValueError("Select distinct rectos 4 to 4096 voxels apart")
    return points


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-7)


def _take(fields, name, points, method=1):
    values, origin, scale = fields[name]
    q = points / scale - origin
    return map_coordinates(
        values, np.moveaxis(q[..., ::-1], -1, 0), order=method, mode="nearest", output="f"
    )


def _normals(fields, points):
    # Lasagna stores one of two antipodal unit vectors, with nonnegative Z.
    # Pick the nearest sample so opposite representatives cannot cancel.
    x, y = [(_take(fields, k, points, 0) - 128) / 127 for k in ("nx", "ny")]
    z = np.sqrt(np.maximum(0, 1 - x * x - y * y))
    return _unit(np.stack([x, y, z], axis=-1))


def _stations(fields, points):
    """Transport both endpoints in their respective tangent planes."""
    direction = _unit(points[1] - points[0])
    u = _unit(np.cross(direction, np.eye(3)[np.argmin(abs(direction))]))
    v = np.cross(direction, u)
    radii = np.repeat(RADII, ANGLES)
    phase = np.tile(np.arange(ANGLES) * 2 * np.pi / ANGLES, len(RADII))
    phase += 0.37 * np.repeat(np.arange(len(RADII)), ANGLES)
    offsets = (np.cos(phase[:, None]) * u + np.sin(phase[:, None]) * v) * radii[:, None]
    steps = 16
    delta = np.vstack((np.zeros(3), offsets))[:, None, :] / steps

    def tangent(x):
        n = _normals(fields, x)
        return delta - n * np.sum(n * delta, axis=-1, keepdims=True)

    loc = np.repeat(points[None], len(delta), axis=0)
    for _ in range(steps):
        loc += tangent(loc + 0.5 * tangent(loc))
    return loc


def sample(fields, points):
    """Return the profiles and geometry, without looking at a target count."""
    points = _points(points)
    # Fix the angular phase and subvoxel sampling even if the clicks are reversed.
    points = points if tuple(points[0]) < tuple(points[1]) else points[::-1]
    stations = _stations(fields, points)
    u = stations[:, 1] - stations[:, 0]
    dist = np.linalg.norm(u, axis=-1)
    size = int(np.ceil(dist[0]))
    t = np.arange(-EXTEND, size + EXTEND + 1) / size
    xyz = stations[:, 0, None] + t[None, :, None] * u[:, None, :]
    n = _normals(fields, xyz)
    # Choose the representative nearest to the preceding one, then orient
    # each path as a whole. A fold can reverse the crossing direction.
    pairs = np.sum(n[:, :-1] * n[:, 1:], axis=2)
    sign = np.cumprod(np.where(pairs < 0, -1.0, 1.0), axis=1)
    pol = np.sum(n * _unit(u)[:, None, :], axis=-1)
    pol[:, 1:] *= sign
    pol *= np.where(pol.mean(1, keepdims=True) < 0, -1.0, 1.0)
    channels = {k: _take(fields, k, xyz) for k in FIELDS[:3]}
    lower, upper = xyz.min((0, 1)), xyz.max((0, 1))
    clipped = False
    for k in FIELDS:
        a, origin, step = fields[k]
        start = lower / step - origin
        end = upper / step - origin
        if np.any(start < 0) or np.any(end >= np.array(a.shape[::-1]) - 1):
            clipped = True
    return dict(**channels, dist=dist, stations=stations, t=t, pol=pol.astype("f"), clipped=clipped)


class TurnVolume:
    """Aligned uint8 arrays. One unit in the manifest is a voxel in click coordinates."""

    def __init__(self, sources, **options):
        if not isinstance(sources, dict) or not all(k in sources for k in FIELDS):
            raise ValueError("Missing input fields. Expected " + ", ".join(FIELDS))
        self.stores = {}
        for k in FIELDS:
            loc, scale = sources[k]
            if not isinstance(scale, (int, float)) or not np.isfinite(scale) or scale <= 0:
                raise ValueError("Each scale must be a positive number")
            self.stores[k] = ChunkStore(loc, **options), scale

    @classmethod
    def from_manifest(cls, path, **options):
        path = Path(path)
        sources = json.loads(path.read_text())
        if not isinstance(sources, dict) or not sources:
            raise ValueError("Expected an object with paths and scales")
        entries = {}
        for k in FIELDS:
            entry = sources.get(k)
            if not isinstance(entry, list) or len(entry) != 2 or not isinstance(entry[0], str):
                raise ValueError(f"Missing path and voxel scale for {k}")
            loc, step = entry
            entries[k] = (
                loc if loc.startswith(("https://", "http://")) else path.parent / loc,
                step,
            )
        return cls(entries, **options)

    def sample(self, points):
        points = _points(points)
        pad = 62
        fields = {}
        for k, (src, scale) in self.stores.items():
            size = np.array(src.shape[::-1])
            if np.any(points / scale >= size):
                raise ValueError(f"Outside the {k} array. Check XYZ order and voxel scale")
            lo = np.maximum(0, np.floor((points.min(0) - pad) / scale).astype(int))
            hi = np.minimum(size, np.ceil((points.max(0) + pad) / scale).astype(int) + 2)
            fields[k] = src.crop(lo, hi), lo, scale
        return sample(fields, points)


def _crossings(profile, length, t, alignment):
    ids = find_peaks(profile, height=95, prominence=40, distance=5.5)[0]
    x = t[ids] * length
    # For an oblique path the same normal distance spans more samples.
    scale = 0.3 + 0.7 * np.maximum(0.4, np.abs(alignment[ids]))

    def endpoint(offset):
        d = offset * scale
        if d.size and np.min(abs(d)) <= 8:
            return d > abs(d).min() + 1e-4, int(abs(d).argmin())
        return d > 8, None

    left, first = endpoint(x)
    right, last = endpoint(length - x)
    supported = first is not None and last is not None and first < last
    return x[left & right], supported


def decide(profiles):
    """Count peaks between the clicks. Refuse automatic output on weak geometry."""
    channels = np.stack([profiles[k] for k in FIELDS[:3]])
    maps = np.concatenate([channels, channels.mean(0, keepdims=True)], axis=0)
    maps = gaussian_filter1d(maps, 0.85, axis=2)
    cols = ("m7", "recto", "cos", "mean")
    counts = np.zeros(maps.shape[:2], dtype=int)
    endpoint_hits = np.zeros_like(counts, dtype=bool)
    peaks = {}
    for i, (key, lines) in enumerate(zip(cols, maps)):
        for j, line in enumerate(lines):
            interior, hits = _crossings(
                line, profiles["dist"][j], profiles["t"], profiles["pol"][j]
            )
            counts[i, j] = 1 + len(interior)
            endpoint_hits[i, j] = hits
            if j == 0:
                peaks[key] = interior.tolist()
    # The averaged field and coarse cosine are correlated with the two
    # surface maps. Give them less weight than the individual surfaces.
    weights = np.repeat([3, 3, 1, 2], counts.shape[1])
    histogram = np.bincount(counts.ravel(), weights=weights)
    mode = int(histogram.argmax())
    agreement = histogram[mode] / histogram.sum()
    aligned = profiles["pol"][:, EXTEND:-EXTEND]
    incidence = float(np.quantile(aligned, 0.05))
    hits = endpoint_hits.mean(1)
    support = np.mean(counts == mode, 1)
    flags = []
    if agreement < 0.70 or min(support[:2]) < 0.5:
        flags.append("disagreement")
    if min(hits[:2]) < 0.5:
        flags.append("weak_endpoints")
    if incidence < 0.5:
        flags.append("glancing")
    if profiles.get("clipped", False):
        flags.append("boundary")
    if not endpoint_hits.any():
        flags.append("no_surface_pair")
        mode = None
    return {
        "turns": mode,
        "votes": float(agreement) if mode else 0.0,
        "accepted": not flags,
        "flags": flags,
        "peaks": peaks,
        "incidence_p05": incidence,
        "endpoint_support": dict(zip(cols, hits.tolist())),
        "counts": {k: row.tolist() for k, row in zip(cols, counts)},
        "histogram": {str(i): int(v) for i, v in enumerate(histogram) if v},
    }


def read_axis(path):
    raw = json.loads(Path(path).read_text())
    try:
        a = np.asarray([[p[k] for k in "xyz"] for p in raw["control_points"]], dtype=float)
    except (TypeError, KeyError, ValueError) as e:
        raise ValueError("Expected umbilicus control_points with XYZ coordinates") from e
    if len(a) < 2 or not np.isfinite(a).all():
        raise ValueError("Need at least two valid axis positions")
    a = a[a[:, 2].argsort()]
    if np.diff(a[:, 2]).min() <= 0:
        raise ValueError("Ambiguous umbilicus Z coordinates")
    return a


def order(points, decision, axis):
    """Return inward to outward endpoints. Signed turns follow the original order."""
    points = _points(points)
    flags = decision["flags"].copy()
    sign = 1
    radial = None
    if axis is not None:
        center = np.column_stack(
            [np.interp(points[:, 2], axis[:, 2], axis[:, j]) for j in range(2)]
        )
        r = np.linalg.norm(points[:, :2] - center, axis=1)
        radial = float((r[1] - r[0]) / np.linalg.norm(points[1] - points[0]))
        sign = 1 if radial >= 0 else -1
        if abs(radial) < 0.2 or min(points[:, 2]) < axis[0, 2] or max(points[:, 2]) > axis[-1, 2]:
            flags.append("ambiguous_order")
    signed = sign * decision["turns"] if decision["turns"] is not None else None
    return points[::sign], dict(
        decision, signed_turns=signed, radial_slope=radial, accepted=not flags, flags=flags
    )


def winding_document(records):
    """Make a new relative point collection. Never overwrite input annotations."""
    groups = {}
    for name, points, result in records:
        if not result["accepted"]:
            continue
        i = len(groups) + 1
        pair = {
            str(2 * i - 1 + j): {"p": p.tolist(), "wind_a": float(1 + j * result["turns"])}
            for j, p in enumerate(points)
        }
        groups[str(i)] = {
            "name": str(name),
            "metadata": {"winding_is_absolute": False},
            "color": [0.05, 0.6, 0.72],
            "autoFillMode": 0,
            "autoFillConstant": 0.0,
            "points": pair,
        }
    return {"vc_pointcollections_json_version": "1", "collections": groups}
