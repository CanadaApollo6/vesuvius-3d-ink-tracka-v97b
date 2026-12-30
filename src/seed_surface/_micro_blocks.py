"""Fixed protocol for disjoint PHerc. 500 P2 CT blocks. Coordinates are ZYX."""

from __future__ import annotations

import hashlib
import itertools
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ._mosaic import apply
from .registration import ScanPair, resolution

EXPERIMENT = "PHerc0500P2-micro-grid3-v1"
STRONG = 0.85
SIZE = 128
MOVED = np.array([70, 47, 109])
SALT = b"vss-micro-3-1947caa6:"
REFUSALS = {"missing", "no-texture", "mask-edge", "not-covered", "shift-out-of-range"}


def pair():
    return ScanPair.named("PHerc0500P2-micro")


def origins(pose, split):
    """Enumerate the entire field of view before any tissue or correlation test.

    Reproduce Villa's affine block bounds in float32 (including the three-voxel
    margin) so an offline refit needs only its deformation and scoring code.
    """
    scans = pair()
    if (
        split not in ("train", "hold")
        or pose.shape != (4, 4)
        or not np.isfinite(pose).all()
        or not np.array_equal(pose[3], [0, 0, 0, 1])
        or not scans.valid_linear(pose[:3, :3])
        or np.max(abs(pose[:3, 3])) > max(scans.fixed.shape) * 2
    ):
        raise ValueError("Unexpected initial pose or split")
    corners = np.array(list(itertools.product((0, 1), repeat=3)))
    points = apply(pose, corners * (np.array(scans.moving.shape) - 1))
    lo = np.floor((points.min(0) - MOVED) / SIZE).astype(int)
    hi = np.ceil((points.max(0) - MOVED) / SIZE).astype(int)
    fine_shape = (np.array(scans.moving.shape) + 3) // 4
    inv = np.linalg.inv(pose)
    linear = (inv[:3, :3] / 4).astype("f")
    offset = ((inv[:3, 3] + 0.5) / 4 - 0.5).astype("f")
    out = []
    for i in np.ndindex(*(hi - lo)):
        o = (i + lo) * SIZE + MOVED
        if np.any(o < 0) or np.any(o + SIZE > scans.fixed.shape):
            continue
        mapped = (o + corners * (SIZE - 1)).astype("f") @ linear.T + offset
        if (np.floor(mapped.min(0)) < 3).any() or (np.ceil(mapped.max(0)) + 3 > fine_shape).any():
            continue
        digest = hashlib.sha256(SALT + o.astype("<i4").tobytes()).digest()
        train = int.from_bytes(digest[:8], "big") % 6 != 0
        if train == (split == "train"):
            out.append(o.tolist())
    if not out:
        raise ValueError("No overlap between scans")
    return out


def ledger(pose, split, records):
    return {"experiment": EXPERIMENT, "split": split, "pose": pose.tolist(), "records": records}


@dataclass
class Measurements:
    pose: np.ndarray
    counts: Counter
    rows: list
    digest: str

    def units(self, *, strong):
        return [
            (str(i), row["centre"], row["peak"])
            for i, row in self.rows
            if not strong or row["score"] >= STRONG
        ]

    def strong_arrays(self):
        kept = [row for _, row in self.rows if row["score"] >= STRONG]
        return {
            name: np.array([row[name] for row in kept], float)
            for name in ("centre", "peak", "phase", "score")
        }


def _validate(row, origin, shape):
    if row["origin"] != origin:
        raise ValueError("Unexpected block order or split")
    if "error" in row:
        if row["error"] not in REFUSALS or "score" in row:
            raise ValueError("Invalid reason for skipping a block")
        return row["error"]
    coarse = np.asarray(row["centre"], float)
    fine = np.asarray([row["peak"], row["phase"]], float)
    if (
        coarse.shape != (3,)
        or fine.shape != (2, 3)
        or not ((coarse >= origin) & (coarse < np.add(origin, SIZE))).all()
        or not ((fine >= 0) & (fine < shape)).all()
        or type(row["score"]) not in (float, int)
        or not -1.00001 <= row["score"] <= 1.00001
        or len(row["sha"]) != 2
        or not all(re.fullmatch("[0-9a-f]{64}", v) for v in row["sha"])
    ):
        raise ValueError("Invalid match, score or source hash")
    return "strong" if row["score"] >= STRONG else "weak"


def load(path, split):
    """Reject missing, duplicate or substituted positions, including skipped blocks."""
    raw = path.read_bytes()
    try:
        doc = json.loads(raw)
        if doc["experiment"] != EXPERIMENT or doc["split"] != split:
            raise ValueError(f"Expected the {split} grid for {EXPERIMENT}")
        tx = np.array(doc["pose"], float)
        expected = origins(tx, split)
        counts = Counter()
        rows = []
        shape = pair().moving.shape
        for i, (row, o) in enumerate(zip(doc["records"], expected, strict=True)):
            counts[_validate(row, o, shape)] += 1
            if "score" in row:
                rows.append((i, row))
        return Measurements(tx, counts, rows, hashlib.sha256(raw).hexdigest())
    except (TypeError, KeyError, IndexError, OverflowError) as exc:
        raise ValueError(f"Invalid block record in {path}") from exc


def fixed_block(src, origin):
    """Reject a partly absent block instead of correlating its zero padding."""
    buf = np.empty((SIZE,) * 3, np.uint8)
    for idx in src.blocks(origin[::-1], origin[::-1] + SIZE):
        tile = src.chunk(idx)
        if tile is None:
            return None
        base = np.multiply(idx, src.chunks)
        lo = np.maximum(origin, base)
        hi = np.minimum(origin + SIZE, base + src.chunks)
        buf[tuple(map(slice, lo - origin, hi - origin))] = tile[
            tuple(map(slice, lo - base, hi - base))
        ]
    return buf


def _probe(dc, fixed, fine, pose, linear, offset, o):
    block = fixed_block(fixed, o)
    if block is None:
        return {"error": "missing"}
    reason = dc.block_rejection(block)
    if reason:
        return {"error": reason}
    lo, hi = dc.block_bounds(linear, offset, o, SIZE)
    if (lo < 0).any() or (hi > fine.shape).any():
        raise ValueError("Villa block bounds changed")
    patch = np.ascontiguousarray(fine[tuple(map(slice, lo, hi))])
    result = dc.measure_block(
        o,
        block,
        fine,
        4,
        pose,
        -1.0,
        {"q": (lo, hi, patch)},
        "q",
        with_check=True,
        response=dc.MICRO_RESPONSE,
    )
    if isinstance(result, str):
        return {"error": result}
    centre, phase, shift, _, match, check, _ = result
    peak = apply(np.linalg.inv(pose), centre - check["peak_zyx"])
    return {
        "centre": centre.tolist(),
        "peak": peak.tolist(),
        "phase": phase.tolist(),
        "score": check["peak_match"],
        "phase_match": match,
        "shift": shift.tolist(),
        "check": check,
        "sha": [hashlib.sha256(v).hexdigest() for v in (block, patch)],
    }


def measure(pose, split, *, workers, mirror, progress):
    """Fetch level 2 once in RAM. Hold only a bounded LRU of fixed chunks."""
    from volreg.cores import dense_correlation as dc

    if getattr(dc, "MICRO_RESPONSE", None) != "p2-055-v1":
        raise RuntimeError("Apply upstream/villa-volreg-fine-response.patch to Villa first")
    if not 1 <= workers <= 8:
        raise ValueError("Use 1 to 8 workers")
    positions = origins(pose, split)
    scans = pair()
    fixed = resolution(scans.fixed, 0, workers, mirror)
    src = resolution(scans.moving, 2, workers, mirror)
    if fixed.chunks != (SIZE,) * 3:
        raise ValueError("Unexpected fixed CT chunk shape")
    fixed.chunk = lru_cache(420)(fixed.chunk)
    fine = np.empty(src.shape, np.uint8)
    for z in range(0, len(fine), SIZE):
        stop = min(z + SIZE, len(fine))
        fine[z:stop] = src.crop([0, 0, z], [src.shape[2], src.shape[1], stop])
        if src.missing:
            raise ValueError("Missing fine CT chunks")
        progress(f"Fine CT {stop}/{len(fine)}")
    linear, offset = dc.lattice_to_fine_level(pose, 4)

    def visit(o):
        rec = _probe(dc, fixed, fine, pose, linear, offset, np.asarray(o))
        return dict(origin=o, **rec)

    rows = []
    with ThreadPoolExecutor(workers) as pool:
        for row in pool.map(visit, positions):
            rows.append(row)
            if len(rows) % 100 == 0 or len(rows) == len(positions):
                progress(f"{split} {len(rows)}/{len(positions)}")
    return ledger(pose, split, rows)
