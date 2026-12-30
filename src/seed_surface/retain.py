"""Expand a search result while testing how much of the nominated row survives."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from . import rank as ranking
from . import scan
from ._mesh import distances, references
from .tracer import PreparedVolume, TraceOptions, _point


@dataclass(frozen=True)
class Selection:
    seed: np.ndarray
    start: np.ndarray
    base: np.ndarray
    axis: np.ndarray
    pixel_um: float
    step: int
    points: np.ndarray
    record: dict


def selection(path, method, rank, scroll, sweep):
    """Validate the source band, then recover the *original* marcher's seed."""
    (seed, um, axis, record), data, hit = ranking.selected(path, method, rank, scroll)
    sweep = Path(sweep)
    try:
        bands = data.get("bands", [data])
        index = hit.get("band", 0)
        if type(index) is not int or not 0 <= index < len(bands):
            raise ValueError("Invalid band number")
        band = bands[index]
        digest = scan.digest(sweep / "layout.json")
        if digest != band["layout"]:
            raise ValueError("Use the original sweep for the nominated band")
        info = scan.plan(sweep)
        if info.get("scroll") != record["scroll"] or info["options"]["pixel_um"] != um:
            raise ValueError("Scan or scale mismatch in the original sweep")
        if info.get("scroll") and not scroll:
            raise ValueError("Pass the original --scroll to verify the CT frame")
        base = _point(info["base"])
        if (base < 0).any() or (base % 2).any() or not np.array_equal(_point(axis, 2), info["ax"]):
            raise ValueError("Invalid origin or inconsistent axis in original sweep")
        prefix = f"b{index:03d}-" if len(bands) > 1 else ""
        for key, group in info["montages"].items():
            for item in group["windings"]:
                if hit["strip"] != f"{prefix}s{item['id']:05d}":
                    continue
                start = _point(item["seed"])
                y, x = item["row0"], item["col0"]
                h, w = item["shape"]
                g = np.load(sweep / (key + ".npy"), mmap_mode="r", allow_pickle=False)
                if not np.isfinite([hit["x"], hit["y"], hit["slope"]]).all():
                    raise ValueError("Invalid ranking window")
                step = group["step_vox"]
                points = ranking.window(g[y : y + h, x : x + w], step, hit, um)
                valid = points[:, :, 0] >= 0
                if not valid.any() or ranking._seed(points, valid) != seed:
                    raise ValueError("Ranked seed is inconsistent with the source window")
                record = dict(record, layout=digest, ranked_seed=seed)
                return Selection(
                    np.asarray(seed), start, base, np.asarray(axis), um, step, points, record
                )
        raise ValueError("No such strip in the sweep")
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as err:
        raise ValueError("Incomplete or invalid sweep or ranking") from err


def expand(source, selected: Selection, options: TraceOptions):
    """Trace two pitches in one aligned crop. Only geometry enters the choice."""
    if selected.pixel_um != options.pixel_um:
        raise ValueError("Use the original pixel size")
    seeds = np.stack((selected.seed, selected.start))
    end = np.array(source.shape[::-1]) * 2
    if (seeds < 0).any() or (seeds >= end).any():
        raise ValueError("Original or ranked seed outside this volume")
    # The tensor lattice uses stride six at level 1. Align the new crop
    # relative to the original, even when the latter began off the lattice.
    pad = np.array([options.width, options.width, options.height]) * 0.5 + 160
    base = selected.base
    lo = np.maximum(0, base + 12 * np.floor((seeds.min(0) - pad - base) / 12)).astype(int)
    hi = np.minimum(end, base + 12 * np.ceil((seeds.max(0) + pad - base) / 12)).astype(int)
    # Check all requested pitches and optional dependencies before any CT-size I/O.
    trials = [replace(options, step=s) for s in dict.fromkeys([options.step, selected.step])]
    try:
        import igl  # noqa: F401
    except ImportError as err:
        raise RuntimeError("Install libigl to use --retain-from") from err
    region = PreparedVolume(source.crop(lo // 2, hi // 2), origin=lo, axis_xy=selected.axis)
    best, score, results = None, 0.0, []
    for opt in trials:
        try:
            surface = region.trace(selected.start, options=opt)
            ref = references([(surface.xyz, opt.step)])
        except ValueError as err:
            results.append({"pitch": opt.step, "error": str(err)})
            continue
        d = distances(selected.points, ref)
        fraction = float((d < 6).mean())
        results.append({"pitch": opt.step, "near6": fraction, "near3": float((d < 3).mean())})
        if fraction > score:
            best, score = surface, fraction
    if best is None:
        raise ValueError(f"No expansion retained any of the window within six voxels. {results}")
    best.details["retention"] = dict(
        **selected.record,
        pitch=best.options.step,
        near6=score,
        samples=selected.points.shape[0] * selected.points.shape[1],
        trials=results,
    )
    return best
