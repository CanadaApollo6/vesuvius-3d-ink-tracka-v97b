"""Run a sweep one group at a time. Only complete, verified map pairs count."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from . import reader
from ._reuse import schedule
from .render import sample
from .sweep import SweepOptions
from .volume import GIB

REDUCTION = 5
BAND = 8


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def _json(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def plan(layout):
    """Check that IDs, dimensions, spacing and file contents agree before using the grid."""
    layout = Path(layout)
    info = json.loads((layout / "layout.json").read_bytes())
    if (
        not isinstance(info, dict)
        or not info.get("montages")
        or not isinstance(info.get("options"), dict)
    ):
        raise ValueError("Expected a seed-surface sweep layout")
    opts = SweepOptions(**info["options"])
    if (opts.height // (2 * opts.step) * 2 * opts.step) % REDUCTION or (
        opts.width // (2 * opts.step) * 2 * opts.step
    ) % REDUCTION:
        raise ValueError("Use a sweep whose native strip dimensions are divisible by five")
    seen = set()
    for i in range(len(info["montages"])):
        key = f"m{i:03d}"
        group = info["montages"].get(key)
        if not group or group.get("step_vox") != opts.step or not group.get("windings"):
            raise ValueError(f"Missing or invalid group {key}")
        file = layout / (key + ".npy")
        if digest(file) != group.get("sha256"):
            raise ValueError(f"Wrong mesh digest for {key}")
        g = np.load(file, mmap_mode="r", allow_pickle=False)
        if (
            g.dtype != np.float32
            or g.shape != tuple(group["grid_shape"])
            or g.shape[-1] != 3
            or g.ndim != 3
        ):
            raise ValueError(f"Grid shape or type mismatch for {key}")
        occupied = []
        for entry in group["windings"]:
            n = entry["id"]
            h, w = entry["shape"]
            y, x = entry["row0"], entry["col0"]
            if (
                not all(type(v) is int and v >= 0 for v in (n, x, y, h, w))
                or n in seen
                or (h, w) != opts.shape
                or y + h > len(g)
                or x + w > g.shape[1]
            ):
                raise ValueError(f"Invalid strip in {key}")
            if any(
                (max(abs(y - y0) - h + 1, abs(x - x0) - w + 1) * opts.step) < reader.PATCH
                for y0, x0 in occupied
            ):
                raise ValueError(f"Strips too close together for Reader in {key}")
            occupied.append((y, x))
            seen.add(n)
    if seen != set(range(len(seen))):
        raise ValueError("Non-contiguous strip identifiers")
    return info


def _maps(group):
    for entry in group["windings"]:
        for version in reader.WEIGHTS:
            yield f"s{entry['id']:05d}.{version}.png"


def _complete(path, meta, settings_hash):
    if path.is_symlink():
        raise ValueError(f"Cannot resume in a linked directory {path}")
    try:
        record = json.loads((path / "receipt.json").read_bytes())
        expected = record["maps"]
        if record["scan"] != settings_hash or set(expected) != set(_maps(meta)):
            return False
        return all(digest(path / f) == v for f, v in expected.items())
    except (FileNotFoundError, KeyError, TypeError, json.JSONDecodeError, UnicodeError):
        return False


def verified(layout, folder):
    """Return the provenance and strip index only after checking all paired maps."""
    folder = Path(folder)
    info = plan(layout)
    manifest = folder / "scan.json"
    settings = json.loads(manifest.read_bytes())
    h = digest(manifest)
    if (
        settings.get("layout") != digest(Path(layout) / "layout.json")
        or settings.get("reduction") != REDUCTION
        or settings.get("weights") != reader.WEIGHTS
    ):
        raise ValueError("Scan settings do not match this sweep or Reader pair")
    index = {}
    for key, meta in info["montages"].items():
        if not _complete(folder / key, meta, h):
            raise ValueError(f"Missing or damaged map pair in {key}. Resume the scan first")
        for entry in meta["windings"]:
            index[f"s{entry['id']:05d}"] = (key, entry)
    if info.get("scroll") and settings.get("scroll") != info["scroll"]:
        raise ValueError("Scan and sweep scroll IDs must match")
    return dict(
        settings, axis_xy=info.get("ax"), options=info["options"], scan=h, z=info.get("z")
    ), index


def _save_pair(tmp, group, bands):
    pitch = group["step_vox"]
    files = {}
    for entry in group["windings"]:
        top, left = entry["row0"] * pitch, entry["col0"] * pitch
        h, w = [(k - 1) * pitch for k in entry["shape"]]
        for version, band in zip(reader.WEIGHTS, bands, strict=True):
            area = band[top : top + h, left : left + w]
            preview = cv.resize(area, (w // REDUCTION, h // REDUCTION), interpolation=cv.INTER_AREA)
            name = f"s{entry['id']:05d}.{version}.png"
            path = tmp / name
            if not cv.imwrite(str(path), preview, [cv.IMWRITE_PNG_COMPRESSION, 1]):
                raise OSError(f"Failed writing {name}")
            if not np.array_equal(cv.imread(str(path), cv.IMREAD_UNCHANGED), preview):
                raise OSError(f"Failed reading back {name}")
            files[name] = digest(path)
    return files


def scan(
    source,
    layout,
    folder,
    *,
    weights_dir,
    device="cuda",
    batch=4,
    stride=240,
    block_bytes=4 * GIB,
    reverse=False,
    resume=False,
    scroll=None,
    reuse=True,
):
    """Render and score all montages, or resume a matching interrupted run.

    The manifest binds each receipt to the input geometry, volume and reading
    parameters. On recovery, rewrite only the expected files in a failed group.
    """
    layout, folder = Path(layout), Path(folder)
    info = plan(layout)
    if scroll and info.get("scroll") not in (None, scroll):
        raise ValueError("The CT scroll must match the sweep")
    if not (
        1 <= batch <= 256
        and 1 <= stride <= reader.PATCH
        and block_bytes >= math.prod(source.chunks)
    ):
        raise ValueError("Invalid scan batch, stride or chunk budget")
    digest_layout = digest(layout / "layout.json")
    settings = {
        "version": 1,
        "layout": digest_layout,
        "weights": reader.WEIGHTS,
        "scroll": scroll or info.get("scroll"),
        "reduction": REDUCTION,
        "device": device,
        "stride": stride,
        "batch": batch,
        "reverse": reverse,
        "ct": source.location if source.remote else str(Path(source.location).resolve()),
    }
    manifest = folder / "scan.json"
    if folder.is_symlink() or (folder.exists() and not resume):
        raise FileExistsError(folder)
    if folder.exists():
        if not manifest.is_file() or json.loads(manifest.read_bytes()) != settings:
            raise ValueError("Scan settings differ from an existing run. Use a new output folder")
    else:
        folder.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder.parent) as wd:
            staged = Path(wd) / "start"
            staged.mkdir()
            _json(staged / "scan.json", settings)
            staged.rename(folder)
    h = digest(manifest)
    nets = None
    skipped = count = retained = 0
    pending = {}
    for key, group in info["montages"].items():
        count += len(group["windings"])
        if _complete(folder / key, group, h):
            skipped += 1
        else:
            pending[key] = group
    tasks = (
        schedule(source, layout, pending, block_bytes, BAND)
        if reuse and len(pending) > 1
        else ((key, None) for key in pending)
    )
    for key, pool in tasks:
        group = pending[key]
        target = folder / key
        if nets is None:
            nets = reader.load_readers(weights_dir, device)
        t0 = time.monotonic()
        grid = np.load(layout / (key + ".npy"), allow_pickle=False)
        output_bytes = math.prod(s - 1 for s in grid.shape[:2]) * group["step_vox"] ** 2
        if shutil.disk_usage(
            folder
        ).free < source.reserve_bytes + 2 * output_bytes // REDUCTION**2 + (8 << 20):
            raise OSError("Insufficient free space for the next pair of maps")
        previous = pool.hits if pool is not None else 0
        ct = sample(
            source,
            grid,
            group["step_vox"],
            band=BAND,
            reverse=reverse,
            block_bytes=block_bytes,
            workers=source.workers,
            max_output=source.max_bytes,
            _pool=pool,
        )
        if pool is not None:
            retained += pool.hits - previous
        render_s = time.monotonic() - t0
        maps = reader.predict(ct, nets, device=device, batch=batch, stride=stride)
        del ct
        with tempfile.TemporaryDirectory(dir=folder) as wd:
            tmp = Path(wd)
            files = _save_pair(tmp, group, maps)
            del maps
            duration = time.monotonic() - t0
            _json(
                tmp / "receipt.json",
                {"scan": h, "maps": files, "render_s": render_s, "total_s": duration},
            )
            target.mkdir(exist_ok=True)
            for name in [*files, "receipt.json"]:
                (tmp / name).replace(target / name)
        print(
            f"{key} saved {len(files) // 2} pairs in {duration:.1f} s", file=sys.stderr, flush=True
        )
    return {
        "scan": h,
        "groups": len(info["montages"]),
        "skipped": skipped,
        "strips": count,
        "chunks": source.chunks_read,
        "cache_hits": source.cache_hits,
        "decoded_hits": retained,
        "fetched_bytes": source.bytes_fetched,
    }
