"""Convert the paired, verified maps of a sweep into a short 3D review list."""

from __future__ import annotations

import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

from .rank import COARSEN, HEIGHT, METHODS, SAMPLE_MM, WIDTH, candidates, combine, distinct, rows
from .scan import REDUCTION, _json, verified


def _read(path, key, strip):
    result = []
    for version in ("v3", "v4"):
        file = path / key / f"{strip}.{version}.png"
        a = cv.imread(str(file), cv.IMREAD_UNCHANGED)
        if a is None:
            raise ValueError(f"Cannot decode {file}")
        result.append(a)
    return result


def _review(working, method, hits, read, pixel_um):
    # Show the two unaltered model maps at the same contrast and scale.
    # Rectification uses only a shear about the selected center.
    scale = COARSEN * SAMPLE_MM / (0.001 * pixel_um * REDUCTION)
    h, w = 128, 480
    y, x = np.mgrid[0:h, 0:w].astype("f")
    dx = (x - (w - 1) * 0.5) * WIDTH * scale / w
    dy = (y - (h - 1) * 0.5) * HEIGHT * scale / h
    for page, start in enumerate(range(0, len(hits), 8)):
        selected = hits[start : start + 8]
        frame = np.full((31 + (h + 25) * len(selected), w * 2 + 18), 20, dtype=np.uint8)

        def label(text, x, y, frame=frame):
            cv.putText(frame, text, (x, y), cv.FONT_HERSHEY_SIMPLEX, 0.48, 239, 1, cv.LINE_AA)

        label("Reader V3", 7, 21)
        label("Reader V4", w + 12, 21)
        label("15.55 mm wide", w * 2 - 140, 21)
        for i, hit in enumerate(selected):
            row = 30 + i * (h + 25)
            a, b = read(hit["strip"])
            px = dx + (hit["x"] + 0.5) / REDUCTION - 0.5
            py = dy + (hit["y"] + 0.5) / REDUCTION - 0.5 + hit["slope"] * dx
            for j, raw in enumerate((a, b)):
                c = 5 + j * (w + 8)
                frame[row : row + h, c : c + w] = cv.remap(raw, px, py, cv.INTER_LINEAR)
            label(
                f"{start + i + 1}. {hit['strip']}    XYZ {tuple(hit['seed'])}    score {hit['score']:.5f}    valid grid {hit['support']:.0%}",
                7,
                row + h + 17,
            )
        if not cv.imwrite(str(working / f"{method}-{page + 1:03d}.png"), frame):
            raise OSError("Unable to save review sheet")


def _bands(pairs):
    """Check every receipt before pooling strips in the same CT frame."""
    bands = []
    for layout, maps in pairs:
        meta, index = verified(layout, maps)
        bands.append((meta, Path(layout), Path(maps), index))
    if len(bands) > 1:
        first = bands[0][0]
        keys = ("scroll", "ct", "stride", "reverse")
        for meta, *_ in bands:
            if not meta.get("ct") or type(meta["z"]) is not int:
                raise ValueError("Pooling needs CT source and z coordinate on every band")
            if any(meta.get(k) != first.get(k) for k in keys) or (
                meta["options"]["pixel_um"] != first["options"]["pixel_um"]
            ):
                raise ValueError("CT, voxel size, direction and stride must match across bands")
        bands.sort(key=lambda entry: (entry[0]["z"], entry[0]["scan"]))
    return bands


def rank(layout, maps, dest, *, limit=40, workers=3, also=()):
    dest = Path(dest)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    if not 1 <= limit <= 500 or not 1 <= workers <= 64:
        raise ValueError("Expected 1 to 500 results per method and 1 to 64 workers")
    bands = _bands([(layout, maps), *also])
    meta = bands[0][0]
    index = {}
    for i, (_, _, _, strips) in enumerate(bands):
        prefix = f"b{i:03d}-" if len(bands) > 1 else ""
        for name, (key, entry) in strips.items():
            index[prefix + name] = (i, name, key, entry)
    pixel_um = meta["options"]["pixel_um"]

    @lru_cache(6)
    def group(layout, key):
        return np.load(layout / (key + ".npy"), mmap_mode="r", allow_pickle=False)

    def grid(strip):
        band, _, key, entry = index[strip]
        y, x = entry["row0"], entry["col0"]
        h, w = entry["shape"]
        info, folder, _, _ = bands[band]
        return group(folder, key)[y : y + h, x : x + w], info["options"]["step"]

    def read(strip):
        band, name, key, entry = index[strip]
        info, _, folder, _ = bands[band]
        pitch = info["options"]["step"]
        a, b = _read(folder, key, name)
        expected = tuple((n - 1) * pitch // REDUCTION for n in entry["shape"])
        if a.shape != expected or b.shape != expected:
            raise ValueError(f"Map shape mismatch for {strip}")
        return a, b

    def score(strip):
        pair = read(strip)
        return candidates(*pair, pixel_um), rows(*pair, pixel_um)

    all_hits = {m: [] for m in METHODS}
    proposals = [[] for _ in bands]
    with ThreadPoolExecutor(workers) as pool:
        for strip, (row, peaks) in zip(index, pool.map(score, index), strict=True):
            proposals[index[strip][0]].extend(dict(hit, strip=strip) for hit in peaks)
            for method, hits in row.items():
                # Give every method the same one nomination per physical trace.
                if hits:
                    peak = max(hits, key=lambda hit: hit["score"])
                    all_hits[method].append(dict(peak, strip=strip))
    all_hits["combined"] = [hit for band in proposals for hit in combine(band)]

    ranked = {}
    if len(bands) > 1:
        meta = {
            k: meta.get(k) for k in ("scroll", "ct", "stride", "reverse", "weights", "reduction")
        }
        meta["options"] = {"pixel_um": pixel_um}
        meta["bands"] = [band[0] for band in bands]
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        work = Path(tmp) / "rank"
        work.mkdir()
        for method, data in all_hits.items():
            data.sort(key=lambda r: (-r["score"], r["strip"]))
            ranked[method] = distinct(data, pixel_um, grid, limit)
            if len(bands) > 1:
                for hit in ranked[method]:
                    band = index[hit["strip"]][0]
                    hit.update(band=band, axis_xy=bands[band][0]["axis_xy"])
            _review(work, method, ranked[method], read, pixel_um)
        _json(work / "rankings.json", dict(**meta, rankings=ranked))
        work.rename(dest)
    return {
        "strips": len(index),
        "positions": {k: len(v) for k, v in ranked.items()},
        "file": str(dest / "rankings.json"),
    }
