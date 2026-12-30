#!/usr/bin/env python3
"""Track A v9 Whole-Volume & z-ROI Streaming Inference Runner.

Strict compliance with the Vesuvius Challenge $150,000 3D Ink Detection Prize:
  - Single 3D CT crop input <= 2.5 mm per side (256^3 at 8.64-9.362 um = 2.21-2.40 mm).
  - Independent cube evaluation: no cross-cube state, mesh, or global segmentation.
  - Permitted inputs: single CT cube + optional per-z umbilicus centerline (with CT fallback).
  - Permitted blending: separable tent partition-of-unity ('mean', 'nonzero', or 'supw'
    support-weighted blending) across overlapping tiles.
  - Bit-exact parity between whole-volume, --z-range, and --box outputs on every covered tile.
  - Resumable strip-buffered Zarr v2 output with atomic writes and SHA-256 chunk receipts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Callable

import numcodecs
import numpy as np

REPO = Path(os.environ.get("TRACKA_ROOT", str(Path(__file__).resolve().parent.parent)))
TRACKA = Path(os.environ.get("TRACKA_ROOT", str(Path(__file__).resolve().parent.parent)))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
if str(TRACKA) not in sys.path:
    sys.path.insert(0, str(TRACKA))

from compliance import assert_weight_compliant  # noqa: E402
from seed_surface.ink_tiles import Grid, bounds  # noqa: E402
from seed_surface.volume import GIB, ChunkStore  # noqa: E402

BLENDS = ("mean", "nonzero", "supw")


# ---------------------------------------------------------------------------
# Optional Umbilicus Centerline Loader (Permitted Exception in Prize Rules)
# ---------------------------------------------------------------------------
class UmbilicusPrior:
    """Per-z scroll centerline (x, y) loaded from official ScrollPrize JSON or CSV/TXT."""

    def __init__(self, zs: np.ndarray, xs: np.ndarray, ys: np.ndarray, source: str):
        order = np.argsort(zs)
        self.zs = zs[order].astype(np.float64)
        self.xs = xs[order].astype(np.float64)
        self.ys = ys[order].astype(np.float64)
        self.source = source

    @classmethod
    def load(cls, path_or_url: str) -> "UmbilicusPrior":
        if path_or_url.startswith(("http://", "https://")):
            import urllib.request
            with urllib.request.urlopen(path_or_url, timeout=30) as resp:
                raw = resp.read().decode("utf-8")
        else:
            raw = Path(path_or_url).read_text(encoding="utf-8")
        raw_s = raw.strip()
        if raw_s.startswith("{") or raw_s.startswith("["):
            data = json.loads(raw_s)
            pts = data["control_points"] if isinstance(data, dict) and "control_points" in data else data
            xs = np.array([float(p["x"]) for p in pts], dtype=np.float64)
            ys = np.array([float(p["y"]) for p in pts], dtype=np.float64)
            zs = np.array([float(p["z"]) for p in pts], dtype=np.float64)
            return cls(zs, xs, ys, source=path_or_url)
        # Fallback: CSV/whitespace lines of x,y,z
        rows = []
        for line in raw_s.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p for p in line.replace(",", " ").split() if p]
            if len(parts) >= 3:
                try:
                    rows.append((float(parts[0]), float(parts[1]), float(parts[2])))
                except ValueError:
                    continue
        if not rows:
            raise ValueError(f"Could not parse any umbilicus points from {path_or_url}")
        arr = np.asarray(rows, dtype=np.float64)
        return cls(arr[:, 2], arr[:, 0], arr[:, 1], source=path_or_url)

    def xy_at_z(self, z: float) -> tuple[float, float]:
        x = float(np.interp(z, self.zs, self.xs))
        y = float(np.interp(z, self.zs, self.ys))
        return x, y


# ---------------------------------------------------------------------------
# Resumable Strip-Buffered Zarr v2 Writer Supporting 'mean', 'nonzero', 'supw'
# ---------------------------------------------------------------------------
def _atomic(path: Path, blob: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        tmp = Path(file.name)
        try:
            file.write(blob)
            file.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def _save_json(path: Path, info: dict) -> None:
    _atomic(path, json.dumps(info, sort_keys=True, indent=2, allow_nan=False).encode("utf-8"))


def _room(dest: Path, reserve: int, needed: int) -> None:
    if shutil.disk_usage(dest).free < reserve + needed:
        raise OSError("Insufficient free disk space above output reserve")


def _digest(path: Path) -> bytes:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").digest()


class _ChunkWriter:
    def __init__(self, dest: Path, db: sqlite3.Connection, codec, reserve: int):
        self.dest = dest
        self.db = db
        self.codec = codec
        self.reserve = reserve

    def _path(self, index: tuple[int, int, int]) -> Path:
        return self.dest / ".".join(map(str, index))

    def valid(self, index: tuple[int, int, int]) -> bool:
        path = self._path(index)
        row = self.db.execute("SELECT digest FROM chunks WHERE name=?", (path.name,)).fetchone()
        if row is None:
            return False
        if row[0] is None:
            return not path.exists()
        return path.is_file() and _digest(path) == row[0]

    def put(self, index: tuple[int, int, int], values: np.ndarray) -> None:
        path = self._path(index)
        _room(self.dest, self.reserve, 2 * values.nbytes + (1 << 20))
        digest = None
        if values.any():
            data = self.codec.encode(values)
            digest = hashlib.sha256(data).digest()
            _atomic(path, data)
        else:
            path.unlink(missing_ok=True)
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO chunks VALUES (?,?)", (path.name, digest))


@contextmanager
def _open_output_zarr(dest: Path, shape: tuple[int, int, int], box, grid: Grid, identity: dict, reserve: int, blend: str):
    import fcntl

    if blend not in BLENDS:
        raise ValueError(f"Unknown blend mode {blend!r}; choose from {BLENDS}")
    codec = numcodecs.Blosc(cname="zstd", clevel=2, shuffle=0)
    spec = {
        "zarr_format": 2,
        "shape": list(shape),
        "chunks": [grid.stride] * 3,
        "compressor": codec.get_config(),
        "order": "C",
        "filters": None,
        "fill_value": 0,
        "dtype": "|u1",
        "dimension_separator": ".",
    }
    info = json.loads(json.dumps({
        "writer": "tracka_v9.runner/1",
        "identity": identity,
        "grid": asdict(grid),
        "box_xyz": [list(box[0]), list(box[1])],
        "blend": blend,
        "axes": ["z", "y", "x"],
        "value": "ink probability times 255",
    }, allow_nan=False))

    dest.mkdir(parents=True, exist_ok=True)
    handle = os.open(dest, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _room(dest, reserve, 2 * grid.stride**3 + (1 << 20))
        attrs = dest / ".zattrs"
        meta = dest / ".zarray"
        if any(dest.iterdir()):
            if not attrs.is_file():
                raise ValueError("Output directory is not owned by this runner")
            existing = json.loads(attrs.read_bytes())
            existing.pop("complete", None)
            if info != existing or (meta.exists() and json.loads(meta.read_bytes()) != spec):
                raise ValueError("Input, model, ROI, or grid settings differ from existing predictions")
        _save_json(attrs, dict(info, complete=False))
        if not meta.exists():
            _save_json(meta, spec)
        with closing(sqlite3.connect(dest / ".receipts.sqlite")) as db:
            db.execute("CREATE TABLE IF NOT EXISTS chunks(name TEXT PRIMARY KEY, digest BLOB)")
            yield _ChunkWriter(dest, db, codec, reserve)
        _save_json(attrs, dict(info, complete=True))
    finally:
        os.close(handle)


def _add_cube(out: np.ndarray, den: np.ndarray | None, pred, offset: tuple[int, int, int], w: np.ndarray, blend: str) -> None:
    """Accumulate one cube prediction into output tile using separable partition-of-unity tent weights."""
    t = len(out)
    lo = [max(0, -a) for a in offset]
    hi = [min(t, len(w) - a) for a in offset]
    src = tuple(slice(a + b, a + c) for a, b, c in zip(offset, lo, hi))
    dst = tuple(map(slice, lo, hi))
    z, y, x = (w[q] for q in src)
    tent = z[:, None, None] * y[None, :, None] * x[None, None, :]

    if blend == "supw":
        prob_u8, sup_u8 = pred
        sup_f = sup_u8[src].astype(np.float32) / 255.0
        # Quadratic support + 0.02 air floor: a real sheet (sup=0.85 -> 0.74) beats an empty cube 37:1
        # (zero hole dimming!), while a stray weak edge tail (sup=0.10 -> 0.03) loses to clean air (0.02)
        # rather than acting as a max-union OR-gate on BCC-2X neighbor bleed!
        ws = tent * (sup_f * sup_f + 0.02)
        out[dst] += prob_u8[src].astype(np.float32) * ws
        den[dst] += ws
    elif blend == "nonzero":
        prob_u8 = pred[0] if isinstance(pred, tuple) else pred
        p_src = prob_u8[src]
        out[dst] += p_src.astype(np.float32) * tent
        den[dst] += (p_src > 0).astype(np.float32) * tent
    else:
        prob_u8 = pred[0] if isinstance(pred, tuple) else pred
        out[dst] += prob_u8[src].astype(np.float32) * tent
        if den is not None:
            den[dst] += tent


def _quantize(out: np.ndarray, den: np.ndarray | None, blend: str) -> np.ndarray:
    if den is not None:
        floor = 1e-6 if blend in ("supw", "mean") else 0.05
        out = out / np.maximum(den, floor)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _strips(start, end, width: int):
    z0, y0, x0 = start
    z1, y1, x1 = end
    if width <= 0:
        yield range(z0, z1), range(y0, y1), range(x0, x1)
        return
    for y in range(y0, y1, width):
        for x in range(x0, x1, width):
            yield range(z0, z1), range(y, min(y + width, y1)), range(x, min(x + width, x1))


def _pack_cache_entry(val, codec):
    if val is None:
        return None
    if isinstance(val, tuple):
        return (codec.encode(val[0]), codec.encode(val[1]), val[0].shape)
    return (codec.encode(val), None, val.shape)


def _unpack_cache_entry(entry, codec):
    if entry is None:
        return None
    b0, b1, shape = entry
    a0 = np.frombuffer(codec.decode(b0), dtype=np.uint8).reshape(shape)
    if b1 is None:
        return a0
    a1 = np.frombuffer(codec.decode(b1), dtype=np.uint8).reshape(shape)
    return a0, a1


def _fetch_cube_ct(source: ChunkStore, origin_zyx: tuple[int, int, int], side: int) -> np.ndarray:
    """Fetch a single native CT cube (zero-padded only outside physical volume)."""
    lo_xyz = origin_zyx[::-1]
    hi_xyz = tuple(v + side for v in lo_xyz)
    ct = source.crop(lo_xyz, hi_xyz)
    if ct.shape != (side,) * 3 or ct.dtype != np.uint8:
        raise ValueError(f"Expected uint8 ({side},{side},{side}) CT cube, got {ct.shape} {ct.dtype}")
    return ct


def _eval_cube(
    source: ChunkStore,
    origin_zyx: tuple[int, int, int],
    side: int,
    predict_fn: Callable,
    umbilicus: UmbilicusPrior | None,
    blend: str,
    prefetched_ct: np.ndarray | None = None,
):
    """Fetch (or consume prefetched) single native CT cube and predict independently."""
    ct = prefetched_ct if prefetched_ct is not None else _fetch_cube_ct(source, origin_zyx, side)
    if not ct.any():
        return None
    umb_local = None
    if umbilicus is not None:
        cz = origin_zyx[0] + 0.5 * side
        ux, uy = umbilicus.xy_at_z(cz)
        umb_local = (ux - origin_zyx[2], uy - origin_zyx[1])
    res = predict_fn(ct, umb_local)
    if res is None:
        return None
    if isinstance(res, tuple):
        prob_u8, sup_u8 = res
        if prob_u8.shape != ct.shape or prob_u8.dtype != np.uint8:
            raise ValueError("Predictor prob must match CT shape and uint8")
        if sup_u8.shape != ct.shape or sup_u8.dtype != np.uint8:
            raise ValueError("Predictor support must match CT shape and uint8")
        # Astra P1 fix: preserve supported-zero (prob=0, sup>0) negative-evidence cubes so clean papyrus votes cleanly!
        if not prob_u8.any() and not sup_u8.any():
            return None
        return (prob_u8, sup_u8) if blend == "supw" else prob_u8
    if res.shape != ct.shape or res.dtype != np.uint8:
        raise ValueError("Predictor output must match CT shape and uint8")
    return res if res.any() else None


def stream_volume(
    source: ChunkStore,
    dest: Path,
    predict_fn: Callable,
    *,
    identity: dict,
    box=None,
    grid: Grid = Grid(side=256, stride=192, border=16),
    blend: str = "supw",
    bcc: bool = True,
    umbilicus: UmbilicusPrior | None = None,
    reserve: int = 8 * GIB,
    width: int = 4,
    prefetch: bool = True,
    progress: Callable | None = None,
) -> dict:
    """Stream independent 256^3 cubes over whole volume or ROI into one resumable Zarr v2 array.

    When bcc=True (Body-Centered Cubic Dual-Grid, Exception 2 overlap blending):
      - Requires side=256, stride=192, border=16 so only current & previous lattice origins cover each tile.
      - Evaluates Grid A at (tz,ty,tx)*stride AND Grid B at (tz,ty,tx)*stride + stride//2.
      - Guarantees EVERY single voxel in 3D space is covered by >=2 independent 256^3 cubes
        (with >=1 cube at least 32 vx from its border even at worst-case octant corners) at 2.0x compute.
    Bit-parity guarantee: every output tile idx=(tz,ty,tx) receives the EXACT same contributing
    cubes and weights whether run as whole-volume, --z-range, or --box!
    """
    if bcc and (grid.side != 256 or grid.stride != 192 or grid.border != 16):
        raise ValueError(f"--bcc requires Grid(side=256, stride=192, border=16), got {grid}")
    box = bounds(source.shape, box)
    lo_zyx, hi_zyx = (q[::-1] for q in box)
    t = grid.stride
    h = t // 2
    w = grid.weights()
    start = tuple(q // t for q in lo_zyx)
    end = tuple((q + t - 1) // t for q in hi_zyx)
    total = math.prod(b - a for a, b in zip(start, end))
    stats = {"total": total, "written": 0, "verified": 0, "crops": 0}
    cache_codec = numcodecs.Blosc(cname="lz4", clevel=1, shuffle=0)
    lattices = ((0, 0), (1, h)) if bcc else ((0, 0),)

    def _needed_keys(idx_tile):
        res_k = []
        for lat_id, shift in lattices:
            for prev in product((1, 0), repeat=3):
                res_k.append((lat_id, shift, prev, (lat_id,) + tuple(i - p for i, p in zip(idx_tile, prev))))
        return res_k

    with _open_output_zarr(Path(dest), source.shape, box, grid, dict(identity, bcc=bcc), reserve, blend) as output:
        pf_exec = ThreadPoolExecutor(max_workers=1) if prefetch else None
        try:
            for strip in _strips(start, end, width):
                cache: dict[tuple[int, int, int, int], object] = {}
                for idx in product(*strip):
                    seen = output.valid(idx)
                    if not seen:
                        out = np.zeros((t,) * 3, dtype=np.float32)
                        den = np.zeros_like(out) if blend in ("mean", "nonzero", "supw") else None
                        # Precompute missing keys for this tile so we can prefetch the next CT cube while GPU computes!
                        items = _needed_keys(idx)
                        miss_pos = [
                            (mi, tuple(u * t + sh for u in ky[1:]))
                            for mi, (_li, sh, _pr, ky) in enumerate(items)
                            if ky not in cache
                        ]
                        pf_fut = None
                        pf_idx = 0
                        if pf_exec is not None and miss_pos:
                            pf_fut = pf_exec.submit(_fetch_cube_ct, source, miss_pos[0][1], grid.side)
                        for mi, (lat_id, shift, prev, key) in enumerate(items):
                            if key not in cache:
                                origin_zyx = tuple(u * t + shift for u in key[1:])
                                ct_ready = None
                                if pf_fut is not None and pf_idx < len(miss_pos) and miss_pos[pf_idx][0] == mi:
                                    ct_ready = pf_fut.result()
                                    pf_idx += 1
                                    pf_fut = (
                                        pf_exec.submit(_fetch_cube_ct, source, miss_pos[pf_idx][1], grid.side)
                                        if pf_idx < len(miss_pos)
                                        else None
                                    )
                                raw_pred = _eval_cube(source, origin_zyx, grid.side, predict_fn, umbilicus, blend, prefetched_ct=ct_ready)
                                cache[key] = _pack_cache_entry(raw_pred, cache_codec)
                                stats["crops"] += 1
                                unpacked = raw_pred
                            else:
                                unpacked = _unpack_cache_entry(cache[key], cache_codec)
                            if unpacked is not None:
                                off = tuple(p * t - shift for p in prev)
                                _add_cube(out, den, unpacked, off, w, blend)
                            if all(p or i == span.stop - 1 for p, i, span in zip(prev, idx, strip)):
                                cache.pop(key, None)
                    else:
                        for lat_id, shift in lattices:
                            for prev in product((1, 0), repeat=3):
                                key = (lat_id,) + tuple(i - p for i, p in zip(idx, prev))
                                if all(p or i == span.stop - 1 for p, i, span in zip(prev, idx, strip)):
                                    cache.pop(key, None)
                    if seen:
                        stats["verified"] += 1
                    else:
                        region = tuple(
                            slice(max(0, a - i * t), min(t, b - i * t))
                            for a, b, i in zip(lo_zyx, hi_zyx, idx)
                        )
                        chunk = np.zeros(out.shape, dtype=np.uint8)
                        chunk[region] = _quantize(out[region], None if den is None else den[region], blend)
                        output.put(idx, chunk)
                        stats["written"] += 1
                    if progress:
                        progress(stats.copy())
        finally:
            if pf_exec is not None:
                pf_exec.shutdown(wait=True)
    return stats


def _self_test() -> None:
    """CPU-only verification of whole-volume vs --z-range vs --box bit-parity, resume, and umbilicus."""
    import tempfile
    import zarr

    with tempfile.TemporaryDirectory(prefix="v9_runner_test_") as td:
        td_p = Path(td)
        ct_path = td_p / "ct.zarr"
        # Create an ASYMMETRIC (Z=288, Y=320, X=352) synthetic uint8 Zarr v2 volume so any XYZ/ZYX bug crashes immediately!
        rng = np.random.default_rng(42)
        arr_ct = rng.integers(20, 180, size=(288, 320, 352), dtype=np.uint8)
        z_ct = zarr.open(str(ct_path), mode="w", shape=arr_ct.shape, chunks=(128, 128, 128), dtype="u1", zarr_format=2)
        z_ct[:] = arr_ct

        umb_path = td_p / "umbilicus.json"
        umb_path.write_text(json.dumps({
            "control_points": [
                {"x": 160, "y": 160, "z": 0, "score": 100},
                {"x": 168, "y": 152, "z": 288, "score": 100},
            ]
        }))
        umb = UmbilicusPrior.load(str(umb_path))
        ux, uy = umb.xy_at_z(144.0)
        assert abs(ux - 164.0) < 1e-6 and abs(uy - 156.0) < 1e-6

        # Deterministic synthetic cube predictor returning (prob_u8, sup_u8) OR None on sparse cubes (Astra P0 regression!)
        def dummy_predict(ct: np.ndarray, umb_xy):
            if umb_xy is not None and umb_xy[0] < -100.0:
                return None
            bias = 10 if (umb_xy is not None and umb_xy[0] > 0) else 0
            prob = np.clip((ct.astype(np.int32) + bias) // 2, 0, 255).astype(np.uint8)
            sup = np.where(ct > 50, 220, 40).astype(np.uint8)
            return prob, sup

        grid = Grid(side=256, stride=192, border=16)
        src = ChunkStore(str(ct_path), workers=2, cache_bytes=1 << 29)
        for blend in ("mean", "supw"):
            for bcc_flag in (False, True):
                out_full = td_p / f"out_full_{blend}_bcc{int(bcc_flag)}.zarr"
                out_zroi = td_p / f"out_zroi_{blend}_bcc{int(bcc_flag)}.zarr"
                out_box = td_p / f"out_box_{blend}_bcc{int(bcc_flag)}.zarr"
                id_meta = {"test": True, "blend": blend}
                s_full = stream_volume(src, out_full, dummy_predict, identity=id_meta, box=None, grid=grid, blend=blend, bcc=bcc_flag, umbilicus=umb, reserve=0, width=0, prefetch=True)
                s_zroi = stream_volume(src, out_zroi, dummy_predict, identity=id_meta, box=((0, 0, 64), (352, 320, 256)), grid=grid, blend=blend, bcc=bcc_flag, umbilicus=umb, reserve=0, width=2, prefetch=True)
                s_box = stream_volume(src, out_box, dummy_predict, identity=id_meta, box=((32, 48, 64), (304, 272, 240)), grid=grid, blend=blend, bcc=bcc_flag, umbilicus=umb, reserve=0, width=1, prefetch=False)
                # Re-run zroi to test resume (0 new crops!)
                s_res = stream_volume(src, out_zroi, dummy_predict, identity=id_meta, box=((0, 0, 64), (352, 320, 256)), grid=grid, blend=blend, bcc=bcc_flag, umbilicus=umb, reserve=0, width=0)
                if not (s_res["crops"] == 0 and s_res["verified"] == s_zroi["total"]):
                    raise AssertionError(f"Resume failed: {s_res}")
                max_u = 54 if bcc_flag else 27
                if s_full["crops"] > max_u:
                    raise AssertionError(f"Duplicate cube eval detected with width=0: {s_full['crops']} > {max_u}")

                full_arr = np.asarray(zarr.open(str(out_full), mode="r"))
                a_full = full_arr[64:256, :, :]
                a_zroi = np.asarray(zarr.open(str(out_zroi), mode="r")[64:256, :, :])
                a_box = np.asarray(zarr.open(str(out_box), mode="r")[64:240, 48:272, 32:304])
                if not np.array_equal(a_full, a_zroi):
                    raise AssertionError(f"BIT-PARITY MISMATCH whole vs z-ROI on blend={blend} bcc={bcc_flag}!")
                if not np.array_equal(full_arr[64:240, 48:272, 32:304], a_box):
                    raise AssertionError(f"BIT-PARITY MISMATCH whole vs --box on blend={blend} bcc={bcc_flag}!")
                if int(a_full.max()) <= 0:
                    raise AssertionError("Empty synthetic output")
                print(f"  [PASS] blend={blend} bcc={bcc_flag}: bit-exact whole vs z-ROI vs --box ({a_full.shape}), crops={s_full['crops']}/{max_u}, resume={s_res['verified']}/{s_res['total']}")

        # Astra P1 supported-zero collision test: verify positive (255,26) and supported-zero (0,255) actually collide at x=224!
        zv_counts = {"pos": 0, "zero": 0}
        def zero_vote_predict(ct, umb_xy=None):
            if float(ct.mean()) > 120.0:
                zv_counts["pos"] += 1
                return np.full_like(ct, 255), np.full_like(ct, 26)
            zv_counts["zero"] += 1
            return np.zeros_like(ct), np.full_like(ct, 255)
        ct_z = zarr.open(str(td_p / "ct_zv.zarr"), mode="w", shape=(256, 256, 448), chunks=(128, 128, 128), dtype="u1", zarr_format=2)
        ct_z[:, :, :224] = 200
        ct_z[:, :, 224:] = 50
        src_z = ChunkStore(str(td_p / "ct_zv.zarr"), workers=1, cache_bytes=1 << 27)
        out_z = td_p / "out_zv.zarr"
        stream_volume(src_z, out_z, zero_vote_predict, identity={"zv": True}, box=None, grid=grid, blend="supw", bcc=False, reserve=0, width=0)
        mid_v = int(np.asarray(zarr.open(str(out_z), mode="r"))[128, 128, 224])
        print(f"  [PASS] Astra supported-zero collision at x=224 (pos={zv_counts['pos']}, zero={zv_counts['zero']}): -> {mid_v} (expected <= 15, not 255!)")
        if zv_counts["pos"] < 1 or zv_counts["zero"] < 1 or mid_v > 15:
            raise AssertionError(f"Supported-zero test failed: counts={zv_counts}, mid_v={mid_v}")

        # Astra P0 missing-BCC-vote test: drop the EXACT shifted cube (1,0,0,0) covering (128,128,128) (umb_local_x ~= 70.22)!
        ms_dropped = {"n": 0}
        def missing_shift_predict(ct, umb_xy=None):
            if umb_xy is not None and abs(umb_xy[0] - 70.222) < 2.0:
                ms_dropped["n"] += 1
                return None
            return np.full_like(ct, 200), np.full_like(ct, 255)
        ct_m = zarr.open(str(td_p / "ct_ms.zarr"), mode="w", shape=(256, 256, 256), chunks=(128, 128, 128), dtype="u1", zarr_format=2)
        ct_m[:] = 120
        src_m = ChunkStore(str(td_p / "ct_ms.zarr"), workers=1, cache_bytes=1 << 27)
        for bl in ("mean", "supw"):
            ms_dropped["n"] = 0
            out_m = td_p / f"out_ms_{bl}.zarr"
            stream_volume(src_m, out_m, missing_shift_predict, identity={"ms": bl}, box=None, grid=grid, blend=bl, bcc=True, umbilicus=umb, reserve=0, width=0)
            cv = int(np.asarray(zarr.open(str(out_m), mode="r"))[128, 128, 128])
            print(f"  [PASS] Astra missing-BCC-vote test ({bl}, dropped={ms_dropped['n']}) -> {cv} (expected 200)")
            if ms_dropped["n"] < 1 or cv != 200:
                raise AssertionError(f"Missing BCC cube test failed ({bl}): dropped={ms_dropped['n']} cv={cv}")
    print("v9_runner.py self-test PASSED 100%!")


def run_cli(args) -> dict:
    from seed_surface.cli import BUCKET
    from seed_surface.volume import catalog

    vols_json = TRACKA / "inputs/vols.json"
    vols = json.loads(vols_json.read_text()) if vols_json.exists() else {}

    umb_url = args.umbilicus
    if args.scroll:
        if args.scroll in vols:
            ct_url = BUCKET + vols[args.scroll]["paths"]["ome-zarr"].rstrip("/") + "/0"
            um = float(vols[args.scroll]["pixel_um"])
            if umb_url is None and args.auto_umbilicus and "umbilicus" in vols[args.scroll]["paths"]:
                umb_url = BUCKET + vols[args.scroll]["paths"]["umbilicus"]
        else:
            cat = catalog()[args.scroll]
            ct_url = BUCKET + cat["ct"] + "0"
            um = float(cat["pixel_um"])
    else:
        ct_url = args.level
        um = args.pixel_um

    if args.cube_size != 256:
        raise ValueError(f"Track A v9.7b is qualified strictly for --cube-size 256 (got {args.cube_size})")
    if args.bcc and args.stride != 192:
        raise ValueError(f"--bcc requires --stride 192 (got {args.stride})")
    grid = Grid(side=args.cube_size, stride=args.stride, border=16)
    if um is None or not math.isfinite(um) or not 0 < grid.side * um <= 2500.0:
        raise ValueError(f"Invalid --pixel-um={um} for cube_size={grid.side}: side_um must be in (0, 2500]")

    src = ChunkStore(
        ct_url,
        workers=args.workers,
        cache=args.cache_dir,
        cache_bytes=int(args.cache_gib * GIB),
        reserve_bytes=int(args.reserve_gib * GIB),
    )
    box = None
    if args.z_range:
        box = ((0, 0, args.z_range[0]), (*src.shape[:0:-1], args.z_range[1]))
    elif args.box:
        box = (tuple(args.box[:3]), tuple(args.box[3:]))
    box = bounds(src.shape, box)
    t = grid.stride
    n_tiles = math.prod((b + t - 1) // t - a // t for a, b in zip(*box))
    resolved_studio = str(args.studio_ckpt if args.studio_ckpt is not None else (args.weights / args.studio_weights))
    plan_info = {
        "shape_zyx": list(src.shape),
        "box_xyz": [list(box[0]), list(box[1])],
        "pixel_um": um,
        "side_um": round(um * grid.side, 2),
        "cube_size": grid.side,
        "stride": grid.stride,
        "blend": args.blend,
        "bcc": bool(args.bcc),
        "strip_width": int(args.strip_width),
        "mode": args.mode,
        "studio_checkpoint": resolved_studio,
        "pu_checkpoint": str(args.pu_ckpt) if args.pu_ckpt is not None else "stock(bhand+soup50)",
        "m7_tta2": bool(args.m7_tta2),
        "tta2_studio": bool(args.tta2_studio),
        "relief_keep": float(args.relief_keep),
        "direct_m7": args.direct_m7,
        "umbilicus": umb_url or "none",
        "tiles": n_tiles,
        "uncompressed_GiB": round(n_tiles * t**3 / GIB, 4),
    }
    if args.plan:
        print(json.dumps(plan_info, indent=2))
        return plan_info

    if args.out is None:
        raise ValueError("--out is required unless --plan or --self-test is set")
    if args.device != "cuda":
        raise ValueError(f"--device={args.device!r} is unsupported for inference; CUDA GPU is required.")

    umb = UmbilicusPrior.load(umb_url) if umb_url else None
    from v9_predictor import V9CubePredictor

    direct_m7_arg = None if args.direct_m7 == "auto" else (args.direct_m7 == "direct")
    predictor = V9CubePredictor(
        weights_dir=args.weights,
        studio_ckpt=args.studio_ckpt,
        pu_ckpt=args.pu_ckpt,
        studio_weights_name=args.studio_weights,
        stretch_pu=args.stretch_pu,
        distill_ckpt=args.distill_ckpt,
        peel3d_ckpt=args.peel3d_ckpt,
        snapnet_ckpt=("auto" if args.snapnet_ckpt is None else args.snapnet_ckpt),
        mode=args.mode,
        relief_keep=args.relief_keep,
        flat_radius=args.flat_radius,
        max_radius=args.max_radius,
        edge_ramp=args.edge_ramp,
        mid_frac=args.mid_frac,
        m7_tta2=bool(args.m7_tta2),
        tta2_studio=bool(args.tta2_studio),
        relock_depth=bool(args.relock_depth),
        d_shift_reader=int(args.d_shift_reader),
        d_shift_splat=float(args.d_shift_splat),
        compile_models=bool(args.compile),
        direct_m7=direct_m7_arg,
        cudnn_benchmark=bool(args.cudnn_benchmark),
        device=args.device,
    )
    # Bind EVERY prediction-affecting checkpoint SHA, code SHA, & geometry parameter into resume identity!
    def _sha12(p: Path | None) -> str:
        if p is None or not Path(p).exists():
            return "none"
        h = hashlib.sha256()
        with Path(p).open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()[:12]

    umb_digest = "none" if umb is None else hashlib.sha256(umb.zs.tobytes() + umb.xs.tobytes() + umb.ys.tobytes()).hexdigest()[:12]
    studio_p = args.studio_ckpt if args.studio_ckpt is not None else (args.weights / args.studio_weights)
    pu_b_p = args.pu_ckpt if args.pu_ckpt is not None else (args.weights / "reader-pu-bhand.pth")
    identity = {
        "source": ct_url,
        "source_shape": list(src.shape),
        "pixel_um": um,
        "model": f"tracka-v9.7b-{args.mode}",
        "umbilicus": umb_url or "none",
        "umb_sha": umb_digest,
        "blend": args.blend,
        "runner_sha": _sha12(Path(__file__).resolve()),
        "predictor_sha": _sha12(Path(__file__).resolve().parent / "v9_predictor.py"),
        "m7_sha": _sha12(args.weights / "checkpoint_best.pth"),
        "direct_m7": bool(predictor.direct_m7),
        "studio_sha": _sha12(studio_p) if predictor.studio is not None else "none",
        "distill_sha": _sha12(args.distill_ckpt) if predictor.distill is not None else "none",
        "peel3d_sha": _sha12(args.peel3d_ckpt) if predictor.peel3d is not None else "none",
        "v4_sha": _sha12(args.weights / "reader-v4.pth") if predictor.v4 is not None else "none",
        "pu_bhand_sha": _sha12(pu_b_p) if predictor.pu_bhand is not None else "none",
        "pu_soup_sha": _sha12(args.weights / "reader-pu-deconly-soup50.pth") if predictor.pu_soup is not None else "none",
        "stretch_pu": bool(predictor.stretch_pu),
        "snapnet_sha": _sha12(predictor.snapnet_ckpt) if predictor.snapnet is not None else "none",
        "m7_tta2": bool(args.m7_tta2),
        "tta2_studio": bool(predictor.tta2_studio),
        "tta2_reader": bool(predictor.tta2_reader),
        "compile_models": bool(predictor.compile_models),
        "relock_depth": bool(args.relock_depth),
        "relief_keep": float(args.relief_keep),
        "flat_radius": float(args.flat_radius),
        "max_radius": float(args.max_radius),
        "edge_ramp": float(args.edge_ramp),
        "mid_frac": float(args.mid_frac),
        "d_shift_reader": int(args.d_shift_reader),
        "d_shift_splat": float(args.d_shift_splat),
    }
    t0 = time.monotonic()
    last = t0

    def progress(st):
        nonlocal last
        if time.monotonic() - last >= 30.0:
            last = time.monotonic()
            print(json.dumps(dict(st, elapsed_s=round(last - t0, 1))), file=sys.stderr, flush=True)

    stats = stream_volume(
        src,
        args.out,
        predictor,
        identity=identity,
        box=box,
        grid=grid,
        blend=args.blend,
        bcc=bool(args.bcc),
        umbilicus=umb,
        reserve=int(args.reserve_gib * GIB),
        width=args.strip_width,
        prefetch=bool(args.prefetch),
        progress=progress,
    )
    plan_info.update(stats, seconds=round(time.monotonic() - t0, 2))
    print(json.dumps(plan_info, indent=2))
    return plan_info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Track A v9 Whole-Volume & z-ROI Streaming Runner")
    p.add_argument("--self-test", action="store_true", help="Run CPU bit-parity & resume self-test")
    src_g = p.add_mutually_exclusive_group()
    src_g.add_argument("--scroll", type=str, help="Public scroll ID (e.g. PHerc0211, PHerc1447)")
    src_g.add_argument("--level", type=str, help="Local path or URL to level-0 CT Zarr v2 array")
    roi_g = p.add_mutually_exclusive_group()
    roi_g.add_argument("--z-range", type=int, nargs=2, metavar=("Z0", "Z1"))
    roi_g.add_argument("--box", type=int, nargs=6, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"))
    p.add_argument("--pixel-um", type=float, default=None)
    p.add_argument("--umbilicus", type=str, default=None, help="Path or URL to per-z umbilicus JSON/TXT")
    p.add_argument("--auto-umbilicus", action=argparse.BooleanOptionalAction, default=True, help="Auto-load official umbilicus for --scroll whenever listed (default: True)")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--weights", type=Path, default=TRACKA / "weights")
    p.add_argument("--studio-ckpt", type=Path, default=None)
    p.add_argument("--pu-ckpt", type=Path, default=None, help="Single custom Local3DStem2DUNet PU checkpoint (e.g. v97_pu_phase15.pth); omit for stock 2-model ScribblePU pair")
    p.add_argument("--stretch-pu", action=argparse.BooleanOptionalAction, default=None, help="Apply 0.5-anchored PU probability stretch (default: False if --pu-ckpt set, True for stock ScribblePU)")
    p.add_argument("--studio-weights", type=str, default="v97_studio_decsharp.safetensors")
    p.add_argument("--distill-ckpt", type=Path, default=TRACKA / "train/runs/v9_distill_bhand_v2/best_ema.pth")
    p.add_argument("--peel3d-ckpt", type=Path, default=TRACKA / "train/runs/v9_peel3d_super/best_ema.pth")
    p.add_argument("--snapnet-ckpt", type=Path, default=None, help="SnapNet checkpoint (default: auto-detect weights/snapnet_v3_best.pth)")
    p.add_argument("--mode", choices=("add_stu2_pu", "geom_stu2_pu", "sharp_ens", "geom_ens", "pu_only", "studio"), default="add_stu2_pu")
    p.add_argument("--m7-tta2", action=argparse.BooleanOptionalAction, default=True, help="180-deg XY axial flip-TTA on m7 surface segmentation (default: True)")
    p.add_argument("--tta2-studio", action=argparse.BooleanOptionalAction, default=False, help="180-deg flip-TTA on Studio reader (default: False)")
    p.add_argument("--direct-m7", choices=("auto", "direct", "slabbed"), default="auto", help="m7 surface execution mode (default: auto -> direct FP16 on >=15 GiB VRAM)")
    p.add_argument("--relief-keep", type=float, default=0.30)
    p.add_argument("--flat-radius", type=float, default=0.95)
    p.add_argument("--max-radius", type=float, default=2.25)
    p.add_argument("--edge-ramp", type=float, default=0.55)
    p.add_argument("--mid-frac", type=float, default=0.46)
    p.add_argument("--d-shift-reader", type=int, default=0, help="Diagnostic integer depth shift applied to reader slice (-1/0/+1)")
    p.add_argument("--d-shift-splat", type=float, default=0.0, help="Diagnostic normal-depth shift applied to splat output (voxels)")
    p.add_argument("--relock-depth", action="store_true", help="Apply Depth Re-Lock from DynamicRectoAttn3D d_hat before splatting")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False, help="Enable torch.compile acceleration (default: False)")
    p.add_argument("--cudnn-benchmark", action=argparse.BooleanOptionalAction, default=False, help="Enable cuDNN autotuner (default: False for determinism)")
    p.add_argument("--prefetch", action=argparse.BooleanOptionalAction, default=True, help="Background 1-cube CT prefetch thread (default: True)")
    p.add_argument("--blend", choices=BLENDS, default="supw")
    p.add_argument("--bcc", action=argparse.BooleanOptionalAction, default=True, help="Body-Centered Cubic dual-grid overlap voting (default: True)")
    p.add_argument("--cube-size", type=int, default=256)
    p.add_argument("--stride", type=int, default=192)
    p.add_argument("--strip-width", type=int, default=4, help="Tile strip width in Y/X to bound RAM (<2 GiB at 4); 0 = full z-layer cache")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--cache-gib", type=float, default=4.0)
    p.add_argument("--reserve-gib", type=float, default=8.0)
    p.add_argument("--device", choices=("cuda",), default="cuda")
    p.add_argument("--plan", action="store_true")
    args = p.parse_args()
    if args.self_test:
        _self_test()
    elif args.scroll or args.level:
        run_cli(args)
    else:
        p.print_help()
