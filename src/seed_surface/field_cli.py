"""Bounded field fitting from a recto volume with optional Lasagna v2 sidecars."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import numpy as np
import requests

from ._recto import PackedRecto
from .auto_windings import propose, relative_document, write_lines
from .field import Axis, check_box, fit_recto, fit_with_samples, ridge_samples
from .tracer import threads
from .volume import GIB, ChunkStore


def native_ct(location, level):
    """Bind only an exact, public, full-resolution mask to its native CT."""
    from .cli import datasets

    if level == 0:
        for item in datasets().values():
            if location == item["m7"].removesuffix("/1") + "/0":
                return item["ct"].removesuffix("/0")
    return None


def _json(source):
    loc = os.fspath(source)
    limit = 4 << 20
    if loc.startswith(("https://", "http://")):
        with requests.get(loc, stream=True, timeout=(10, 45)) as r:
            r.raise_for_status()
            data = r.raw.read(limit + 1, decode_content=True)
    else:
        with Path(loc).open("rb") as f:
            data = f.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Oversized metadata")
    return json.loads(data)


def _bands(manifest):
    """Require the single-channel pyramid convention used by the public v2 files."""
    cfg = _json(manifest)
    refs = {}
    try:
        groups = cfg["groups"]
        if (
            cfg["version"] != 2
            or cfg["source_to_base"] != 1
            or cfg["grad_mag_encode_scale"] != 1000
            or not isinstance(groups, dict)
        ):
            raise ValueError("Expected Lasagna v2 with unit source scale and gradient scale 1000")
        level = groups["cos"]["scaledown"] - 1
        if type(level) is not int or not 0 <= level <= 8 or cfg["grad_mag_factor"] * 2**level != 1:
            raise ValueError("Lasagna gradient factor does not match the inferred fit level")
        dims = cfg["base_shape_zyx"]
        if len(dims) != 3 or not all(type(n) is int and n > 0 for n in dims):
            raise ValueError("Invalid volume dimensions")
        expected = tuple(math.ceil(n / (2**level)) for n in dims)
        for name in ("nx", "ny", "grad_mag", "cos"):
            band = groups[name]
            down = 1 if name == "cos" else 2
            if band["scaledown"] != level + down or band["channels"] != [name]:
                raise ValueError(f"Expected a scalar {name} at level {level + down}")
            file = band["zarr"]
            if (
                not isinstance(file, str)
                or not file
                or urlsplit(file).scheme
                or file.startswith("/")
                or ".." in Path(file).parts
            ):
                raise ValueError("Expected relative Lasagna Zarr paths")
            if manifest.startswith(("http://", "https://")):
                url = urljoin(manifest, file)
            else:
                url = os.fspath(Path(manifest).parent / file)
            refs[name] = (url, 2**down)
    except (KeyError, TypeError) as e:
        raise ValueError("Invalid Lasagna v2 sidecar") from e
    return refs, expected, level


def add_field_parser(sub):
    p = sub.add_parser("field", help="fit a local winding field from a recto mask")
    p.add_argument("--recto", required=True, help="aligned uint8 Zarr v2 recto level in fit voxels")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--lasagna", help="path or URL of the matching .lasagna.json")
    source.add_argument(
        "--recto-only",
        type=int,
        choices=range(9),
        metavar="LEVEL",
        help="infer normals from the mask alone. LEVEL is the fit level relative to base CT (0-8)",
    )
    p.add_argument("--axis", required=True, help="path or URL of an umbilicus JSON")
    p.add_argument("--axis-divisor", type=float, default=1, help="axis coordinates per fit voxel")
    p.add_argument(
        "--sense", choices=["CW", "ACW"], required=True, help="outward sense in XY array space"
    )
    p.add_argument(
        "--box", type=int, nargs=6, required=True, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1")
    )
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--max-samples",
        type=int,
        default=8_000_000,
        help="abort above this many ridge samples (default 8M, maximum 32M). Higher limits use more RAM",
    )
    p.add_argument(
        "--max-gib", type=float, default=6, help="largest input array, excludes solver workspace"
    )
    p.add_argument("--cache-dir", type=Path)
    p.add_argument("--cache-gib", type=float, default=1, help="cache allocation per array")
    p.add_argument("--reserve-gib", type=float, default=8)
    p.add_argument("--out", type=Path, required=True, help="new NPZ file")
    p.add_argument(
        "--relative-windings", type=Path, help="also export proposed VC3D lines to a new JSON file"
    )
    p.add_argument("--volume-uuid", help="target volume for --relative-windings")
    p.add_argument(
        "--for-strips",
        action="store_true",
        help="also store phase offsets and a packed recto mask for strip",
    )
    p.set_defaults(run=run)


def run(args):
    start = time.monotonic()
    box = check_box(args.box)
    lo, hi = np.array(box).reshape(2, 3)
    if not 1 <= args.workers <= 64:
        raise ValueError("Use 1 to 64 workers")
    if not 1 <= args.max_samples <= 32_000_000:
        raise ValueError("Use 1 to 32,000,000 ridge samples")
    if not all(
        np.isfinite(n * GIB) and n >= 0 for n in (args.max_gib, args.cache_gib, args.reserve_gib)
    ):
        raise ValueError("Invalid storage budget")
    size = math.prod(int(v) for v in hi - lo)
    if size > args.max_gib * GIB or size > 32_000_000 * 512:
        raise MemoryError("Box exceeds field budget")
    lines_path = args.relative_windings
    if (lines_path is None) != (args.volume_uuid is None) or (
        args.volume_uuid is not None and not args.volume_uuid.strip()
    ):
        raise ValueError("Supply --volume-uuid and --relative-windings together")
    if lines_path is not None and lines_path.resolve() == args.out.resolve():
        raise ValueError("Use distinct paths for the field and relative lines")
    for path in [args.out, lines_path]:
        if path is not None and os.path.lexists(path):
            raise FileExistsError(f"Output already exists: {path}")
    reserve = int(args.reserve_gib * GIB)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def ensure_space():
        required = size // 128 + (1 << 20)
        if args.for_strips:
            required += size // 8 + 4 * math.prod((int(n) + 15) // 16 for n in hi - lo)
        if shutil.disk_usage(args.out.parent).free < reserve + required:
            raise OSError("Writing the winding grid would exceed the disk reserve")

    ensure_space()
    if not np.isfinite(args.axis_divisor) or args.axis_divisor <= 0:
        raise ValueError("Expected positive axis divisor")
    try:
        obj = _json(args.axis)
        centers = np.array([[q[i] for i in "zyx"] for q in obj["control_points"]], float)
    except (TypeError, KeyError) as e:
        raise ValueError("Expected an umbilicus JSON with control_points") from e
    axis = Axis(centers / args.axis_divisor, args.sense)
    if args.lasagna is None:
        refs, shape, level = {}, None, args.recto_only
    else:
        refs, shape, level = _bands(args.lasagna)
    refs["recto"] = (args.recto, 1)
    stores = {}
    for name, (url, step) in refs.items():
        source = ChunkStore(
            url,
            workers=args.workers,
            cache=args.cache_dir,
            cache_bytes=int(args.cache_gib * GIB),
            reserve_bytes=reserve,
            max_bytes=int(args.max_gib * GIB),
        )
        if shape is not None and any(
            abs(n * step - m) >= step + 1 for m, n in zip(shape, source.shape, strict=True)
        ):
            raise ValueError(f"Shape mismatch on {name}. Check the fit level and volume")
        if (hi > np.array(source.shape[::-1]) * step).any():
            raise ValueError(f"Box outside {name}")
        stores[name] = source
    volumes = {}
    provenance = {}
    for name, source in stores.items():
        step = refs[name][1]
        if name == "recto":
            data, digest = PackedRecto.read(source, lo, hi)
        else:
            data = source.crop(lo // step, hi // step)
            digest = hashlib.sha256(data).hexdigest()
        volumes[name] = data
        provenance[name] = {
            "source": source.location,
            "sha256": digest,
            "stride": step,
            "missing_chunks": source.missing,
        }
    loaded = time.monotonic()
    with threads(args.workers):
        options = {"workers": args.workers, "max_samples": args.max_samples}
        if args.lasagna is None:
            field, stats, samples = fit_recto(box, axis, volumes["recto"], **options)
        else:
            field, stats, samples = fit_with_samples(
                box,
                axis,
                volumes["nx"],
                volumes["ny"],
                volumes["grad_mag"],
                volumes["cos"],
                ridge_samples(volumes["recto"], box),
                **options,
            )
    if not stats["samples"]:
        raise ValueError("No usable recto tracks in this box")
    extra = {}
    output = field
    if args.for_strips:
        from .strip import StripSource, calibrate_offsets

        binding = native_ct(provenance["recto"]["source"], level)
        output = StripSource(
            field, calibrate_offsets(field, samples[0]), volumes["recto"].bits, binding
        )
        extra["strip_version"] = 1
    del volumes, data
    if lines_path is not None:
        lines = propose(field, *samples, workers=args.workers)
        prefix = "proposed-" + "-".join(map(str, box[:3]))
        doc = relative_document(lines, args.volume_uuid, level, prefix)
        lines_path.parent.mkdir(parents=True, exist_ok=True)
        points = sum(map(len, lines))
        if shutil.disk_usage(lines_path.parent).free < reserve + points * 512 + (1 << 20):
            raise OSError("Writing relative lines would exceed the disk reserve")
        extra["relative"] = {"lines": len(lines), "points": points, "output": str(lines_path)}
    ensure_space()
    output.save(args.out)
    if lines_path is not None:
        write_lines(lines_path, doc)
    return {
        "box": list(box),
        "fit_level": level,
        "max_samples": args.max_samples,
        "sense": args.sense,
        "axis_divisor": args.axis_divisor,
        "volume": provenance,
        "stats": stats,
        "read_s": loaded - start,
        "fit_and_write_s": time.monotonic() - loaded,
        "output": str(args.out),
        **extra,
    }
