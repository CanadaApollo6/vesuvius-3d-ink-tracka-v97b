"""Command-line interface. Full-resolution XYZ everywhere except Zarr storage."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from .tracer import TraceOptions, trace
from .volume import GIB, ChunkStore, catalog

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"


def datasets():
    return {
        k: {"m7": BUCKET + v["m7"] + "1", "ct": BUCKET + v["ct"] + "0", "pixel_um": v["pixel_um"]}
        for k, v in catalog().items()
    }


def source_args(p, kind, *, ink_volume=False):
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--scroll", choices=sorted(datasets()), help="public scan ID")
    level = {"m7": "level-1 m7", "ct": "level-0 CT", "recto": "level-0 recto prediction"}[kind]
    group.add_argument("--level", help=f"path or URL of a {level} Zarr v2 array with .zarray")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--cache-dir", type=Path, help="optional local cache for HTTP chunks")
    p.add_argument("--cache-gib", type=float, default=2, help="limit cached bytes per array")
    writes = "cache and output writes" if ink_volume else "cache writes"
    p.add_argument(
        "--reserve-gib", type=float, default=8, help=f"GiB to keep free for {writes}"
    )
    p.add_argument(
        "--max-gib", type=float, default=12, help="limit input crop size, excludes working memory"
    )
    pitch = "required with --level" if ink_volume else "defaults to public value or 8.64"
    p.add_argument("--pixel-um", type=float, help=f"native voxel size, {pitch}")
    p.add_argument("--out", type=Path, required=True, help="new output path")


def open_store(args, kind):
    limits = (args.cache_gib, args.reserve_gib, args.max_gib)
    if any(not math.isfinite(n * GIB) or n < 0 for n in limits) or not args.max_gib:
        raise ValueError("Byte limits must be finite and nonnegative with a positive crop limit")
    path = args.level
    if args.scroll:
        if kind == "recto":
            path = BUCKET + catalog()[args.scroll]["m7"] + "0"
        else:
            path = datasets()[args.scroll][kind]
    return ChunkStore(
        path,
        workers=args.workers,
        cache=args.cache_dir,
        cache_bytes=int(args.cache_gib * GIB),
        reserve_bytes=int(args.reserve_gib * GIB),
        max_bytes=int(args.max_gib * GIB),
    )


def pixel_size(args):
    if args.pixel_um is not None:
        return args.pixel_um
    return datasets()[args.scroll]["pixel_um"] if args.scroll else 8.64


def geometry_args(p, width, height):
    p.add_argument("--width", type=int, default=width, help="horizontal extent in native voxels")
    p.add_argument("--height", type=int, default=height, help="vertical extent in native voxels")
    p.add_argument("--step", type=int, default=10, help="mesh pitch in native voxels")
    p.add_argument(
        "--axis",
        nargs=2,
        type=float,
        metavar=("X", "Y"),
        help="approximate scroll center at the seed, to orient the normals",
    )


def run_trace(args):
    opt = TraceOptions(args.width, args.height, args.step, pixel_size(args), args.workers)
    source = open_store(args, "m7")
    bounds = (args.bounds[:3], args.bounds[3:]) if args.bounds else None
    surface = trace(
        source,
        args.seed,
        options=opt,
        axis_xy=args.axis,
        bounds=bounds,
        pack_mask=getattr(args, "pack_mask", False),
    )
    if args.scroll:
        surface.details.update(scroll=args.scroll, m7=datasets()[args.scroll]["m7"])
    surface.save(args.out)
    return surface.metadata(args.out.name)


def run_stack(args):
    from .stack import _seeds, crossing_seeds, reconstruct, stack_layout
    from .tracer import PreparedVolume

    start = time.monotonic()
    opt = TraceOptions(args.width, args.height, args.step, pixel_size(args), args.workers)
    src = open_store(args, "m7")
    if args.line:
        center = np.mean(np.asarray(args.line).reshape(2, 3), axis=0)
    else:
        seeds = _seeds(args.seed)
        center = seeds[len(seeds) // 2]
    lo, hi = stack_layout(src.shape, center, opt, depth=args.depth, max_work_bytes=src.max_bytes)
    axis = args.axis if args.axis is not None else np.array(src.shape[::-1][:2]) - 0.5
    ctx = PreparedVolume(src.crop(lo, hi), origin=2 * lo, axis_xy=axis)
    loaded = time.monotonic()
    if args.line:
        seeds = crossing_seeds(ctx, args.line[:3], args.line[3:])
    result = reconstruct(ctx, seeds, options=opt, depth=args.depth)
    result.details.update(
        load_s=loaded - start,
        wall_s=time.monotonic() - start,
        line=args.line,
        scroll=args.scroll,
        m7=datasets()[args.scroll]["m7"] if args.scroll else args.level,
        chunks=src.chunks_read,
        missing_chunks=src.missing,
        cache_hits=src.cache_hits,
        fetched_bytes=src.bytes_fetched,
    )
    if all(layer.surface is None for layer in result.layers):
        raise ValueError("No layer has connected surface support through the seed line")
    return result.save(args.out)


def run_sweep(args):
    from .sweep import SweepOptions, pack, strips

    opt = SweepOptions(
        width=args.width,
        height=args.height,
        step=args.step,
        pixel_um=pixel_size(args),
        workers=args.workers,
        limit=args.limit,
        target=args.target,
        minimum=args.minimum,
    )
    if not (1 <= args.group <= 8) or args.margin < 0:
        raise ValueError("Expected group side in [1,8] and nonnegative margin")
    start = time.monotonic()
    src = open_store(args, "m7")
    extent = np.array(src.shape[::-1]) * 2
    axis = np.array(args.axis) if args.axis is not None else extent[:2] / 2 - 0.5
    x0, y0, x1, y1 = args.box or (0, 0, *extent[:2])
    dz = opt.height // 2 + args.margin
    lo = np.maximum(0, np.array([x0, y0, args.z - dz]) // 2)
    hi = np.minimum(extent // 2, (np.array([x1, y1, args.z + dz]) + 1) // 2)
    if not lo[2] * 2 <= args.z < hi[2] * 2:
        raise ValueError("Requested z lies outside volume")
    volume = src.crop(lo, hi)
    loaded = time.monotonic()
    items = list(strips(volume, args.z, origin=lo * 2, axis_xy=axis, options=opt))
    del volume
    generated = time.monotonic()
    info = {
        "scroll": args.scroll.removeprefix("PHerc") if args.scroll else None,
        "z": args.z,
        "ax": axis.tolist(),
        "base": (2 * lo).tolist(),
        "end": (2 * hi).tolist(),
        "load_s": loaded - start,
        "generate_s": generated - loaded,
        "chunks": src.chunks_read,
        "cache_hits": src.cache_hits,
        "missing_chunks": src.missing,
        "fetched_bytes": src.bytes_fetched,
    }
    if args.scroll:
        info["m7"] = datasets()[args.scroll]["m7"]
    meta = pack(items, args.out, opt, group=args.group, details=info)
    return dict(
        **info, strips=len(items), groups=len(meta["montages"]), total_s=time.monotonic() - start
    )


def run_review(args):
    from .review import export_layers, inspect_patch

    source = open_store(args, "ct")
    if args.action == "inspect":
        return inspect_patch(
            source, args.surface, args.out, limit=args.probes, radius=args.radius, point=args.point
        )
    if not math.isfinite(args.block_gib) or args.block_gib <= 0:
        raise ValueError("Expected a positive decoded block limit")
    return export_layers(
        source,
        args.surface,
        args.out,
        band=args.band,
        reverse=args.reverse,
        blur=args.blur,
        workers=args.workers,
        block_bytes=int(args.block_gib * GIB),
        pixel_um=pixel_size(args),
    )


def run_scan(args):
    from .scan import scan

    if not math.isfinite(args.block_gib) or args.block_gib <= 0:
        raise ValueError("Expected a positive decoded block limit")
    return scan(
        open_store(args, "ct"),
        args.sweep,
        args.out,
        weights_dir=args.weights,
        device=args.device,
        batch=args.batch,
        stride=args.stride,
        block_bytes=int(args.block_gib * GIB),
        reverse=args.reverse,
        resume=args.resume,
        scroll=args.scroll.removeprefix("PHerc") if args.scroll else None,
        reuse=not args.no_reuse,
    )


def run_rank(args):
    from .survey import rank

    return rank(
        args.sweep, args.scan, args.out, limit=args.limit, workers=args.workers, also=args.also
    )


def run_expand(args):
    from .rank import nomination

    if args.retain_from:
        from .retain import expand, selection

        if args.bounds or args.axis is not None:
            raise ValueError("--retain-from uses the sweep axis and aligns its own crop")
        selected = selection(args.ranking, args.method, args.rank, args.scroll, args.retain_from)
        um = selected.pixel_um if args.pixel_um is None else args.pixel_um
        opt = TraceOptions(args.width, args.height, args.step, um, args.workers)
        result = expand(open_store(args, "m7"), selected, opt)
        if args.scroll:
            result.details.update(scroll=args.scroll, m7=datasets()[args.scroll]["m7"])
        result.save(args.out)
        return result.metadata(args.out.name)

    args.seed, pixel_um, axis, _ = nomination(args.ranking, args.method, args.rank, args.scroll)
    if args.axis is None:
        args.axis = axis
    if args.pixel_um is None:
        args.pixel_um = pixel_um
    return run_trace(args)


def parser():
    root = argparse.ArgumentParser(
        prog="seed-surface",
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = root.add_subparsers(dest="action", required=True)
    sub.add_parser("list", help="show public scan IDs, voxel sizes and source URLs").set_defaults(
        run=lambda args: datasets()
    )
    p = sub.add_parser(
        "trace",
        help="make a VC3D tifxyz surface from a single point",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    source_args(p, "m7")
    geometry_args(p, 3400, 1800)
    p.add_argument(
        "--pack-mask",
        action="store_true",
        help="store the m7 crop in bits, rejecting values other than 0 or 255",
    )
    p.add_argument("--seed", nargs=3, type=float, required=True, metavar=("X", "Y", "Z"))
    p.add_argument(
        "--bounds",
        nargs=6,
        type=int,
        metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"),
        help="optional half-open native XYZ crop, rounded outwards to level-1 samples",
    )
    p.set_defaults(run=run_trace)
    stack = sub.add_parser(
        "stack",
        help="trace ordered layers through a line",
        description="Trace several sheets together. For this command --max-gib limits the estimated array working set.",
    )
    source_args(stack, "m7")
    geometry_args(stack, 2240, 2240)
    points = stack.add_mutually_exclusive_group(required=True)
    points.add_argument(
        "--seed",
        type=float,
        nargs=3,
        action="append",
        metavar=("X", "Y", "Z"),
        help="one native point per sheet, repeat in order along a line",
    )
    points.add_argument(
        "--line",
        type=float,
        nargs=6,
        metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"),
        help="infer seeds from m7 peaks between these points",
    )
    stack.add_argument("--depth", type=int, default=208, help="profile half-width in native voxels")
    stack.set_defaults(run=run_stack)
    b = sub.add_parser(
        "sweep",
        help="propose strips crossing a transverse plane, without clicks",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    source_args(b, "m7")
    geometry_args(b, 3360, 1440)
    b.set_defaults(step=12, run=run_sweep)
    b.add_argument("--z", type=int, required=True, help="native z plane")
    b.add_argument(
        "--box",
        type=int,
        nargs=4,
        metavar=("X0", "Y0", "X1", "Y1"),
        help="native XY window, high bounds exclusive, defaults to full scan",
    )
    b.add_argument("--margin", type=int, default=432, help="extra native voxels at either z end")
    b.add_argument("--limit", type=int, default=1300, help="maximum strips")
    b.add_argument(
        "--target", type=float, default=0.815, help="stop near this fraction of sampled points"
    )
    b.add_argument("--minimum", type=float, default=0.39, help="minimum strip quality")
    b.add_argument("--group", type=int, default=4, help="number of strips on a side of each batch")
    for cmd, description in [
        ("render", "sample a native-resolution CT stack and fiber view"),
        ("inspect", "check orientation and view three orthogonal sections"),
    ]:
        v = sub.add_parser(
            cmd, help=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter
        )
        source_args(v, "ct")
        v.add_argument("--surface", type=Path, required=True, help="VC3D tifxyz directory")
        v.set_defaults(run=run_review)
        if cmd == "render":
            v.add_argument(
                "--band", type=int, default=8, help="layers on each side of the middle layer"
            )
            v.add_argument("--reverse", action="store_true", help="reverse depth order")
            v.add_argument("--block-gib", type=float, default=4, help="max decoded CT chunk memory")
            v.add_argument("--blur", type=float, default=0.7, help="normal smoothing in grid steps")
        else:
            v.add_argument(
                "--point",
                type=float,
                nargs=3,
                metavar=("X", "Y", "Z"),
                help="native cross-section center, defaults to seed or mesh center",
            )
            v.add_argument(
                "--probes", type=int, default=48, help="max number of CT blocks to inspect"
            )
            v.add_argument("--radius", type=int, default=192, help="slice radius in native voxels")
    scan = sub.add_parser(
        "scan", help="run both Reader checkpoints on a sweep, one group at a time"
    )
    source_args(scan, "ct")
    scan.add_argument("--sweep", type=Path, required=True)
    scan.add_argument(
        "--weights", type=Path, required=True, help="folder with reader-v3.pth and reader-v4.pth"
    )
    scan.add_argument("--batch", type=int, default=4)
    scan.add_argument("--stride", type=int, default=240)
    scan.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    scan.add_argument("--reverse", action="store_true", help="read from the opposite side")
    scan.add_argument(
        "--resume", action="store_true", help="verify existing groups and redo partial ones"
    )
    scan.add_argument("--block-gib", type=float, default=4)
    scan.add_argument(
        "--no-reuse",
        action="store_true",
        help="render in layout order and discard decoded CT chunks between pieces",
    )
    scan.set_defaults(run=run_scan)
    r = sub.add_parser("rank", help="map the strongest short rows back into CT space")
    r.add_argument("--sweep", type=Path, required=True)
    r.add_argument("--scan", type=Path, required=True)
    r.add_argument(
        "--also",
        type=Path,
        nargs=2,
        action="append",
        default=[],
        metavar=("SWEEP", "SCAN"),
        help="pool another sweep and scan of this volume",
    )
    r.add_argument("--limit", type=int, default=40)
    r.add_argument("--workers", type=int, default=3)
    r.add_argument("--out", type=Path, required=True)
    r.set_defaults(run=run_rank)
    exp = sub.add_parser("expand", help="retrace a nominated point with a larger flattened surface")
    source_args(exp, "m7")
    geometry_args(exp, 4480, 2560)
    exp.add_argument("--ranking", type=Path, required=True, help="path to rankings.json")
    exp.add_argument(
        "--retain-from",
        type=Path,
        metavar="SWEEP",
        help="use the original start and choose the pitch retaining more of the ranked row",
    )
    exp.add_argument("--method", choices=["combined", "pen", "hot", "row", "rid"], default="pen")
    exp.add_argument("--rank", type=int, default=1, help="one-based position on review sheet")
    exp.add_argument("--bounds", type=int, nargs=6, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"))
    exp.set_defaults(run=run_expand)
    from .ct_ink import add_ink_parser
    from .field_cli import add_field_parser
    from .planar_cli import add_line_parser
    from .strip import add_strip_parser
    from .track_store import add_tracks_parser
    from .turns_cli import add_parser

    add_parser(sub)
    add_line_parser(sub)
    add_tracks_parser(sub, source_args)
    add_ink_parser(sub, source_args)
    add_field_parser(sub)
    add_strip_parser(sub)
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if (
            hasattr(args, "out")
            and not getattr(args, "resume", False)
            and (args.out.exists() or args.out.is_symlink())
        ):
            raise FileExistsError(f"Output already exists at {args.out}")
        print(json.dumps(args.run(args), indent=2, allow_nan=False))
    except (ValueError, OSError, MemoryError, RuntimeError) as exc:
        print(f"seed-surface failed. {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
