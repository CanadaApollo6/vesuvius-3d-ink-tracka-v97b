"""Predict a native 3D ink layer from CT with compact m7 and a fixed ink reader."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

from . import ct_ink, four_ink, twin_support
from .cli import datasets, open_store, source_args
from .ink_tiles import BLENDS, Grid, bounds, crop_counts, write_predictions
from .volume import GIB

GRID = ct_ink.GRIDS[256]
STRIDES = (GRID.stride, 128)
MODEL = "compact-m7-studio-fp16-rays-1"
PROJECTIONS = ("standard", *twin_support.MODES[1:])


def model_id(kind, projection):
    if projection not in PROJECTIONS or (projection != "standard" and kind != "twin"):
        raise ValueError("Alternative projections require --reader twin")
    base = MODEL if kind == "studio" else four_ink.ids(kind)
    return base if projection == "standard" else base + "-" + projection


def predictor(folder, kind, projection, *, resident=True, triton=False):
    model_id(kind, projection)
    if triton:
        if kind != "twin" or projection != "both":
            raise ValueError("Triton supports only the fixed twin/both projection")
        return twin_support.load_model(folder, projection, resident=resident, triton=True)
    if kind == "studio":
        return load_model(folder, resident=resident)
    if projection != "standard":
        return twin_support.load_model(folder, projection, resident=resident)
    return four_ink.load_model(folder, kind, resident=resident)


def load_model(folder, *, resident=True):
    """Load once. Only the CT cube is supplied at prediction time."""
    torch = ct_ink.reader._torch()
    if not torch.cuda.is_available():
        raise RuntimeError("The compact runner requires CUDA")
    from . import _m7_slabs

    folder = Path(folder)
    ct_ink.verified_weights(folder, "studio")
    detector = ct_ink._studio(folder, "cpu").half().to(device="cuda", memory_format=torch.channels_last_3d)
    network = ct_ink._surface_net(folder, "cuda")

    def surface(x):
        return _m7_slabs.forward(network, x, resident=resident)

    def ink(x):
        # Studio uses GroupNorm within each example. No sheet needs another sheet.
        return torch.cat([detector(one) for one in x.split(1)])

    @torch.inference_mode()
    def predict(ct):
        ct_ink.validated_cube(ct, side=GRID.side)
        return ct_ink._infer(ct, surface, ink, "cuda", "studio", studio_fp16=True, extra_rays=True)

    return predict


def run(args, *, triton=False, stride=GRID.stride):
    if type(stride) is not int or stride not in STRIDES:
        raise ValueError("Choose a stride of 192 or 128 voxels")
    grid = Grid(GRID.side, stride, GRID.border)
    model_name = model_id(args.reader, args.projection)
    if triton and (args.reader, args.projection) != ("twin", "both"):
        raise ValueError("Triton supports only the fixed twin/both projection")
    if not 1 <= args.strip_width <= 32:
        raise ValueError("Choose a strip width between 1 and 32")
    reuse = getattr(args, "reuse_mib", 0)
    if type(reuse) is not int or reuse < 0:
        raise ValueError("Choose a nonnegative prediction cache size in MiB")
    if args.scroll:
        um = datasets()[args.scroll]["pixel_um"]
        if args.pixel_um is not None and args.pixel_um != um:
            raise ValueError("Cannot override native pitch on a listed volume")
    else:
        um = args.pixel_um
    ct_ink.check_pitch(um, side=GRID.side)
    if not args.plan:
        if not args.weights:
            raise ValueError("Supply --weights or request a plan")
        if args.out.is_symlink() or (args.out.exists() and not args.resume):
            raise FileExistsError(f"Choose a new output or use --resume for a matching run at {args.out}")
        if args.resume and not (args.out / ".zattrs").is_file():
            raise ValueError("No existing prediction to resume")

    source = open_store(args, "ct")
    roi = None
    if args.z_range:
        a, b = args.z_range
        roi = ((0, 0, a), (*source.shape[:0:-1], b))
    if args.box:
        roi = (args.box[:3], args.box[3:])
    box = bounds(source.shape, roi)
    t = grid.stride
    count = math.prod((b + t - 1) // t - a // t for a, b in zip(*box, strict=True))
    studio = args.reader == "studio"
    result = {
        "box_xyz": box, "shape_zyx": source.shape, "pixel_um": um,
        "side_um": GRID.side * um, "side_voxels": GRID.side, "tiles": count,
        "stride_voxels": t, "decoded_output_bytes": count * t**3,
        "host_skip": args.host_skip, "model": model_name, "blend": args.blend,
    }
    if triton:
        result["projection_backend"] = "triton-1"
    if hasattr(args, "reuse_mib"):
        unique, separate = crop_counts(box, t, args.strip_width)
        result.update(unique_crops=unique, strip_crops=separate, reuse_limit_bytes=reuse << 20)
    if args.plan:
        return result
    if source.max_bytes < GRID.side**3:
        raise ValueError("Input budget is smaller than one CT cube")
    identity = {
        "source": source.location if source.remote else str(Path(source.location).resolve()),
        "pixel_um": um, "model": model_name, "host_skip": args.host_skip,
        "weights": (ct_ink.verified_weights(args.weights, "studio") if studio
                    else four_ink.verify(args.weights, args.reader)),
    }
    if triton:
        identity["projection_backend"] = result["projection_backend"]
    model = None
    start = last = time.monotonic()

    def predict(ct):
        nonlocal model
        if model is None:
            model = predictor(args.weights, args.reader, args.projection,
                              resident=not args.host_skip, triton=triton)
        return model(ct)

    def progress(stats):
        nonlocal last
        now = time.monotonic()
        if now - last >= 30:
            print(json.dumps(dict(stats, elapsed_s=round(now - start, 1))), file=sys.stderr, flush=True)
            last = now

    result.update(write_predictions(
        source, args.out, predict, identity=identity, box=box, grid=grid, blend=args.blend,
        reserve=int(args.reserve_gib * GIB), width=args.strip_width, progress=progress,
        reuse_bytes=reuse << 20,
    ))
    result.update(seconds=round(time.monotonic() - start, 3), missing_reads=source.missing)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source_args(parser, "ct")
    box = parser.add_mutually_exclusive_group()
    box.add_argument("--box", type=int, nargs=6, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"))
    box.add_argument("--z-range", type=int, nargs=2, metavar=("Z0", "Z1"), help="half-open range")
    parser.add_argument("--weights", type=Path, help="directory containing the pinned checkpoints")
    parser.add_argument("--reader", choices=("studio", *four_ink.KINDS), default="studio")
    parser.add_argument(
        "--projection", choices=PROJECTIONS, default="standard",
        help="With twin, cap the confidence penalty, rescale the ink scores, or apply both",
    )
    parser.add_argument(
        "--blend", choices=BLENDS, default="mean",
        help="Average all overlapping cubes or only positive predictions (weight floor 0.05)",
    )
    parser.add_argument("--plan", action="store_true", help="check metadata and estimate output size")
    parser.add_argument("--resume", action="store_true", help="verify and continue a matching output")
    parser.add_argument("--strip-width", type=int, default=4, help="lateral tile count held in RAM")
    parser.add_argument("--host-skip", action="store_true", help="keep long skip tensors on the CPU")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(run(args), indent=2, allow_nan=False))
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
