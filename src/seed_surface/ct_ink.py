"""Localize ink from a single native CT cube with frozen m7 and a frozen ink reader."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from . import reader
from .ink_tiles import BLENDS, Grid, bounds, write_predictions
from .volume import GIB

GRID = Grid()
GRIDS = {GRID.side: GRID, 256: Grid(side=256, stride=192, border=16)}
M7_SHA = "17465b77591b794638e671f1a9f79c4cf1e79821f302e6fc235e3725e5da7d7e"
MODEL_IDS = {"v4": "local-sheets-m7-reader4-v1", "studio": "local-sheets-m7-studio-v2"}
STUDIO_NAME = "studio-softloss-20261023-ema.safetensors"
STUDIO_SHA = "96b326286e38de99047f7cab36170c53749a18d5f43e5fde0c7c20f2980b0e90"
STUDIO_ARCH_SHA = "efbb390b6208c480fa8e8681137690b7df897c3e406956b9e804fa66645316d7"


def check_pitch(um, *, side=GRID.side):
    if side not in GRIDS or um is None or not math.isfinite(um) or not 0 < side * um <= 2500:
        raise ValueError("Specify --pixel-um for native CT. The input cube must fit within 2.5 mm")


def validated_cube(ct, *, side=GRID.side):
    if side not in GRIDS or ct.shape != (side,) * 3 or ct.dtype != np.uint8:
        raise ValueError(f"Expected native {side} x {side} x {side} uint8 CT, in ZYX order")
    return ct


def verified_weights(folder, kind="v4"):
    folder = Path(folder)
    with (folder / "checkpoint_best.pth").open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != M7_SHA:
            raise ValueError(f"Unexpected m7 digest. Expected {M7_SHA}")
    if kind == "v4":
        reader.weights(folder, ("v4",))
        return {"reader_v4": reader.WEIGHTS["v4"], "m7": M7_SHA}
    if kind != "studio":
        raise ValueError("Unknown reader")
    for key, expected in [(STUDIO_NAME, STUDIO_SHA), ("studio_model.py", STUDIO_ARCH_SHA)]:
        with (folder / key).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected {key} digest. Expected {expected}")
    return {"studio": STUDIO_SHA, "architecture": STUDIO_ARCH_SHA, "m7": M7_SHA}


def _surface_net(folder, device):
    """Build the exact architecture in the 3d_fullres plan at cd83ccf7."""
    import torch
    from torch import nn

    try:
        from dynamic_network_architectures.architectures.unet import ResidualEncoderUNet
    except ImportError as exc:
        raise RuntimeError("Install dynamic-network-architectures==0.4.4 for m7 inference") from exc
    model = ResidualEncoderUNet(
        input_channels=1,
        num_classes=2,
        deep_supervision=True,
        n_stages=6,
        features_per_stage=[32, 64, 128, 256, 320, 320],
        conv_op=nn.Conv3d,
        kernel_sizes=[[3, 3, 3]] * 6,
        strides=[[1, 1, 1]] + [[2, 2, 2]] * 5,
        n_blocks_per_stage=[1, 3, 4, 6, 6, 6],
        n_conv_per_stage_decoder=[1] * 5,
        conv_bias=True,
        norm_op=nn.InstanceNorm3d,
        norm_op_kwargs={"eps": 1e-5, "affine": True},
        dropout_op=None,
        dropout_op_kwargs=None,
        nonlin=nn.LeakyReLU,
        nonlin_kwargs={"inplace": True},
    )
    # The verified nnU-Net file also contains NumPy scalar training statistics.
    scalar = np._core.multiarray.scalar if hasattr(np, "_core") else np.core.multiarray.scalar
    allow = [np.dtype, scalar, np.dtypes.Float64DType, np.dtypes.Float32DType, np.dtypes.Int64DType]
    with torch.serialization.safe_globals(allow):
        state = torch.load(
            Path(folder) / "checkpoint_best.pth", map_location="cpu", weights_only=True
        )
    model.load_state_dict(state["network_weights"], strict=True)
    model.decoder.deep_supervision = False
    model.eval()
    if device == "cuda":
        return model.to(device=device, dtype=torch.half, memory_format=torch.channels_last_3d)
    return model


def _read(net, stacks, device):
    import torch

    probs = []
    for a in stacks.split(8):
        tile = a.cpu().numpy()
        lut = reader.tables(tile)
        norm = lut[np.arange(len(tile))[:, None, None, None], tile]
        q = torch.from_numpy(norm[:, None]).to(device)
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            raw = net(q)
        probs.append(raw[:, 0].float().sigmoid().cpu().numpy())
    return np.concatenate(probs)


def _studio(folder, device):
    """Load the pinned upstream model definition and EMA weights."""
    import torch

    try:
        from safetensors.torch import load_file
    except ImportError as exc:
        raise RuntimeError("Install safetensors for Studio") from exc
    # Check the actual bytes imported. Avoid accidentally picking up an
    # unrelated 'model' module or a stale bytecode file from a prior run.
    src = Path(folder) / "studio_model.py"
    code = src.read_bytes()
    if hashlib.sha256(code).hexdigest() != STUDIO_ARCH_SHA:
        raise ValueError("Unexpected Studio architecture digest")
    spec = importlib.util.spec_from_file_location("studio_model", src)
    mod = importlib.util.module_from_spec(spec)
    exec(compile(code, str(src), "exec"), mod.__dict__)  # noqa: S102 - SHA-256 checked above
    net = mod.DeepResidualUNet(deeper=False)
    net.load_state_dict(load_file(Path(folder) / STUDIO_NAME, device="cpu"), strict=True)
    return net.eval().to(device=device, memory_format=torch.channels_last_3d)


def _read_studio(net, stacks, device, *, fp16=False):
    import torch

    outputs = []
    for tile in stacks[:, :16].split(5 if fp16 else 3):
        x = tile[:, None].float().clamp_(0, 200).div_(255)
        x = x.to(
            dtype=torch.float16 if fp16 else torch.float32, memory_format=torch.channels_last_3d
        )
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda" and not fp16):
            raw = net(x)
        outputs.append(raw[:, 0].float().sigmoid())
    return torch.cat(outputs).cpu().numpy()


def _infer(ct, surface, ink, device, kind, *, studio_fp16=False, extra_rays=False):
    import torch

    from . import ct_geometry as geo

    q = torch.as_tensor(ct, device=device, dtype=torch.float32)[None, None]
    # m7 dataset intensity statistics, fixed across volumes.
    q = (q.clamp_(0, 212) - 87.54424285888672) / 47.74376678466797
    if device == "cuda":
        q = q.half().contiguous(memory_format=torch.channels_last_3d)
    r = surface(q)
    p = (r[0, 1].float() - r[0, 0].float()).sigmoid().cpu().numpy()
    if not np.isfinite(p).all():
        raise RuntimeError("Nonfinite surface prediction")
    p = np.uint8(p * 255 + 0.5).astype(np.float32) / 255
    if np.count_nonzero(p > 0.6) < 100:
        return np.zeros_like(ct)
    planes = geo.heights(ct, p, device, extra_rays=extra_rays)
    if planes is None:
        return np.zeros_like(ct)
    basis, h, confidence = planes
    pts, n, conf, depth = geo.geometry(
        basis, h, confidence, device, len(ct), weighted=kind == "studio"
    )
    stacks = geo.sample_ct(ct, pts, n)
    if kind == "studio":
        prob = _read_studio(ink, stacks, device, fp16=studio_fp16)
    else:
        prob = _read(ink, stacks, device)
    if not np.isfinite(prob).all():
        raise RuntimeError("Nonfinite ink prediction")
    out = geo.project(basis, depth.cpu().numpy(), prob, conf.cpu().numpy(), p)
    return np.uint8(out * 255 + 0.5)


def _settings(side, kind, device, studio_fp16):
    if side not in GRIDS:
        raise ValueError("Expected a 192 or 256 voxel cube")
    if studio_fp16 and (kind != "studio" or device != "cuda"):
        raise ValueError("--studio-fp16 requires --reader studio and --device cuda")
    return GRIDS[side]


def load_model(
    folder, device="cuda", kind="v4", *, side=GRID.side, studio_fp16=False, extra_rays=False
):
    """Construct the single-input predictor. No ROI or volume handle is captured."""
    _settings(side, kind, device, studio_fp16)
    torch = reader._torch()
    if device not in ("cpu", "cuda"):
        raise ValueError("Device must be cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use --device cpu for small tests")
    verified_weights(folder, kind)
    if kind == "studio":
        ink = _studio(folder, device)
        if studio_fp16:
            ink.half()
    else:
        (ink,) = reader.load_readers(folder, device, versions=("v4",))
    surface = _surface_net(folder, device)

    @torch.inference_mode()
    def predict(ct):
        return _infer(
            validated_cube(ct, side=side),
            surface,
            ink,
            device,
            kind,
            studio_fp16=studio_fp16,
            extra_rays=extra_rays,
        )

    return predict


def add_ink_parser(sub, source_args):
    p = sub.add_parser("ink-volume", help="predict native 3D ink from independent CT cubes")
    source_args(p, "ct")
    roi = p.add_mutually_exclusive_group()
    roi.add_argument(
        "--z-range", type=int, nargs=2, metavar=("Z0", "Z1"), help="half-open native z range"
    )
    roi.add_argument(
        "--box",
        type=int,
        nargs=6,
        metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"),
        help="small test in native coordinates",
    )
    p.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="directory produced by the pinned weight downloader",
    )
    p.add_argument(
        "--reader", choices=sorted(MODEL_IDS), default="v4", help="fixed model for all volumes"
    )
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument(
        "--cube-size",
        type=int,
        choices=sorted(GRIDS),
        default=GRID.side,
        help="native edge length",
    )
    p.add_argument(
        "--stride",
        type=int,
        help="cube spacing in voxels, default edge length minus 64. Use 128 with 256 for dense overlap",
    )
    p.add_argument(
        "--blend",
        choices=BLENDS,
        default="mean",
        help="tent-weighted mean or experimental normalization by nonzero weight (floor 0.05)",
    )
    p.add_argument(
        "--extra-rays",
        action="store_true",
        help="search four more crop-local rays for sheets missed at the center",
    )
    p.add_argument(
        "--studio-fp16",
        action="store_true",
        help="use FP16 Studio weights on CUDA and read five local sheets per batch",
    )
    p.add_argument(
        "--strip-width", type=int, default=8, help="lateral tile count per strip, controls peak RAM"
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="verify output receipts and recompute damaged or missing chunks",
    )
    p.add_argument(
        "--plan",
        action="store_true",
        help="report coverage and storage estimates without loading weights or CT pixels",
    )
    p.set_defaults(run=run)


def run(args):
    from .cli import datasets, open_store

    um = datasets()[args.scroll]["pixel_um"] if args.scroll else args.pixel_um
    if args.scroll and args.pixel_um is not None and args.pixel_um != um:
        raise ValueError("Cannot override native pitch on a listed volume")
    grid = _settings(args.cube_size, args.reader, args.device, args.studio_fp16)
    if args.stride is not None:
        grid = Grid(grid.side, args.stride, grid.border)
    check_pitch(um, side=grid.side)
    src = open_store(args, "ct")
    box = None
    if args.z_range:
        z0, z1 = args.z_range
        box = ((0, 0, z0), (*src.shape[:0:-1], z1))
    if args.box:
        box = (args.box[:3], args.box[3:])
    box = bounds(src.shape, box)
    t = grid.stride
    count = math.prod((b + t - 1) // t - a // t for a, b in zip(*box))
    output = {
        "shape_zyx": src.shape,
        "box_xyz": box,
        "pixel_um": um,
        "side_um": um * grid.side,
        "side_voxels": grid.side,
        "stride_voxels": t,
        "blend": args.blend,
        "extra_rays": args.extra_rays,
        "tiles": count,
        "uncompressed_GiB": round(count * t**3 / GIB, 4),
    }
    if not 1 <= args.strip_width <= 32:
        raise ValueError("Use --strip-width between 1 and 32")
    if args.plan:
        return output
    if src.max_bytes < grid.side**3:
        raise ValueError("Input crop budget too small")
    fingerprint = src.location if src.remote else str(Path(src.location).resolve())
    identity = {
        "source": fingerprint,
        "pixel_um": um,
        "model": MODEL_IDS[args.reader],
        "weights": verified_weights(args.weights, args.reader),
        "device": args.device,
    }
    if args.studio_fp16:
        identity["studio_fp16"] = True
    if args.extra_rays:
        identity["extra_rays"] = True
    start = last = time.monotonic()

    def progress(stats):
        nonlocal last
        if time.monotonic() - last >= 30:
            last = time.monotonic()
            print(
                json.dumps(dict(stats, elapsed_s=round(last - start, 1))),
                file=sys.stderr,
                flush=True,
            )

    predictor = None

    def predict(ct):
        nonlocal predictor
        if predictor is None:
            predictor = load_model(
                args.weights,
                device=args.device,
                kind=args.reader,
                side=grid.side,
                studio_fp16=args.studio_fp16,
                extra_rays=args.extra_rays,
            )
        return predictor(ct)

    output.update(
        write_predictions(
            src,
            args.out,
            predict,
            identity=identity,
            box=box,
            grid=grid,
            blend=args.blend,
            reserve=int(args.reserve_gib * GIB),
            width=args.strip_width,
            progress=progress,
        )
    )
    output.update(
        seconds=round(time.monotonic() - start, 2),
        fetched=src.bytes_fetched,
        cache_hits=src.cache_hits,
    )
    return output
