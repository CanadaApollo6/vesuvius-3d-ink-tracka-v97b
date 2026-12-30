"""One click on a winding field produces a flattened, multi-turn tifxyz surface."""

from __future__ import annotations

import math
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from . import _metric
from ._strip import continue_sheet, correct
from .field import STEP, WindingField, field_archive, version_one
from .tracer import Surface, _seed_component, threads, valid_cells
from .volume import GIB

PITCH = 4
BIN = 16


def calibrate_offsets(field: WindingField, samples_zyx):
    """Estimate smooth phase offsets in 16-voxel bins from subpixel ridge samples.

    Averaging on the circle handles the discontinuity between -0.5 and +0.5.
    Empty neighborhoods revert to the global circular mean.
    """
    q = np.asarray(samples_zyx)
    if q.ndim != 2 or q.shape[1] != 3 or not len(q):
        raise ValueError("Expected nonempty ZYX ridge samples")
    r = field.sample(q[:, ::-1]) - field.axis.phase(q[:, ::-1])
    phase = np.exp(2j * np.pi * r)
    target = np.angle(phase.mean()) / (2 * np.pi)
    phase *= np.exp(-2j * np.pi * target)
    shape = (np.array(field.turns.shape) + 1) // 2
    bins = np.floor((q - field.origin + 2) / BIN).astype(int)
    ix = np.ravel_multi_index(bins.T, shape)

    def smooth(weights):
        sums = np.bincount(ix, weights=weights, minlength=np.prod(shape))
        return ndi.gaussian_filter(sums.reshape(shape).astype(float), 48 / BIN, mode="constant")

    count = smooth(None)
    angle = np.arctan2(smooth(phase.imag), smooth(phase.real) + 0.22 * (count + 0.05))
    residual = ndi.gaussian_filter(angle / (2 * np.pi), 0.45 * 48 / BIN, mode="nearest")
    return (target + 0.7 * residual).astype("f")


def _flatten(data, error, column, field, workers):
    valid = (abs(error) < 0.07) & (data >= field.box[:3]).all(-1) & (data < field.box[3:]).all(-1)
    xyz = data.astype("f")
    # A contour can end at one side of the box. The clicked column need
    # not be the middle of the returned mesh.
    anchor = (len(xyz) // 2, column)
    cells = _metric.clean(xyz, PITCH, anchor=anchor) & valid_cells(valid)
    cells = ndi.binary_opening(np.pad(cells, 2, mode="edge"), iterations=2)[2:-2, 2:-2]
    cells = _metric.incident_component(cells, anchor)
    uv = _metric.uv_fit(xyz, PITCH, cells, workers, iters=30, lam=0.0001, anchor=anchor)
    return _metric.remap(xyz, uv, cells)


@dataclass(frozen=True)
class _Spacing:
    step: int
    pixel_um: float


@dataclass(frozen=True)
class StripSource:
    """A reusable field with a phase grid and the original binary recto mask."""

    field: WindingField
    offsets: np.ndarray
    packed: np.ndarray
    native_ct: str | None = None

    def __post_init__(self):
        shape = np.array(self.field.turns.shape)
        if (
            self.offsets.shape != tuple((shape + 1) // 2)
            or self.offsets.dtype != np.float32
            or not np.isfinite(self.offsets).all()
        ):
            raise ValueError("Expected finite float32 phase offsets matching the field")
        if self.packed.shape != tuple(shape * [STEP, STEP, 1]) or self.packed.dtype != np.uint8:
            raise ValueError("Expected a bit-packed uint8 recto mask matching the field")

    def save(self, file):
        binding = {} if self.native_ct is None else {"native_ct": self.native_ct}
        self.field._save(
            file, strip_version=1, offsets=self.offsets, recto_bits=self.packed, **binding
        )

    @classmethod
    def load(cls, file):
        with field_archive(file) as data:
            field = WindingField.from_archive(data)
            if "strip_version" not in data or not version_one(data["strip_version"]):
                raise ValueError("Build the field with --for-strips to include the recto mask")
            if "offsets" not in data.files or "recto_bits" not in data.files:
                raise ValueError("Incomplete strip data")
            native = None
            if "native_ct" in data.files:
                tag = data["native_ct"]
                if tag.shape != () or tag.dtype.kind != "U" or not tag.item():
                    raise ValueError("Invalid native CT binding")
                native = tag.item()
            return cls(field, data["offsets"], data["recto_bits"], native)

    def native_scan(self):
        """Return the catalog ID and voxel size if a level-zero binding was recorded."""
        if self.native_ct is None:
            return None
        from .cli import datasets

        for name, row in datasets().items():
            if self.native_ct == row["ct"].removesuffix("/0"):
                return name, row["pixel_um"]
        raise ValueError("Unrecognized native CT binding")

    def calibrated(self):
        # Field samples start two voxels into the box. A 16-voxel bin's
        # nominal center is at eight, hence the -6/16 intercept.
        delta = ndi.affine_transform(
            self.offsets,
            np.eye(3) * (STEP / BIN),
            2 / BIN - 0.5,
            output_shape=self.field.turns.shape,
            order=1,
            mode="nearest",
        )
        return WindingField(self.field.turns - delta, self.field.box, self.field.axis)

    def trace(
        self,
        seed,
        *,
        pixel_um,
        half_width=16000,
        half_height=160,
        coordinate_scale=1,
        refine=True,
        phase="seed",
        workers=4,
    ):
        """Use XYZ, lengths and voxel size in fit coordinates. Scale only the export."""
        start = time.monotonic()
        seed = np.asarray(seed, float)
        if seed.shape != (3,):
            raise ValueError("Expected one XYZ click")
        self.field.sample(seed)
        if not math.isfinite(pixel_um) or not 0 < pixel_um < 1000:
            raise ValueError("Expected a positive fit voxel size in micrometers")
        if type(coordinate_scale) is not int or coordinate_scale not in (1, 2, 4, 8):
            raise ValueError("Expected coordinate scale 1, 2, 4 or 8")
        scan = self.native_scan()
        if scan and (coordinate_scale != 1 or not math.isclose(pixel_um, scan[1], rel_tol=1e-6)):
            raise ValueError(f"Native {scan[0]} requires scale 1 and {scan[1]} µm voxels")
        if type(workers) is not int or not 1 <= workers <= 64:
            raise ValueError("Use 1 to 64 workers")
        if any(type(n) is not int or n < 16 or n % PITCH for n in (half_width, half_height)):
            raise ValueError("Half extents must be multiples of four at least 16 fit voxels long")
        if (2 * (half_width // PITCH) + 1) * (2 * (half_height // PITCH) + 1) > 5_000_000:
            raise MemoryError("Strip exceeds 5 million vertices")
        if phase not in ("seed", "global"):
            raise ValueError("Phase must be seed or global")
        calibrated = self.calibrated()
        shift = 0.0
        if phase == "seed":
            # Pick the level through the click. A global estimate near half
            # a turn can otherwise choose the neighboring winding.
            offset = float(calibrated.sample(seed) - calibrated.axis.phase(seed))
            shift = offset - round(offset)
            calibrated = WindingField(
                calibrated.turns - np.float32(shift), calibrated.box, calibrated.axis
            )
        with threads(workers):
            data, column, error = continue_sheet(calibrated, seed, half_width, half_height, PITCH)
            if refine:
                data = correct(self.field, self.packed, data.astype("f"), workers, column)
            grid = _flatten(data, error, column, self.field, workers)
        valid = (grid >= 0).all(-1) & (grid > 0).any(-1)
        # The continuous patch already touches the seed. Rasterizing a curved
        # boundary can leave its pinned vertex one pixel beyond the last quad.
        anchor = (len(grid) // 2, column)
        valid = _seed_component(valid, anchor, allow_adjacent=valid[anchor])
        grid[~valid] = -1
        nearest = np.where(valid, np.linalg.norm(grid - seed, axis=-1), np.inf)
        if np.min(nearest) > 16:
            raise ValueError("Lost the seed while flattening")
        grid[valid] *= coordinate_scale
        return Surface(
            grid,
            _Spacing(PITCH * coordinate_scale, pixel_um / coordinate_scale),
            tuple(seed * coordinate_scale),
            {
                "method": "winding-strip-v2",
                **({"scroll": scan[0]} if scan else {}),
                "orientation": "column cross row follows increasing winding radius",
                "box_fit_xyz": self.field.box,
                "sense": self.field.axis.sense,
                "refined": refine,
                "phase": phase,
                "phase_shift": shift,
                "half_width_fit": half_width,
                "half_height_fit": half_height,
                "coordinate_scale": coordinate_scale,
                "nearest_seed_fit": float(np.min(nearest)),
                "trace_s": time.monotonic() - start,
            },
        )


def add_strip_parser(sub):
    p = sub.add_parser("strip", help="trace a multi-turn tifxyz surface from a field and one click")
    p.add_argument("--field", type=Path, required=True, help="output of field --for-strips")
    origin = p.add_mutually_exclusive_group(required=True)
    origin.add_argument(
        "--seed", type=float, nargs=3, metavar=("X", "Y", "Z"), help="XYZ in fit voxels"
    )
    origin.add_argument("--ranking", type=Path, help="rankings.json with native XYZ points")
    p.add_argument("--scroll", help="expected scan ID for a ranked point, e.g. PHerc0211")
    p.add_argument(
        "--method", choices=["combined", "pen", "hot", "row", "rid"], help="default combined"
    )
    p.add_argument("--rank", type=int, help="one-based position in the ranking, default 1")
    p.add_argument(
        "--half-width", type=int, default=16000, help="fit voxels along the sheet each way"
    )
    p.add_argument(
        "--half-height", type=int, default=160, help="fit voxels across the sheet each way"
    )
    p.add_argument("--pixel-um", type=float, help="size of one fit voxel, required for --seed")
    p.add_argument(
        "--coordinate-scale",
        choices=[1, 2, 4, 8],
        type=int,
        default=1,
        help="number of export voxels in one fit voxel",
    )
    p.add_argument(
        "--phase",
        choices=("global", "seed"),
        default="seed",
        help="use the field calibration alone or anchor it at the supplied click",
    )
    p.add_argument("--no-refine", action="store_true", help="skip the in-surface phase adjustment")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--reserve-gib", type=float, default=8)
    p.add_argument("--out", type=Path, required=True, help="new tifxyz directory")
    p.set_defaults(run=run)


def run(args):
    record = None
    seed, pixel_um = args.seed, args.pixel_um
    if args.ranking is not None:
        from .rank import nomination

        xyz, native_um, _, record = nomination(
            args.ranking,
            args.method or "combined",
            args.rank if args.rank is not None else 1,
            args.scroll,
        )
        if record["scroll"] and not args.scroll:
            raise ValueError("Provide the field's --scroll to check against the ranking")
        scale = args.coordinate_scale
        if pixel_um is not None and not math.isclose(pixel_um, native_um * scale, rel_tol=1e-6):
            raise ValueError("Fit voxel size does not match ranking and coordinate scale")
        seed, pixel_um = np.asarray(xyz) / scale, native_um * scale
    elif args.scroll or args.method or args.rank is not None:
        raise ValueError("--scroll, --method and --rank require --ranking")
    elif pixel_um is None:
        raise ValueError("Provide --pixel-um with --seed")
    if not math.isfinite(args.reserve_gib) or args.reserve_gib < 0:
        raise ValueError("Invalid disk reserve")
    if os.path.lexists(args.out):
        raise FileExistsError(args.out)
    root = next(path for path in args.out.parents if path.exists())
    if shutil.disk_usage(root).free < args.reserve_gib * GIB:
        raise OSError("Writing the mesh would exceed the disk reserve")
    source = StripSource.load(args.field)
    scan = source.native_scan()
    if scan and args.scroll and args.scroll.removeprefix("PHerc") != scan[0].removeprefix("PHerc"):
        raise ValueError(f"Expected a ranking for the native {scan[0]} field")
    surface = source.trace(
        seed,
        pixel_um=pixel_um,
        coordinate_scale=args.coordinate_scale,
        half_width=args.half_width,
        half_height=args.half_height,
        refine=not args.no_refine,
        phase=args.phase,
        workers=args.workers,
    )
    if record is not None:
        surface.details["nomination"] = record
    if shutil.disk_usage(root).free < args.reserve_gib * GIB + surface.xyz.nbytes + (1 << 20):
        raise OSError("Writing the mesh would exceed the disk reserve")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    surface.save(args.out)
    return surface.metadata(args.out.name)
