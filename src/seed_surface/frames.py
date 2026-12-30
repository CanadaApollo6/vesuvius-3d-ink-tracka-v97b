"""Transfer a tifxyz grid between two CT scans using measured local motion."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import material
from ._frames import FrameField
from .register import _map_surface, _space
from .volume import catalog

LOCKS = {
    "PHerc1451": "dc83df3cb50fa626a617a96e73b45056b3f9137c3dd3d1a14e338bac7b992dc6",
    "PHerc0139-part2": "36cd481c1dce764727a12200342acd7d046a9648015ba7976562c48106c6a600",
}


def load(name, fit):
    """The lock fixes both the measured frames and the original control table."""
    pair, base, support = material.load(name, fit)
    fit = Path(fit)
    with (fit / "locked.json").open("rb") as f:
        material._checked(f, LOCKS[name])
        doc = json.load(f)
    if doc["key"] != name or doc["support"] != support:
        raise ValueError("Frame data do not match the supplied base map")
    with (fit / "frames.npz").open("rb") as f:
        material._checked(f, doc["files"]["frames.npz"])
        with np.load(f, allow_pickle=False) as weights:
            field = FrameField(base, **weights)
    return pair, field, LOCKS[name]


class Inverse:
    """Find a local preimage and probe for a competing branch near a fracture.

    The forward map is piecewise smooth. Invert its affine part exactly and
    iterate the residual. Start from the nearest moving landmark's displacement
    and the most different displacement among its nearby alternatives. This
    catches some overlaps but cannot prove that the preimage is unique.
    """

    def __init__(self, field):
        self.field = field
        base = field.base
        self.linear = np.linalg.inv(base.matrix[:, :3])
        self.translation = base.matrix[:, 3]
        self.sites = cKDTree(base._base(base.x) + field.residual)
        self.rejected = 0

    def _solve(self, y, offset):
        x = (y - self.translation - offset) @ self.linear.T
        accepted = np.zeros(len(y), bool)
        for _ in range(10):
            todo = np.flatnonzero(~accepted)
            if not len(todo):
                break
            delta = y[todo] - self.field.apply(x[todo])
            good = np.linalg.norm(delta, axis=1) <= 0.01
            accepted[todo[good]] = True
            x[todo[~good]] += delta[~good] @ self.linear.T
        return x, accepted

    def apply(self, points):
        """Native fine XYZ to native coarse XYZ. Return (-1,-1,-1) for ambiguity."""
        y = np.asarray(points, float)
        if y.ndim != 2 or y.shape[1] != 3 or not np.isfinite(y).all():
            raise ValueError("Expected finite XYZ points")
        _, ids = self.sites.query(y, k=min(24, self.sites.n))
        offsets = self.field.residual[ids]
        first = offsets[:, 0]
        change = np.linalg.norm((offsets - first[:, None]) @ self.linear.T, axis=2)
        second = np.argmax(change, axis=1)
        x, ok = self._solve(y, first)
        ix = np.flatnonzero(ok & (np.max(change, axis=1) > 0.1))
        if len(ix):
            other, converged = self._solve(y[ix], offsets[ix, second[ix]])
            ok[ix] &= converged & (np.linalg.norm(x[ix] - other, axis=1) <= 0.05)
        self.rejected += int((~ok).sum())
        x[~ok] = -1
        return x


def _check_source(source, src):
    """Allow unbound legacy grids but refuse explicit conflicts with the native CT."""
    path = Path(source)
    info = json.loads((path / "meta.json").read_text())
    if (
        not isinstance(info, dict)
        or "scale" not in info
        or info.get("format", "tifxyz") != "tifxyz"
        or not isinstance(info.get("seed_surface", {}), dict)
    ):
        raise ValueError("Invalid mesh metadata")
    if (path / "mask.tif").exists():
        raise ValueError("Apply the separate validity mask before transfer")
    url = src.url.rstrip("/")
    scroll = url.split("/")[-3]
    meta = info.get("seed_surface", {})
    if any(d.get("scroll", scroll) != scroll for d in (meta, info)):
        raise ValueError(f"Expected a surface from {scroll}")
    # VC3D can name a native frame by its URL-dependent FNV-1a alias.
    urls = (url, url.replace(".s3.us-east-1.", ".s3."))
    names = {src.id, src.filename, *urls}
    aliases = {src.id}
    for href in urls:
        value = 14695981039346656037
        for byte in href.encode():
            value = ((value ^ byte) * 1099511628211) % (1 << 64)
        aliases.add(f"{src.filename}-{value:016x}")
    declared = meta.get("to_volume", meta.get("source_volume", src.id))
    for name in (declared, info.get("source_volume", src.id)):
        if str(name).rstrip("/") not in names | aliases:
            raise ValueError(f"Expected a surface from volume {src.id}, got {name}")
    if "target_volume" in info:
        # Some public grids identify their native L0 surface prediction.
        m7 = catalog().get(scroll, {}).get("m7", "").strip("/")
        filename = m7.rsplit("/", 1)[-1]
        targets = names | aliases
        if filename.startswith(src.id + "-") and "-L0-" in filename:
            targets.add(filename)
            targets.update(href.rsplit(f"/{scroll}/", 1)[0] + "/" + m7 for href in urls)
        if str(info["target_volume"]).rstrip("/") not in targets:
            raise ValueError(f"Expected a target on volume {src.id}")
    for key in ("coordinates", "coordinate_binding"):
        if key in info:
            binding = info[key]
            if (
                not isinstance(binding, dict)
                or str(binding.get("volume_uuid")) not in aliases
                or isinstance(binding.get("scale_factor"), bool)
                or binding.get("scale_factor") != 1
            ):
                raise ValueError(f"Expected native coordinates of volume {src.id}")
    pitch = info.get("voxelsize", src.um)
    if type(pitch) not in (float, int) or not math.isclose(pitch, src.um, rel_tol=1e-5):
        raise ValueError(f"Expected {src.um} µm voxels")


def transfer(name, fit, source, *, back=False, max_gap=320.0):
    """Keep UV indices, the physical sampling distance and only supported quads."""
    if not math.isfinite(max_gap) or max_gap <= 0:
        raise ValueError("Need a positive maximum gap in coarse voxels")
    pair, field, sha = load(name, fit)
    _check_source(source, pair.moving if back else pair.fixed)
    transform = Inverse(field) if back else field
    linear = transform.linear if back else field.base.matrix[:, :3]

    def guard(x, y, step):
        audit = material._cut_jumps(x, y, step, linear)
        audit["method"] = "motion-frames"
        if back:
            audit["inverse_rejected"] = transform.rejected
        return audit

    return _map_surface(
        pair,
        source,
        transform,
        field.base.x,
        sha,
        back=back,
        max_gap=max_gap,
        exact_scale=True,
        guard=guard,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", choices=sorted(LOCKS))
    parser.add_argument(
        "fit", type=Path, help="Directory containing the locked frame and base maps"
    )
    parser.add_argument("source", type=Path, help="Native tifxyz directory")
    parser.add_argument("--back", action="store_true", help="Transfer from fine to coarse")
    parser.add_argument(
        "--max-gap", type=float, default=320, help="Support radius in coarse voxels"
    )
    parser.add_argument("--reserve-gib", type=float, default=8)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        _space(args.out, args.reserve_gib, 0)
        s = transfer(args.sample, args.fit, args.source, back=args.back, max_gap=args.max_gap)
        _space(args.out, args.reserve_gib, s.xyz.nbytes + (1 << 20))
        s.save(args.out)
        print(
            f"Transferred {s.valid.sum()} of {s.details['input_vertices']} vertices to {args.out}"
        )
    except (ValueError, OSError, RuntimeError, MemoryError, np.linalg.LinAlgError) as exc:
        print(f"Frame transfer failed. {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
