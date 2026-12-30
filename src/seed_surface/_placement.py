"""Evaluate a Villa registration in native XYZ, including the stored reverse spline."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from . import refine


@dataclass(frozen=True)
class _Residual:
    centre: np.ndarray
    scale: float
    control: np.ndarray
    weights: np.ndarray
    affine: np.ndarray

    def apply(self, xyz):
        x = (xyz - self.centre) / self.scale
        design = np.column_stack((np.ones(len(x)), x))
        return -cdist(x, self.control) @ self.weights + design @ self.affine


@dataclass(frozen=True)
class Mapping:
    linear: np.ndarray
    residual: _Residual | None

    def points(self, xyz, batch=8192):
        """Bound the dense radial basis matrix to about 24 MiB."""
        points = np.asarray(xyz)
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or not np.isfinite(points).all()
            or type(batch) is not int
            or batch < 1
        ):
            raise ValueError("Expected finite XYZ points and a positive batch size")
        if self.residual is not None:
            batch = min(batch, max(1, 3_000_000 // len(self.residual.control)))
        out = np.empty(points.shape, dtype=np.float32)
        for i in range(0, len(points), batch):
            x = points[i : i + batch].astype(float, copy=False)
            v = x @ self.linear[:, :3].T + self.linear[:, 3]
            if self.residual is not None:
                v += self.residual.apply(x)
            out[i : i + batch] = v
        if not np.isfinite(out).all():
            raise ValueError("Nonfinite projected position")
        return out


def _matrix(value, shape):
    a = np.asarray(value, float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"Expected a finite array of shape {shape}")
    return a


def mapping(doc, *, forward):
    """A deformation is added in destination voxels at a source-space query.

    Villa stores an independently fitted inverse. Omitting it or negating
    the forward displacement can shift an entire surface onto another wrap.
    """
    m = _matrix(doc["transformation_matrix"], (3, 4))
    if type(forward) is not bool or np.linalg.matrix_rank(m[:, :3]) != 3:
        raise ValueError("Invalid registration or direction")
    if not forward:
        a = np.linalg.inv(m[:, :3])
        m = np.column_stack((a, -a @ m[:, 3]))
    if "deformation" not in doc:
        return Mapping(m, None)
    d = doc["deformation"]
    if (
        not isinstance(d, dict)
        or d.get("model") != "thin-plate-spline"
        or d.get("kernel", "-r") != "-r"
    ):
        raise ValueError("Unsupported deformation")
    r = d if forward else d.get("inverse")
    if not isinstance(r, dict) or not r:
        raise ValueError("Registration has no inverse deformation")
    c = _matrix(r["centre"], (3,))
    if type(r["scale"]) not in (int, float) or not np.isfinite(r["scale"]) or r["scale"] <= 0:
        raise ValueError("Invalid spline scale")
    s = float(r["scale"])
    n = len(r["control_points"])
    if not n:
        raise ValueError("No deformation coefficients")
    pts = _matrix(r["control_points"], (n, 3))
    return Mapping(
        m,
        _Residual(c, s, (pts - c) / s, _matrix(r["weights"], (n, 3)), _matrix(r["affine"], (4, 3))),
    )


def load(pair, folder=None):
    """Resolve only the exact registration paired with these two CT volumes."""
    row = refine._frames()[pair.name]
    m = refine.frame(pair)
    maps = Path(__file__).with_name("maps") if folder is None else Path(folder)
    data = (maps / (row["revision"] + ".json")).read_bytes()
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError("Unexpected registration digest")
    result = mapping(json.loads(data), forward=row.get("inverted", False))
    identity = m[:, :3] @ result.linear
    identity[:, 3] += m[:, 3]
    if not np.allclose(identity, np.eye(3, 4), rtol=0, atol=1e-7):
        raise ValueError("Registration direction or scale disagrees with the public frame")
    return result


def project(coarse, transform, shape):
    """Transfer canonical coarse vertices, dropping points outside the native fine volume."""
    out = np.full(coarse.shape, -1, dtype=np.float32)
    for i in range(0, len(coarse), 64):
        part = coarse[i : i + 64]
        good = (part >= 0).all(-1) & (part > 0).any(-1)
        z = transform.points(part[good])
        keep = (z >= 0).all(-1) & (z > 0).any(-1) & (z < shape[::-1]).all(-1)
        z[~keep] = -1
        out[i : i + 64][good] = z
    return out
