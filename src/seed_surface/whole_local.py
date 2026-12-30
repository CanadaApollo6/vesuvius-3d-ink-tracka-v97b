"""Apply whole-surface corrections with permanent, local rollback.

Shares the measurement schema and interpolation of the original trial.
"""

from __future__ import annotations

import hashlib

import numpy as np

from . import _rollback, _whole, whole
from .register import _Sampling


def apply(job, samples):
    if not isinstance(samples, list) or len(samples) != len(job.points):
        raise ValueError("Wrong control count")
    points, shifts = [], []
    for rc, sample in zip(job.points, samples, strict=True):
        if sample["rc"] != list(rc):
            raise ValueError("Control locations changed")
        r = sample["result"]
        if r["status"] == "ok":
            points.append(rc)
            shifts.append(r["shift"])
        elif r["status"] not in ("weak", "support", "edge", "ambiguous", "unavailable"):
            raise ValueError("Unknown match status")
    field, support = _whole.spread(
        job.shared,
        np.asarray(points, int).reshape(-1, 2),
        np.asarray(shifts, float) if shifts else np.empty((0, 3)),
        job.step,
    )
    supported = int((support > 0).sum())
    for s in range(0, len(field), 64):
        t = field[s : s + 64]
        t[:] = t @ job.matrix.T
    out, info = _rollback.move(job.fine, job.pitch, job.pair.moving.shape, field)
    changed = int((out != job.fine).any(-1).sum())
    if changed != info["proposed_vertices"] - info["reduced"]:
        raise RuntimeError("Local rollback changed an uncounted vertex")
    report = {
        **job.plan,
        "guard": "local-v2",
        **info,
        "samples": samples,
        "samples_sha256": whole._digest(samples),
        "matched": len(points),
        "supported_vertices": supported,
        "changed_vertices": changed,
        "unchanged": changed == 0,
        "output_xyz_sha256": hashlib.sha256(out).hexdigest(),
    }
    return whole._Surface(out, _Sampling(job.pitch, job.pair.moving.um), (), report)
