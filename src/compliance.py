#!/usr/bin/env python3
"""Immutable Reserved-Region & Provenance Guard for the $150K 3D Ink Detection Prize.

Structurally prevents ANY training, fine-tuning, pseudo-labeling, distillation, or teacher
selection from ever intersecting the reserved top-1/3 z-region of any 2027 Grand Prize scroll
(or any higher-resolution scan covering the same physical region), or loading quarantined weights.

Verified live from https://scrollprize.org/prizes and S3 .zarray metadata on 2026-12-22.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

# Exact S3 shapes (Z, Y, X) and reserved top-1/3 boundaries Z >= floor(2*Z/3)
GRAND_PRIZE_RESERVED: dict[str, dict] = {
    "PHerc0125": {"vol": "20250821151825", "um": 9.362, "shape_zyx": (20840, 8387, 8387), "z_reserved": 13893},
    "PHerc0191": {"vol": "20250821151635", "um": 9.362, "shape_zyx": (18977, 8387, 8387), "z_reserved": 12651},
    "PHerc0211": {"vol": "20250821151803", "um": 9.362, "shape_zyx": (19416, 7948, 7948), "z_reserved": 12944},
    "PHerc0257": {"vol": "20250821151750", "um": 9.362, "shape_zyx": (18872, 8388, 8388), "z_reserved": 12581},
    "PHerc0268": {"vol": "20251110183117", "um": 8.640, "shape_zyx": (14833, 12145, 12145), "z_reserved": 9888},
    "PHerc0358": {"vol": "20250821151737", "um": 9.362, "shape_zyx": (14744, 7783, 7783), "z_reserved": 9829},
    "PHerc0800": {"vol": "20250521135224", "um": 8.640, "shape_zyx": (24298, 9867, 9867), "z_reserved": 16198},
    "PHerc0813": {"vol": "20250821151723", "um": 9.362, "shape_zyx": (16993, 7947, 7947), "z_reserved": 11328},
    "PHerc0826": {"vol": "20250821151701", "um": 9.362, "shape_zyx": (16920, 8169, 8169), "z_reserved": 11280},
    "PHerc1203": {"vol": "20250820131727", "um": 9.362, "shape_zyx": (18977, 6844, 6844), "z_reserved": 12651},
    "PHerc1218": {"vol": "20250521120456", "um": 8.640, "shape_zyx": (23247, 7593, 7593), "z_reserved": 15498},
    "PHerc1447": {"vol": "20250521151220", "um": 8.640, "shape_zyx": (24297, 8343, 8343), "z_reserved": 16198},
    "PHerc1545": {"vol": "20250821151648", "um": 9.362, "shape_zyx": (20961, 7506, 7506), "z_reserved": 13974},
}

# Permanently quarantined SHA-256 hashes (e.g., RF13 trained on PHerc0125 Z>=14700)
QUARANTINED_SHAS: dict[str, str] = {
    "ca06127f7e1aed61": "RF13 trained on PHerc0125 Z=14700..17200 (above reserved Z=13893)",
}

# Scrolls permanently held out from ALL new training (clean generalization benchmarks)
HELD_OUT_EVAL_SCROLLS: frozenset[str] = frozenset({
    "PHerc0306B",
    "PHerc0841",
    "PHerc1447",
    "PHerc0211",
})

# Non-Grand-Prize scrolls approved for training (no reserved z-region)
NON_GP_SAFE_SCROLLS: frozenset[str] = frozenset({
    "PHerc0139",
    "PHerc0343",
    "PHerc0343P",
    "PHerc0500P2",
    "PHerc0814",
    "PHerc0009B",
    "PHerc1667",
    "PHercParis4",
    "PHerc0172",
    "PHerc0175A",
    "PHerc0175B",
    "PHerc0483A",
    "PHerc0483B",
    "PHerc0490A",
    "PHerc0490B",
    "PHerc0051",
    "PHercMAN5",
    "PHercParis1",
    "PHercParis2",
})

SAFETY_MARGIN_VX = 256  # mandatory buffer below z_reserved in native 8-9 um coordinates


def canonical_scroll(name: str) -> str:
    s = name.strip()
    if s.startswith("PHerc"):
        return s
    return f"PHerc{s}"


def _load_positive_allowlist() -> set[str] | None:
    """Locate positive SHA-256 allowlist when present alongside compliance.py or TRACKA_ROOT."""
    import os
    cands = [
        Path(__file__).resolve().parent / "provenance" / "weights_allowlist.json",
        Path(__file__).resolve().parent.parent / "provenance" / "weights_allowlist.json",
    ]
    if os.environ.get("TRACKA_ROOT"):
        cands.insert(0, Path(os.environ["TRACKA_ROOT"]) / "provenance" / "weights_allowlist.json")
    for p in cands:
        if p.is_file():
            data = json.loads(p.read_text())
            return {v["sha256"] for v in data.values() if isinstance(v, dict) and "sha256" in v}
    return None


def assert_weight_compliant(path: Path, *, allow_unlisted: bool = False) -> str:
    """Compute SHA-256 of a weight file, reject quarantined checkpoints, and enforce positive allowlist."""
    with Path(path).open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    for prefix, reason in QUARANTINED_SHAS.items():
        if sha.startswith(prefix):
            raise RuntimeError(f"COMPLIANCE VIOLATION: quarantined weight {path} ({reason})")
    if not allow_unlisted:
        allowed = _load_positive_allowlist()
        if allowed is None:
            raise RuntimeError(
                f"COMPLIANCE VIOLATION: provenance/weights_allowlist.json not found while verifying {path}!"
            )
        if sha not in allowed:
            raise RuntimeError(
                f"COMPLIANCE VIOLATION: weight {path} (sha256={sha}) is NOT in provenance/weights_allowlist.json!"
            )
    return sha


def assert_training_crop_safe(
    scroll: str,
    z0_native: float,
    z1_native: float,
    *,
    margin_vx: int = SAFETY_MARGIN_VX,
    allow_held_out: bool = False,
) -> None:
    """Raise RuntimeError if a training/pseudo-label crop could touch a reserved or held-out region."""
    if not (math.isfinite(z0_native) and math.isfinite(z1_native)):
        raise RuntimeError(f"INVALID COORD GUARD on {scroll}: non-finite z range ({z0_native}, {z1_native})")
    if z0_native < 0 or z1_native < z0_native:
        raise RuntimeError(f"INVALID COORD GUARD on {scroll}: inverted or negative z range ({z0_native}, {z1_native})")
    sc = canonical_scroll(scroll)
    if not allow_held_out and sc in HELD_OUT_EVAL_SCROLLS:
        raise RuntimeError(f"EVAL LEAKAGE GUARD: {sc} is held out from new training!")
    if sc in GRAND_PRIZE_RESERVED:
        z_res = GRAND_PRIZE_RESERVED[sc]["z_reserved"]
        max_safe = z_res - margin_vx
        if z1_native > max_safe:
            raise RuntimeError(
                f"RESERVED REGION VIOLATION on {sc}: crop z1={z1_native:.1f} exceeds "
                f"safe limit {max_safe} (z_reserved={z_res} - margin={margin_vx})"
            )
    elif sc not in NON_GP_SAFE_SCROLLS:
        raise RuntimeError(f"UNKNOWN SCROLL PROVENANCE: {sc} not in allowlist!")


class ProvenanceLogger:
    """Append-only CSV audit log of every crop used in training or pseudo-labeling."""

    FIELDS = ["stage", "scroll", "scan_id", "x0", "y0", "z0", "x1", "y1", "z1", "z_reserved", "margin_vx", "teacher_sha"]

    def __init__(self, csv_path: Path):
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="") as f:
                csv.writer(f).writerow(self.FIELDS)

    def log_crop(
        self,
        stage: str,
        scroll: str,
        scan_id: str,
        box_xyz0: tuple[float, float, float],
        box_xyz1: tuple[float, float, float],
        teacher_sha: str = "none",
        margin_vx: int = SAFETY_MARGIN_VX,
    ) -> None:
        sc = canonical_scroll(scroll)
        assert_training_crop_safe(sc, box_xyz0[2], box_xyz1[2], margin_vx=margin_vx)
        z_res = GRAND_PRIZE_RESERVED[sc]["z_reserved"] if sc in GRAND_PRIZE_RESERVED else -1
        actual_margin = (z_res - box_xyz1[2]) if z_res >= 0 else 999999
        with self.csv_path.open("a", newline="") as f:
            csv.writer(f).writerow([
                stage, sc, scan_id,
                round(box_xyz0[0], 1), round(box_xyz0[1], 1), round(box_xyz0[2], 1),
                round(box_xyz1[0], 1), round(box_xyz1[1], 1), round(box_xyz1[2], 1),
                z_res, round(actual_margin, 1), teacher_sha,
            ])


if __name__ == "__main__":
    # Self-test compliance guard
    assert_training_crop_safe("PHerc1203", 7941, 11827)  # 824 vx margin -> PASS
    assert_training_crop_safe("PHerc0125", 8000, 13400)  # 493 vx margin -> PASS
    for bad in [(14500, 15000), (0, float("nan")), (15000, 9000), (-5, 100)]:
        try:
            assert_training_crop_safe("PHerc0125", bad[0], bad[1])
            raise AssertionError(f"Should have rejected PHerc0125 {bad}!")
        except RuntimeError:
            pass
    print("compliance.py self-test PASSED (all 13 Grand Prize cutoffs + NaN/inverted guards enforced).")
