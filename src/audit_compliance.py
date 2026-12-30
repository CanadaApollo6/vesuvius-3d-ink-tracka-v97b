#!/usr/bin/env python3
"""Independent Compliance, Provenance, Positive-Allowlist & Private-Path Audit for Track A Release.

Verifies (with non-removable explicit runtime checks, never Python assert):
  1. Every row in training_regions_exact.csv sits strictly outside the reserved top-1/3 z-region
     of all 13 2027 Grand Prize scrolls (>=256 vx safety margin), excludes held-out eval scrolls,
     and contains ZERO (0,0,0,0,0,0) placeholder coordinates.
  2. All 8 active inference artifacts in --weights-dir (7 checkpoints + studio_model.py) match
     their pinned SHA-256 digests in weights_allowlist.json / STUDIO_ARCH_SHA, with ZERO
     quarantined or unallowlisted files present.
  3. Zero private/host paths appear anywhere in a staged release src/ directory (when --src-dir is provided).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT / "src", ROOT):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from compliance import (  # noqa: E402
    GRAND_PRIZE_RESERVED,
    HELD_OUT_EVAL_SCROLLS,
    assert_training_crop_safe,
    assert_weight_compliant,
)

STUDIO_ARCH_SHA = "efbb390b6208c480fa8e8681137690b7df897c3e406956b9e804fa66645316d7"

# Single canonical active inference manifest (matches download_weights.py REQUIRED_FINAL exactly!)
REQUIRED_ACTIVE_WEIGHTS = (
    "checkpoint_best.pth",
    "studio-multiscroll-cpt-20261023-ema.safetensors",
    "reader-pu-bhand.pth",
    "reader-pu-deconly-soup50.pth",
    "snapnet_v3_best.pth",
    "v97_studio_decsharp_decoder_only.safetensors",
    "v97_studio_decsharp.safetensors",
)

FORBIDDEN_SUBSTRINGS = (
    "/home/",
    "/mnt/" + "models",
    "antigravity" + "-acp/brain",
    ".t3/" + "userdata",
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_csv(csv_path: Path) -> tuple[int, float]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Provenance CSV not found: {csv_path}")
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    if not rows:
        raise RuntimeError(f"Empty provenance CSV: {csv_path}")
    min_gp_margin = float("inf")
    for i, r in enumerate(rows, start=2):
        sc = r["scroll"]
        coords = tuple(float(r[k]) for k in ("x0", "y0", "z0", "x1", "y1", "z1"))
        if coords == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0):
            raise RuntimeError(f"Line {i}: placeholder (0,0,0,0,0,0) coords!")
        z0, z1 = coords[2], coords[5]
        assert_training_crop_safe(sc, z0, z1)
        if sc in GRAND_PRIZE_RESERVED:
            zres = GRAND_PRIZE_RESERVED[sc]["z_reserved"]
            margin = zres - z1
            if margin < 256.0:
                raise RuntimeError(f"Line {i}: {sc} z1={z1} margin={margin} < 256 vx (z_res={zres})")
            min_gp_margin = min(min_gp_margin, margin)
        if sc in HELD_OUT_EVAL_SCROLLS:
            raise RuntimeError(f"Line {i}: held-out eval scroll {sc} leaked!")
    return len(rows), min_gp_margin


def audit_allowlist(allowlist_path: Path, weights_dir: Path, extra_paths: dict[str, Path] | None = None) -> int:
    if not allowlist_path.is_file():
        raise FileNotFoundError(f"Allowlist not found: {allowlist_path}")
    allow = json.loads(allowlist_path.read_text(encoding="utf-8"))
    if not allow:
        raise RuntimeError("Empty weights_allowlist.json!")
    missing_from_allow = sorted(set(REQUIRED_ACTIVE_WEIGHTS) - set(allow.keys()))
    if missing_from_allow:
        raise RuntimeError(f"REQUIRED ACTIVE WEIGHTS MISSING FROM ALLOWLIST: {missing_from_allow}")

    # Verify studio_model.py architecture file when present in weights_dir (required for active inference)
    arch_p = weights_dir / "studio_model.py"
    if not arch_p.is_file():
        raise RuntimeError(f"MISSING REQUIRED ARCHITECTURE FILE: {arch_p}")
    arch_sha = _sha256(arch_p)
    if arch_sha != STUDIO_ARCH_SHA:
        raise RuntimeError(f"SHA-256 mismatch for {arch_p}: got {arch_sha}, expected {STUDIO_ARCH_SHA}")

    extra_paths = extra_paths or {}
    checked = 1  # studio_model.py verified above
    for name, meta in allow.items():
        cand = weights_dir / name
        p = cand if cand.exists() else extra_paths.get(name, cand)
        if not p.exists():
            if name in REQUIRED_ACTIVE_WEIGHTS:
                raise RuntimeError(f"MISSING REQUIRED WEIGHT: {name} expected at {p}")
            continue
        sha = assert_weight_compliant(p)
        exp = meta["sha256"]
        if sha != exp:
            raise RuntimeError(f"SHA-256 mismatch for {name}: got {sha}, expected {exp}")
        checked += 1

    # Reject any non-allowlisted files sitting in weights_dir
    allowed_misc = {"studio_model.py", "__pycache__"}
    if weights_dir.is_dir():
        extras = sorted(p.name for p in weights_dir.iterdir() if p.name not in allow and p.name not in allowed_misc)
        if extras:
            raise RuntimeError(f"UNALLOWLISTED FILES IN {weights_dir}: {extras}")
    if checked < len(REQUIRED_ACTIVE_WEIGHTS) + 1:
        raise RuntimeError(f"Only {checked} active artifacts verified; expected >= {len(REQUIRED_ACTIVE_WEIGHTS) + 1}")
    return checked


def audit_private_paths(src_dir: Path) -> int:
    hits = []
    n_files = 0
    for p in sorted(src_dir.rglob("*")):
        if not p.is_file() or p.suffix not in (".py", ".md", ".txt", ".json", ".csv", ".sh", "") or p.name.endswith(".pyc"):
            continue
        if p.name == "audit_compliance.py":
            continue
        n_files += 1
        txt = p.read_text(errors="ignore")
        for bad in FORBIDDEN_SUBSTRINGS:
            if bad in txt:
                hits.append((str(p), bad))
    if hits:
        raise RuntimeError(f"PRIVATE PATH LEAK in {src_dir}: {hits[:10]}")
    return n_files


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", type=Path, default=ROOT / "provenance/training_regions_exact.csv")
    ap.add_argument("--allowlist", type=Path, default=ROOT / "provenance/weights_allowlist.json")
    ap.add_argument("--weights-dir", type=Path, default=ROOT / "weights")
    ap.add_argument("--src-dir", type=Path, default=None, help="Staged clean-room release tree to scan for private paths")
    ap.add_argument("--skip-weights", action="store_true", help="Skip local weight SHA checks (for weight-free Docker image smoke-tests)")
    ap.add_argument("--allow-dev-fallbacks", action="store_true", help="Allow resolving checkpoints from dev train/snapnet dirs if absent in --weights-dir")
    args = ap.parse_args()

    n_rows, min_mg = audit_csv(args.csv)
    print(f"[PASS] {n_rows} exact training regions verified (0 placeholders, 0 reserved/eval leaks, min GP margin={min_mg:.1f} vx).")
    if not args.skip_weights:
        extra = {}
        if args.allow_dev_fallbacks:
            extra = {
                "snapnet_v3_best.pth": ROOT / "snapnet/runs/v3_unclamped/snapnet_best.pth",
                "v97_studio_decsharp.safetensors": ROOT / "train/runs/v97_studio_decsharp/best_ema.safetensors",
                "v97_studio_decsharp_decoder_only.safetensors": ROOT / "train/runs/v97_studio_decsharp/decoder_only_ema.safetensors",
            }
        n_w = audit_allowlist(args.allowlist, args.weights_dir, extra)
        print(f"[PASS] {n_w} active artifacts (weights + studio_model.py) verified against positive SHA-256 allowlist (0 quarantined).")
    if args.src_dir is not None:
        nf = audit_private_paths(args.src_dir)
        print(f"[PASS] {nf} staged source files scanned in {args.src_dir} (0 private path leaks).")


if __name__ == "__main__":
    main()
