#!/usr/bin/env python3
"""Losslessly reconstruct v97_studio_decsharp.safetensors from public Studio-CPT base + decoder delta.

Verifies SHA-256 digests of base, delta, and reconstructed output against provenance/weights_allowlist.json
and writes atomically via a sibling temporary file before renaming into place.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

from safetensors.torch import load_file, save_file


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _require_sha(allow: dict, key: str, path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required file for {key}: {path}")
    if key not in allow or "sha256" not in allow[key]:
        raise KeyError(f"Required allowlist entry missing for {key}")
    got = sha256_file(path)
    exp = allow[key]["sha256"]
    if got != exp:
        raise ValueError(f"SHA-256 mismatch on {key} ({path}): got {got}, expected {exp}")
    return got


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True, help="Path to studio-multiscroll-cpt-20261023-ema.safetensors")
    ap.add_argument("--delta", type=Path, required=True, help="Path to v97_studio_decsharp_decoder_only.safetensors")
    ap.add_argument("--out", type=Path, required=True, help="Output path for v97_studio_decsharp.safetensors")
    ap.add_argument(
        "--allowlist",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "provenance/weights_allowlist.json",
    )
    args = ap.parse_args()

    if not args.allowlist.is_file():
        raise FileNotFoundError(f"Required weights allowlist not found: {args.allowlist}")
    allow = json.loads(args.allowlist.read_text(encoding="utf-8"))

    _require_sha(allow, "studio-multiscroll-cpt-20261023-ema.safetensors", args.base)
    _require_sha(allow, "v97_studio_decsharp_decoder_only.safetensors", args.delta)

    merged = dict(load_file(str(args.base)))
    diff = load_file(str(args.delta))
    for k, v in diff.items():
        if k not in merged or merged[k].shape != v.shape:
            raise ValueError(f"Tensor mismatch on key {k!r}: delta shape {tuple(v.shape)}")
        merged[k] = v.contiguous()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=args.out.parent, prefix=f".{args.out.name}.", suffix=".part")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        save_file(merged, str(tmp_path))
        out_sha = _require_sha(allow, "v97_studio_decsharp.safetensors", tmp_path)
        tmp_path.replace(args.out)
    finally:
        tmp_path.unlink(missing_ok=True)

    print(
        f"[PASS] Reconstructed {args.out} ({args.out.stat().st_size / 1e6:.1f} MB, "
        f"{len(diff)} updated tensors, sha256={out_sha})",
        flush=True,
    )


if __name__ == "__main__":
    main()
