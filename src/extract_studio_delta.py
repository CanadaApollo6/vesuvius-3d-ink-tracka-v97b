#!/usr/bin/env python3
"""Extract the lossless changed-tensor decoder delta from a fine-tuned Studio-CPT checkpoint.

Produces v97_studio_decsharp_decoder_only.safetensors containing every tensor that differs
from studio-multiscroll-cpt-20261023-ema.safetensors beyond float32 EMA tolerance.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True, help="Base studio-multiscroll-cpt-20261023-ema.safetensors")
    ap.add_argument("--finetuned", type=Path, required=True, help="Full fine-tuned best_ema.safetensors")
    ap.add_argument("--out", type=Path, required=True, help="Output delta safetensors path")
    ap.add_argument("--tol", type=float, default=1e-6, help="Max abs diff threshold for unchanged frozen tensors (1e-6 reproduces the exact 125-tensor delta from best_ema.safetensors)")
    args = ap.parse_args()

    base = load_file(str(args.base))
    ft = load_file(str(args.finetuned))
    if set(base.keys()) != set(ft.keys()):
        raise ValueError("Base and fine-tuned checkpoints have different state_dict keys")

    delta: dict[str, torch.Tensor] = {}
    max_frozen_diff = 0.0
    for k in sorted(base.keys()):
        b_t, f_t = base[k], ft[k]
        if b_t.shape != f_t.shape:
            raise ValueError(f"Shape mismatch on {k}: {b_t.shape} vs {f_t.shape}")
        d_max = float((f_t.float() - b_t.float()).abs().max().item())
        if d_max > args.tol:
            delta[k] = f_t.contiguous()
        else:
            max_frozen_diff = max(max_frozen_diff, d_max)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=args.out.parent, prefix=f".{args.out.name}.", suffix=".part")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        save_file(delta, str(tmp_path))
        tmp_path.replace(args.out)
    finally:
        tmp_path.unlink(missing_ok=True)

    n_params = sum(t.numel() for t in delta.values())
    print(
        f"[PASS] Extracted {len(delta)} changed tensors ({n_params/1e6:.2f}M params, "
        f"max_frozen_diff={max_frozen_diff:.2e}) -> {args.out} "
        f"({args.out.stat().st_size/1e6:.1f} MB, sha256={sha256_file(args.out)})"
    )


if __name__ == "__main__":
    main()
