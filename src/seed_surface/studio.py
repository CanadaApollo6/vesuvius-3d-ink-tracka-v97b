"""Read a native CT layer stack with the frozen Studio softloss model.

The 16-plane order, 128-pixel context, Hann blend and valid center follow
Priyank Aranke's published Studio inference recipe. No reference data is used.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
import tifffile

from . import ct_ink, ink_weights
from .review import new_folder
from .volume import GIB


def slab(stack, reverse):
    """Keep offsets -8..+7 in either order, centered on the same physical plane."""
    if stack.dtype != np.uint8 or stack.ndim != 3 or len(stack) < 17 or len(stack) % 2 != 1:
        raise ValueError("Expected an odd stack of at least 17 uint8 ZYX layers")
    center = len(stack) // 2
    if reverse:
        return stack[center + 8 : center - 8 : -1]
    return stack[center - 8 : center + 8]


def _tile(ct, y, x):
    h, w = ct.shape[1:]
    y0, x0 = max(y - 16, 0), max(x - 16, 0)
    y1, x1 = min(y + 112, h), min(x + 112, w)
    region = ct[:, y0:y1, x0:x1]
    if region.shape[1:] == (128, 128):
        return region
    padding = ((0, 0), (y0 - y + 16, y + 112 - y1), (x0 - x + 16, x + 112 - x1))
    return np.pad(region, padding, mode="reflect")


def _starts(length):
    return sorted({*range(0, length, 64), max(0, length - 96)})


def predict(net, ct, *, device, batch):
    """Run inference and blend overlapping central 96 × 96 predictions at stride 64."""
    import torch

    if ct.dtype != np.uint8 or ct.ndim != 3 or len(ct) != 16 or min(ct.shape) == 0 or batch < 1:
        raise ValueError("Expected a 16-layer uint8 input and a positive batch size")
    h, w = ct.shape[1:]
    valid = ct.any(axis=0)
    weights = np.zeros((h, w), "f")
    scores = np.zeros_like(weights)
    window = np.sin(np.pi * (np.arange(96) + 0.5) / 96) ** 2
    kernel = np.outer(window, window).astype("f")
    positions = (
        (y, x) for y in _starts(h) for x in _starts(w) if valid[y : y + 96, x : x + 96].any()
    )
    with torch.inference_mode():
        while group := list(itertools.islice(positions, batch)):
            tiles = np.stack([_tile(ct, y, x) for y, x in group])
            tensor = torch.from_numpy(tiles[:, None]).to(device=device, dtype=torch.float32)
            tensor.clamp_(0, 200).div_(255)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = net(tensor)
            prob = logits[:, 0, 16:112, 16:112].float().sigmoid().cpu().numpy()
            for (y, x), p in zip(group, prob, strict=True):
                dest = np.s_[y : y + 96, x : x + 96]
                a, b = scores[dest].shape
                weights[dest] += kernel[:a, :b]
                scores[dest] += p[:a, :b] * kernel[:a, :b]
    if not np.isfinite(scores).all() or (weights[valid] <= 0).any():
        raise ValueError("Incomplete or nonfinite output from Studio")
    np.divide(scores, weights, out=scores, where=valid)
    scores[~valid] = 0
    return scores


def run(layers, out, weights, *, batch, device, reserve):
    import torch

    if device == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise RuntimeError("Studio needs BF16 CUDA support or --device cpu")
    if batch < 1:
        raise ValueError("Expected a positive batch size")
    stack = tifffile.memmap(layers, mode="r")
    slab(stack, False)
    if min(stack.shape) == 0 or stack.shape[1] * stack.shape[2] > 150_000_000:
        raise ValueError("Expected between 1 and 150,000,000 pixels per plane")
    size = math.prod(stack.shape[1:])
    with new_folder(out, reserve, 2 * size) as folder:
        weights.mkdir(exist_ok=True, parents=True)
        for item in ink_weights.sources("studio"):
            if item.name in ("studio_model.py", ct_ink.STUDIO_NAME):
                ink_weights.fetch(item, weights, reserve=reserve + 2 * size + (2 << 20))
        net = ct_ink._studio(weights, device).to(memory_format=torch.contiguous_format)
        receipt = {
            "shape": list(stack.shape),
            "ct_sha256": hashlib.sha256(np.ascontiguousarray(stack)).hexdigest(),
            "weights_sha256": ct_ink.STUDIO_SHA,
            "model_sha256": ct_ink.STUDIO_ARCH_SHA,
            "torch": str(torch.__version__),
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "precision": "bf16" if device == "cuda" else "fp32",
            "batch": batch,
            "stride": 64,
            "blend": "hann",
        }
        for reverse, name in enumerate(("forward", "reverse")):
            scores = predict(net, slab(stack, reverse), device=device, batch=batch)
            image = np.rint(255 * scores).astype("u1")
            tifffile.imwrite(folder / (name + ".tif"), image, photometric="minisblack")
            receipt[name + "_uint8_sha256"] = hashlib.sha256(image).hexdigest()
            del image, scores
        (folder / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=Path, required=True, help="uncompressed render layers.tif")
    parser.add_argument("--out", type=Path, required=True, help="new folder for both predictions")
    parser.add_argument("--weights", type=Path, required=True, help="download and verify here")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--reserve-gib", type=float, default=10)
    args = parser.parse_args()
    if not math.isfinite(args.reserve_gib * GIB) or args.reserve_gib < 0:
        parser.error("Expected a finite, nonnegative disk reserve")
    try:
        result = run(
            args.layers,
            args.out,
            args.weights,
            batch=args.batch,
            device=args.device,
            reserve=math.ceil(args.reserve_gib * GIB),
        )
    except (ImportError, OSError, RuntimeError, ValueError, MemoryError) as exc:
        parser.exit(1, f"Studio failed: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
