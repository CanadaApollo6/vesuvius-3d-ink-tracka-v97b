"""Optional Reader V3/V4 inference on a native-resolution CT layer stack.

Import Torch and Villa only for inference. We use Villa's model definitions
and weight conventions, with a lookup table for byte-valued CT intensities.
"""

from __future__ import annotations

import contextlib
import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit

PATCH = 384
WEIGHTS = {
    "v3": "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a",
    "v4": "d3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb",
}


def weights(folder, versions=("v3", "v4")):
    """Verify all requested checkpoints before constructing any network."""
    paths = {}
    for version in versions:
        expected = WEIGHTS[version]
        path = Path(folder) / f"reader-{version}.pth"
        with path.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected digest for {path.name}, expected {expected}")
        paths[version] = path
    return paths


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Install PyTorch and Villa for Reader inference. See README") from exc
    return torch


def load_readers(folder, device="cuda", *, versions=("v3", "v4")):
    sources = weights(folder, versions)
    torch = _torch()
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use --device cpu for small tests")
    try:
        from vesuvius.ink_detection.config import InkConfig
        from vesuvius.ink_detection.inference.inference_runtime import TargetModel
        from vesuvius.ink_detection.models.model import make_model
    except ImportError as exc:
        raise RuntimeError(f"Install Villa's ink detection dependencies. {exc}") from exc

    result = []
    for key, path in sources.items():
        record = torch.load(path, map_location="cpu", weights_only=True)
        config = dict(record["config"])
        if key == "v4":
            # This version carries the training-only PU loss, absent from InkConfig.
            config.pop("loss", None)
        with contextlib.redirect_stdout(sys.stderr):
            model = make_model(InkConfig.from_mapping(config))
        model.load_state_dict(record["model"], strict=True)
        result.append(TargetModel(model).to(device).eval())
        del record
    return result


@njit(cache=True)
def _percentile(counts, q):
    a = q * (counts[-1] - 1)
    i = int(a)
    f = a - i
    lo = np.searchsorted(counts, i, side="right")
    hi = np.searchsorted(counts, i + 1, side="right")
    return (1 - f) * lo + f * hi


@njit(cache=True, nogil=True)
def tables(tiles):
    """One robust normalization table per tile, including padded zeros.

    The median of bytes is integral or half-integral, so we can also compute
    the median absolute deviation exactly with a histogram of twice the error.
    """
    n = len(tiles)
    raw = tiles.reshape(n, -1)
    lut = np.empty((n, 256), np.float32)
    for i in range(n):
        counts = np.zeros(256, np.int64)
        for v in raw[i]:
            counts[v] += 1
        cdf = np.cumsum(counts)
        lo = _percentile(cdf, 0.01)
        hi = _percentile(cdf, 0.99)
        center = _percentile(cdf, 0.5)
        errors = np.zeros(511, np.int64)
        for k in range(256):
            errors[int(abs(k - center) * 2)] += counts[k]
        scale = 1.4826 * _percentile(np.cumsum(errors), 0.5) / 2
        if scale < 1e-6:
            mean = 0.0
            for k in range(256):
                mean += counts[k] * k
            mean /= cdf[-1]
            variance = 0.0
            for k in range(256):
                variance += counts[k] * (k - mean) ** 2
            scale = (variance / cdf[-1]) ** 0.5
            if scale < 1e-6:
                scale = max(1.0, (hi - lo) / 2)
        for k in range(256):
            lut[i, k] = (min(hi, max(lo, float(k))) - center) / scale
    return lut


def _prepare(stack, xy):
    batch = np.ascontiguousarray(np.stack([stack[:, y : y + PATCH, x : x + PATCH] for x, y in xy]))
    return batch, tables(batch)


def _positions(size, stride):
    return [*range(0, size - PATCH, stride), size - PATCH]


def predict(stack, nets, *, device="cuda", batch=4, stride=240):
    """Blend overlapping 384-pixel Reader predictions. Return uint8 N×H×W."""
    if device not in ("cuda", "cpu") or not nets:
        raise ValueError("Expected at least one Reader and a cpu or cuda device")
    if not 1 <= batch <= 256 or not 1 <= stride <= PATCH:
        raise ValueError("Expected batch size in [1,256] and stride in [1,384]")
    if stack.dtype != np.uint8 or stack.ndim != 3 or len(stack) != 17 or min(stack.shape) < 1:
        raise ValueError("Expected a non-empty uint8 stack with 17 layers")
    torch = _torch()
    _, height, width = stack.shape
    if min(height, width) < PATCH:
        stack = np.pad(stack, ((0, 0), (0, max(0, PATCH - height)), (0, max(0, PATCH - width))))
    _, h, w = stack.shape
    valid = np.max(stack[::4], axis=0) != 0
    coords = [
        (x, y)
        for y in _positions(h, stride)
        for x in _positions(w, stride)
        if valid[y : y + PATCH, x : x + PATCH].any()
    ]
    if not coords:
        return np.zeros((len(nets), height, width), dtype=np.uint8)

    with torch.inference_mode(), ThreadPoolExecutor(max_workers=1) as pool:
        prepared = pool.submit(_prepare, stack, coords[:batch])
        weights = torch.hann_window(PATCH, periodic=False, device=device)
        taper = torch.outer(weights, weights)
        taper = (taper / taper.max()).clamp_min_(0.001)
        denominator = torch.zeros((h, w), device=device, dtype=torch.float32)
        maps = torch.zeros((len(nets), h, w), device=device, dtype=torch.float32)
        indices = torch.arange(batch, device=device)[:, None, None, None]
        for start in range(0, len(coords), batch):
            part = coords[start : start + batch]
            raw, lut = prepared.result()
            if start + batch < len(coords):
                prepared = pool.submit(_prepare, stack, coords[start + batch : start + batch * 2])
            pixels = torch.as_tensor(raw, device=device).int()
            inputs = torch.as_tensor(lut, device=device)[indices[: len(part)], pixels][:, None]
            for i, net in enumerate(nets):
                with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                    logits = net(inputs)
                if logits.shape != (len(part), 1, PATCH, PATCH):
                    raise ValueError(f"Unexpected Reader output dimensions {logits.shape}")
                response = logits[:, 0].float().sigmoid() * taper
                for k, (x, y) in enumerate(part):
                    maps[i, y : y + PATCH, x : x + PATCH] += response[k]
                    if i == 0:
                        denominator[y : y + PATCH, x : x + PATCH] += taper
        maps.div_(denominator.clamp_min_(1e-6))
        if not torch.isfinite(maps).all():
            raise ValueError("Nonfinite Reader prediction")
        out = maps.mul_(255).clamp_(0, 255).byte().cpu().numpy()
    out[:, ~valid] = 0
    return out[:, :height, :width]
