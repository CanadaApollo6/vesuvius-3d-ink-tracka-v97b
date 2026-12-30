"""Optional fused CUDA projection for two fixed CT-only ink variants.

The CPU references are twin_support.pair(...)[1] and ink_center_band.complete.
Pass the probability after twin_support.rescale, once. No other cube is read.
"""

import os

import numpy as np
import triton
import triton.language as tl


@triton.jit
def _axis(frame, row: tl.constexpr, x, y, z):
    return (x * tl.load(frame + 3 * row)
            + y * tl.load(frame + 3 * row + 1)
            + z * tl.load(frame + 3 * row + 2))


@triton.jit
def _corner(field, index, use):
    return tl.load(field + index, mask=use, other=0.0).to(tl.float64)


@triton.jit
def _project(frame, height, ink, confidence, surface, original, corrected,
             count, N: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lanes = tl.arange(0, BLOCK)
    if N % 8 == 0:
        # Keep nearby points together to skip a sheet for a whole group.
        x0 = (pid % (N // 8)) * 8 + lanes % 8
        y0 = ((pid // (N // 8)) % (N // 4)) * 4 + ((lanes // 8) % 4)
        z0 = (pid // ((N // 8) * (N // 4))) * 4 + lanes // 32
        index = (z0 * N + y0) * N + x0
    else:
        index = pid * BLOCK + lanes
    live = index < N * N * N
    x = (index % N - N // 2).to(tl.float64)
    y = ((index // N) % N - N // 2).to(tl.float64)
    z = (index // (N * N) - N // 2).to(tl.float64)
    i = _axis(frame, 1, x, y, z) + N // 2
    j = _axis(frame, 0, x, y, z) + N // 2
    t = _axis(frame, 2, x, y, z)
    valid = live & (i >= 0) & (j >= 0) & (i < N - 1) & (j < N - 1)
    v = tl.where(valid, i, 0.0).to(tl.int32)
    u = tl.where(valid, j, 0.0).to(tl.int32)
    a = i - v
    b = j - u

    # Match the one float32 normalization of the M7 volume on the host.
    raw = tl.load(surface + index, mask=live, other=0)
    m = (raw.to(tl.float64) / 255.0).to(tl.float32).to(tl.float64)
    evidence = tl.minimum(1.0, m * 2)
    scale = tl.load(frame + 9)
    weight = tl.load(frame + 10)
    best = tl.full((BLOCK,), 0.0, tl.float64)
    center = tl.full((BLOCK,), 0.0, tl.float64)
    for k in range(count):
        start = (k * N + v) * N + u
        h = _corner(height, start, valid)
        distance = tl.abs(t - h)
        near = valid & (distance <= 11.0)
        if tl.max(near.to(tl.int32), axis=0) != 0:
            top = (1 - b) * h + b * _corner(height, start + 1, near)
            bottom = ((1 - b) * _corner(height, start + N, near)
                      + b * _corner(height, start + N + 1, near))
            # The two subtractions are ordered as in the CPU reference.
            delta = tl.abs(t - (1 - a) * top - a * bottom)
            used = near & (delta <= 3.5)
            upper = (1 - b) * _corner(ink, start, used) + b * _corner(ink, start + 1, used)
            lower = ((1 - b) * _corner(ink, start + N, used)
                     + b * _corner(ink, start + N + 1, used))
            p = (1 - a) * upper + a * lower
            c = _corner(confidence, start, used)
            cap = tl.minimum(1.0, scale * c)
            ramp = tl.maximum(0.0, tl.minimum(1.0, (3.5 - delta) / 1.5))
            score = p * (cap * ramp * evidence) / tl.maximum(0.25, cap * evidence)
            base = used & (raw >= 13) & (distance <= 6.0)
            best = tl.maximum(best, tl.where(base, score, 0.0))
            extra = p * tl.minimum(1.0, 4.0 * c) * weight * tl.minimum(1.0, (3.0 - delta) / 1.5)
            center = tl.maximum(center, tl.where(used & (delta < 3.0), extra, 0.0))
    out = (best.to(tl.float32) * 255.0 + 0.5).to(tl.int32)
    added = (center.to(tl.float32) * 255.0 + 0.5).to(tl.int32)
    tl.store(original + index, out, mask=live)
    tl.store(corrected + index, tl.maximum(out, added), mask=live)


def project(basis, height, probability, confidence, surface, *, device="cuda"):
    """Project one cube. Return two uint8 ZYX arrays on the host."""
    if (surface.ndim != 3 or surface.shape != (len(surface),) * 3
            or surface.dtype != np.uint8 or not 2 <= len(surface) <= 256
            or basis.shape != (3, 3) or height.ndim != 3
            or height.shape[1:] != surface.shape[1:] or height.size > np.iinfo(np.int32).max
            or probability.shape != height.shape or confidence.shape != height.shape):
        raise ValueError("Expected a cube and matching sheets")
    if (any(a.dtype != np.float32 or not np.isfinite(a).all()
            for a in (basis, height, probability, confidence))
            or any(a.size and (a.min() < 0 or a.max() > 1) for a in (probability, confidence))):
        raise ValueError("Expected finite float32 fields and scores in [0, 1]")
    if not len(height):
        return np.zeros_like(surface), np.zeros_like(surface)

    import torch

    if torch.device(device).type != "cuda" and os.getenv("TRITON_INTERPRET") != "1":
        raise ValueError("The fused projection requires CUDA")
    # FP64 here also protects the two non-dyadic constants from literal rounding.
    frame = np.array([*basis.flat, 1.8, 0.6], dtype=np.float64)
    tensors = []
    for array in (frame, height, probability, confidence, surface):
        contiguous = np.require(array, requirements=["C", "W"])
        tensors.append(torch.from_numpy(contiguous).to(device))
    output = torch.empty((2, *surface.shape), dtype=torch.uint8, device=device)
    block = 128
    _project[(triton.cdiv(surface.size, block),)](
        *tensors, output[0], output[1], len(height), len(surface), block,
        enable_fp_fusion=False, num_warps=4, num_stages=1,
    )
    a, b = output.cpu().numpy()
    return a, b

