"""Test confidence weighting with frozen Reader v3 and v4 outputs."""

from __future__ import annotations

import numpy as np
from numba import njit

from . import ct_ink, four_ink

MODES = ("twin", "capped", "rescaled", "both")


def check(mode):
    if mode not in MODES:
        raise ValueError("Unknown Twin projection")


def rescale(q):
    return np.clip((q - .25) * 2, 0, 1)


@njit(cache=True)
def pair(basis, h, prob, conf, m):
    """Return both the original and capped confidence projections in a single pass.

    Keep the arithmetic order of ct_geometry.project to check the stored baseline.
    The cap applies to each candidate sheet before selecting the largest contribution.
    """

    s = m.shape[0]
    k = s // 2
    out = np.zeros(m.shape, np.float32)
    capped = np.zeros_like(out)
    for z in range(s):
        for y in range(s):
            for x in range(s):
                if m[z, y, x] < 0.05:
                    continue
                xx = x - k
                yy = y - k
                zz = z - k
                i = xx * basis[1, 0] + yy * basis[1, 1] + zz * basis[1, 2] + k
                j = xx * basis[0, 0] + yy * basis[0, 1] + zz * basis[0, 2] + k
                if i < 0 or j < 0 or i >= s - 1 or j >= s - 1:
                    continue
                t = xx * basis[2, 0] + yy * basis[2, 1] + zz * basis[2, 2]
                v = int(i)
                u = int(j)
                a = i - v
                b = j - u
                best = top = 0.0
                for sheet in range(len(h)):
                    if abs(t - h[sheet, v, u]) > 6.0:
                        continue
                    delta = (
                        t
                        - (1 - a) * ((1 - b) * h[sheet, v, u] + b * h[sheet, v, u + 1])
                        - a * ((1 - b) * h[sheet, v + 1, u] + b * h[sheet, v + 1, u + 1])
                    )
                    if abs(delta) > 3.5:
                        continue
                    f = (1 - a) * ((1 - b) * prob[sheet, v, u] + b * prob[sheet, v, u + 1]) + a * (
                        (1 - b) * prob[sheet, v + 1, u] + b * prob[sheet, v + 1, u + 1]
                    )
                    f *= (
                        min(1.0, 1.8 * conf[sheet, v, u])
                        * max(0.0, min(1.0, (3.5 - abs(delta)) / 1.5))
                        * min(1.0, m[z, y, x] * 2)
                    )
                    support = min(1.0, 1.8 * conf[sheet, v, u]) * min(1.0, m[z, y, x] * 2)
                    best = max(best, f)
                    top = max(top, f / max(.25, support))
                out[z, y, x] = best
                capped[z, y, x] = top
    return out, capped


def read(ct, surface, nets, device, *, modes=MODES, triton=False):
    """Run the network once, with the same samples for all requested modes."""
    from . import _hybrid_reader as reader

    ct_ink.validated_cube(ct, side=256)
    ct_ink.validated_cube(surface, side=256)
    if not modes or not set(modes) <= set(MODES):
        raise ValueError("Expected Twin projection modes")
    if triton and tuple(modes) != ("both",):
        raise ValueError("Triton supports only the fixed twin/both projection")
    p = surface.astype(np.float32) / 255
    planes = four_ink.layers(ct, p, device)
    if planes is None:
        return {k: np.zeros_like(ct) for k in modes}
    basis, depth, conf, stacks = planes
    prob = reader.probabilities(nets, stacks, batch=2, rotate=True)
    if triton:
        from ._ink_projection import project

        original, _ = project(basis, depth, rescale(prob), conf, surface, device=device)
        return {"both": original}
    result = {}
    for first, second, adjust in (("twin", "capped", False), ("rescaled", "both", True)):
        if first not in modes and second not in modes:
            continue
        raw, capped = pair(basis, depth, rescale(prob) if adjust else prob, conf, p)
        if first in modes:
            result[first] = np.uint8(raw * 255 + .5)
        if second in modes:
            result[second] = np.uint8(capped * 255 + .5)
        del raw, capped
    return result


def load_model(folder, mode, *, resident=True, triton=False):
    check(mode)
    if triton:
        if mode != "both":
            raise ValueError("Triton supports only the fixed twin/both projection")
        from . import _ink_projection  # noqa: F401  (check dependencies before loading the networks)
    torch = ct_ink.reader._torch()
    if not torch.cuda.is_available():
        raise RuntimeError("The compact runner requires CUDA")
    four_ink.verify(folder, "twin")
    nets = four_ink.readers(folder, "twin", device="cuda")["twin"]
    m7 = ct_ink._surface_net(folder, "cuda")

    @torch.inference_mode()
    def predict(ct):
        ct_ink.validated_cube(ct, side=256)
        surface = four_ink.segment(ct, m7, resident=resident)
        return read(ct, surface, nets, "cuda", modes=[mode], triton=triton)[mode]

    return predict
