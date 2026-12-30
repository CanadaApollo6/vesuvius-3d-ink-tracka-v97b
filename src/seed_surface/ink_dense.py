"""Measure two projection rules using identical crop-local features."""

import numpy as np

from . import ct_ink, four_ink, ink_center_band, twin_support


def probabilities(nets, stacks, *, batch, rotate):
    from . import _hybrid_reader

    return _hybrid_reader.probabilities(nets, stacks, batch=batch, rotate=rotate)


def responses(ct, surface, nets, device):
    """Return both byte cubes before applying any overlap weights."""
    ct_ink.validated_cube(ct, side=256)
    ct_ink.validated_cube(surface, side=256)
    m = surface.astype(np.float32) / 255
    planes = four_ink.layers(ct, m, device)
    if planes is None:
        return np.zeros_like(ct), np.zeros_like(ct)
    basis, depth, support, stacks = planes
    values = twin_support.rescale(probabilities(nets, stacks, batch=2, rotate=True))
    base = np.uint8(twin_support.pair(basis, depth, values, support, m)[1] * 255 + .5)
    return base, ink_center_band.complete(base, basis, depth, values, support)
