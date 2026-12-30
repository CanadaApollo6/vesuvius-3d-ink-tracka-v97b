"""Read 256³ native CT crops using only m7 and the named open ink readers.

Given a single cube, detect local sheet geometry, follow it to extract
17 nearby intensities, then put the ink back into native voxels.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from . import ct_geometry as geo
from . import ct_ink

KINDS = ("twin", "seeds", "four", "contrast")
PAIRS = {"twin": ("v3", "v4"), "seeds": ("ink42", "ink43")}


def ids(kind):
    if kind not in KINDS:
        raise ValueError("Unknown ink ensemble")
    return f"compact-m7-{kind}-fp16-rays-1"


def combine(twin, seeds):
    mean = (twin + seeds) * 0.5
    return {"twin": twin, "seeds": seeds, "four": mean,
            "contrast": np.clip((mean - .25) * 2, 0, 1)}


def layers(ct, p, device):
    if np.count_nonzero(p > .6) < 100:
        return None
    planes = geo.heights(ct, p, device, extra_rays=True)
    if planes is None:
        return None
    basis, h, support = planes
    pts, n, conf, depth = geo.geometry(basis, h, support, device, len(ct), weighted=True)
    stacks = geo.sample_ct(ct, pts, n)
    return basis, depth.cpu().numpy(), conf.cpu().numpy(), stacks


def read(ct, surface, nets, device, *, kinds=KINDS):
    """Read one or several variants using the same sheet geometry."""
    ct_ink.validated_cube(ct, side=256)
    ct_ink.validated_cube(surface, side=256)
    if not kinds or not set(kinds) <= set(KINDS):
        raise ValueError("Unknown ink ensemble")
    p = surface.astype(np.float32) / 255
    data = layers(ct, p, device)
    if data is None:
        return {k: np.zeros_like(ct) for k in kinds}
    from . import _hybrid_reader as reader

    basis, depth, conf, stacks = data
    prob = {key: reader.probabilities(pair, stacks, batch=2, rotate=True)
            for key, pair in nets.items()}
    if set(kinds) - PAIRS.keys():
        prob = combine(**prob)
    result = {}
    for k in kinds:
        volume = geo.project(basis, depth, prob[k], conf, p)
        result[k] = np.uint8(volume * 255 + .5)
    return result


def _pairs(kind):
    ids(kind)
    return (kind,) if kind in PAIRS else tuple(PAIRS)


def verify(folder, kind):
    from . import _hybrid_reader as reader

    with (Path(folder) / "checkpoint_best.pth").open("rb") as fp:
        if hashlib.file_digest(fp, "sha256").hexdigest() != ct_ink.M7_SHA:
            raise ValueError("Unexpected m7 checkpoint digest")
    keys = [k for pair in _pairs(kind) for k in PAIRS[pair]]
    return {"m7": ct_ink.M7_SHA, **reader.verify(folder, keys)}


def readers(folder, kind, *, device):
    from . import _hybrid_reader as reader

    nets = {}
    for pair in _pairs(kind):
        models = reader.load(folder, PAIRS[pair], device="cpu")
        if device == "cuda":
            models = [net.half().to(device) for net in models]
        nets[pair] = models
    return nets


def segment(ct, m7, *, resident):
    import torch

    from . import _m7_slabs

    x = torch.as_tensor(ct, dtype=torch.float32, device="cuda")[None, None]
    # The m7 dataset's intensity statistics. Clamping is private to this input.
    x = (x.clamp_(0, 212) - 87.54424285888672) / 47.74376678466797
    x = x.half().contiguous(memory_format=torch.channels_last_3d)
    logits = _m7_slabs.forward(m7, x, resident=resident)
    p = (logits[0, 1].float() - logits[0, 0].float()).sigmoid().cpu().numpy()
    if not np.isfinite(p).all():
        raise RuntimeError("Nonfinite surface prediction")
    return np.uint8(p * 255 + .5)


def load_model(folder, kind, *, resident=True):
    torch = ct_ink.reader._torch()
    if not torch.cuda.is_available():
        raise RuntimeError("The compact runner requires CUDA")
    verify(folder, kind)
    nets = readers(folder, kind, device="cuda")
    m7 = ct_ink._surface_net(folder, "cuda")

    @torch.inference_mode()
    def predict(ct):
        ct_ink.validated_cube(ct, side=256)
        surface = segment(ct, m7, resident=resident)
        return read(ct, surface, nets, "cuda", kinds=[kind])[kind]

    return predict
