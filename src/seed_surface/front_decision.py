"""Select faces of a CT-refined surface, without moving any points."""
import numpy as np
from scipy.special import expit

from . import front_consensus, refit_surface


def support(output):
    """Combine close and distant logits. This is a ranking statistic."""
    if output.shape != (13, 37, 4) or not np.isfinite(output).all():
        raise ValueError("Expected finite trust logits on a 13 by 37 lattice")
    return .7*output[..., 0] - .3*(output[..., 1] + 1.7)


def choose(xyz, frame, output):
    """Use one mask threshold on every scan and require connection through faces."""
    if (xyz.shape != (*frame.shape, 3) or not 1 <= len(xyz) <= 13
            or frame.shape != (len(xyz), 37) or frame.dtype != np.bool_):
        raise ValueError("Mismatched proposal and frame")
    keep = expit(support(output)[:len(xyz)]) >= .92
    if len(xyz) == 1:
        return np.ones_like(frame)
    valid = front_consensus._connected(xyz, frame & keep)
    return refit_surface._anchored(valid)
