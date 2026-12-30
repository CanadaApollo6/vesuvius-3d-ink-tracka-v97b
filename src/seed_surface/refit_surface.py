"""Use local CT evidence to adjust an extension and exclude uncertain areas."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, label
from scipy.special import softmax

from . import front_consensus, refit_windows


@dataclass
class Extension:
    """Surface with unmasked proposal positions and local second moments in voxel²."""

    xyz: np.ndarray
    keep: np.ndarray
    risk: np.ndarray

    def masked(self):
        return np.where(self.keep[..., None], self.xyz, np.float32(-1.))


def _anchored(valid):
    """Only retain vertices used by faces connected to row zero through edges."""
    cells = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    components, _ = label(cells)
    use = (components > 0) & np.isin(components, components[0])
    keep = np.zeros_like(valid)
    for i in (0, 1):
        for j in (0, 1):
            keep[i:i + use.shape[0], j:j + use.shape[1]] |= use
    keep[0] = True
    return keep


def correct(proposal, confidence, logits):
    """Estimate normal displacements and support without a reference mesh.

    Supply the result of front_consensus.combine, the same Villa confidence
    array, and one row of 25 logits per sampled vertex, in sections() order.
    """
    x = proposal.xyz
    conf = np.asarray(confidence, float)
    if conf.shape != x.shape[:2] or not ((conf >= 0) & (conf <= 1)).all():
        raise ValueError("Expected one confidence in [0,1] per vertex")
    scores = np.asarray(logits, float)
    if len(x) == 1:
        if scores.shape != (0, 25):
            raise ValueError("Stopped trace has no CT windows")
        return Extension(x.astype(np.float32), proposal.keep.copy(), np.zeros_like(conf))
    valid, frames = refit_windows.lattice(x)
    if scores.shape != (len(frames), 25) or not np.isfinite(scores).all():
        raise ValueError("Expected finite scores for every oriented window")
    depth = np.arange(-12., 13.)
    prob = softmax(scores - .5*(depth/3.)**2, axis=1)
    move = np.zeros_like(conf)
    move[valid] = prob @ depth
    move = gaussian_filter(move, (.5, 1.), mode="nearest")
    shifted = x.copy()
    shifted[valid] += move[valid, None]*frames[:, 3]
    shifted = shifted.astype(np.float32)

    # E[d²] includes both the spread and the squared displacement from the
    # proposal. A low mean shift between two competing sheets is insufficient.
    moment = np.full_like(conf, 25.)
    moment[valid] = prob @ (depth**2)
    moment[0] = moment[1]
    risk = gaussian_filter(moment, (2., 4.), mode="reflect")
    use = (valid & (proposal.distance < 5.) & (proposal.cosine > .8)
           & (conf > .15) & (risk < 8.))
    keep = front_consensus._connected(shifted, use)
    return Extension(shifted, _anchored(keep), risk)
