"""Estimate the support of a proposed front using only traces and local CT scores."""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import expit, softmax

from . import front_consensus, refit_surface, refit_windows, retrace


def _dot(a, b):
    return np.sum(a*b, axis=-1)


def _geometry(p, local, confidence):
    forward, across = np.gradient(p, axis=(0, 1))
    normal = retrace._unit(np.cross(forward, across))
    u, v = retrace._unit(forward), retrace._unit(across)
    # Compare positions at the same nominal advance and width, independent
    # of the nearest-surface search used by front_consensus.
    t = np.arange(37)*60./36.
    i = np.minimum(t.astype(int), 59)
    f = t-i
    q = local[:, i] + f[None, :, None]*(local[:, i+1]-local[:, i])
    conf = confidence[:, i] + f*(confidence[:, i+1]-confidence[:, i])
    delta = q-p
    values = [np.linalg.norm(forward, axis=-1)/10.-2., np.linalg.norm(across, axis=-1)/5.-2.,
              _dot(u, v)*3, _dot(normal, normal[:1]), _dot(u, u[:1]), _dot(v, v[:1]),
              _dot(delta, u)/12., _dot(delta, v)/12., _dot(delta, normal)/6.,
              np.linalg.norm(delta, axis=-1)/16., (1.-conf)*20.]
    for dim in (0, 1):
        change = np.gradient(normal, axis=dim)
        values.extend([_dot(change, u)*6., _dot(change, v)*6.,
                       np.linalg.norm(change, axis=-1)*6.])
    return values


def inputs(proposal, confidence, local, local_conf, first, second):
    """One 13 by 37 lattice, padded after the final recorded row."""
    p = proposal.xyz
    n = len(p)
    signals = np.zeros((13, 37, 77), np.float32)
    if n == 1:
        return signals
    present, basis = refit_windows.lattice(p)
    if (first.shape != second.shape or first.shape != (len(basis), 25)
            or np.shape(local_conf) != local.shape[:2] or len(local) < n):
        raise ValueError("Unmatched CT scores or trace dimensions")
    a, b = first.astype(float), second.astype(float)
    t = np.arange(-12., 13.)
    logits = (a+b)*.5
    prob = softmax(logits-.5*(t/3.)**2, axis=1)
    wide = softmax(logits, axis=1)
    values = _geometry(p, local[:n], local_conf[:n])
    values.extend([confidence[:n]*2.-1., np.minimum(proposal.distance, 8.)/4.,
                   proposal.cosine, present, proposal.keep])
    x = signals[:n]
    x[..., :22] = np.stack(values, axis=-1)
    x[present, 22:27] = np.stack([prob @ t / 3., prob @ (t*t)/12.,
                                  wide @ t / 6., wide @ (t*t)/48., prob.max(1)], axis=1)
    x[present, 27:52] = (logits-logits.max(1, keepdims=True))/5.
    x[present, 52:] = np.abs(a-b)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite input")
    return np.clip(signals, -4., 4.)


def extend(xyz, frame, axes, output, threshold, shift=0.):
    """Apply a vertex threshold, then require valid faces joined to the seed."""
    if len(xyz) == 1:
        return xyz.copy(), np.ones(xyz.shape[:2], bool)
    score = output[:len(xyz)]
    delta = np.where(frame, np.clip(score[..., 3], -4., 4.)*shift, 0.)
    delta = gaussian_filter(delta, (.5, .9), mode="nearest")
    moved = xyz.copy()
    moved[frame] += axes*delta[frame, None]
    use = frame & (expit(score[..., 0]) >= threshold)
    return moved, refit_surface._anchored(front_consensus._connected(moved, use))
