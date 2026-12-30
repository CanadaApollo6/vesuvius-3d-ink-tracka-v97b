"""Gather CT samples relative to a proposed sheet without access to a reference."""
import numpy as np

from . import refit_ct


def lattice(xyz):
    """Use the advance and lateral derivatives of the supplied, unmasked extension."""
    xyz = np.asarray(xyz, dtype=float)
    if (xyz.ndim != 3 or xyz.shape[2] != 3 or xyz.shape[0] < 2 or xyz.shape[1] < 2
            or not np.isfinite(xyz).all() or (xyz < 0).any()):
        raise ValueError("Expected an unmasked extension in native XYZ")
    advance, lateral = np.gradient(xyz, axis=(0, 1))
    normal = np.cross(advance, lateral)
    valid = np.linalg.norm(normal, axis=-1) > 1.e-8
    valid[0] = False
    return valid, refit_ct.frames(xyz[valid], advance[valid], normal[valid])


def windows(volume, frames):
    """Return CT for oriented boxes from a level with native ZYX read_region."""
    if not len(frames):
        return np.empty((0, 41, 9, 9), np.uint8)
    reach = np.einsum("i,nij->nj", [12., 12., 20.], abs(frames[:, 1:]))
    lo = np.floor((frames[:, 0]-reach).min(axis=0)).astype(int)
    hi = np.ceil((frames[:, 0]+reach).max(axis=0)).astype(int)
    size = (hi-lo+1)[::-1]
    if (lo < 0).any() or (hi[::-1] >= volume.shape).any():
        raise ValueError("Oriented CT box outside scan")
    block = np.asarray(volume.read_region(lo[::-1], size))
    if block.shape != tuple(size) or block.dtype != np.uint8:
        raise ValueError("Incomplete CT window")
    return refit_ct.sample(block, lo, frames)


def sections(volume, xyz):
    """Return only requested frames, with indexes back into the proposal."""
    mask, f = lattice(xyz)
    # Limit each read to a short run of adjacent lanes in one row.
    row, col = np.nonzero(mask)
    blocks = np.flatnonzero(np.diff(row*mask.shape[1]+col//16)) + 1
    data = np.concatenate([windows(volume, a) for a in np.split(f, blocks)])
    return mask, f[:, 3], data
