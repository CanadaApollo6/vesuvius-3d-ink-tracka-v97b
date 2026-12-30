"""Use agreement with a second CT trace to select vertices of a Villa sheet front."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label

from . import render, retrace


@dataclass
class Consensus:
    """XYZ estimates and their support. Only vertices with keep=True belong in the mesh."""

    xyz: np.ndarray
    keep: np.ndarray
    distance: np.ndarray
    cosine: np.ndarray

    def masked(self):
        return np.where(self.keep[..., None], self.xyz, -1.).astype(np.float32)


def _match(p, other):
    # Twenty is the nominal row pitch of both traces. Interpolate on the denser
    # trace in physical space, independently of column spacing and lateral drift.
    grid = retrace.Grid(other, 20., normal=np.zeros_like(other))
    hit = grid._project(p.reshape(-1, 3), 8., 1.e9)
    shape = p.shape[:2]
    distance = hit.distance.reshape(shape)
    cosine = np.zeros(shape)
    point = p.copy()
    good = np.isfinite(distance)
    if good.any():
        uv = hit.xy.reshape(p.shape[:2]+(2,))[good] / grid.pitch
        ij = np.clip(np.floor(uv).astype(int), 0, np.array(other.shape[:2][::-1])-2)
        u, v = (uv-ij).T[:, :, None]
        a, b, c, d = retrace._corners(other, ij).transpose(1, 0, 2)
        tangent = (1-v)*(b-a) + v*(d-c)
        forward = (1-u)*(c-a) + u*(d-b)
        n = retrace._unit(np.cross(forward, tangent))
        source = retrace._unit(np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1)))
        cosine[good] = (source[good]*n).sum(-1)
        point[good] = hit.xyz.reshape(p.shape)[good]
    return point, distance, cosine


def _connected(xyz, valid):
    """Reject a bad face at its advancing edge, then keep the seed component."""
    q = render._quads(xyz, 20.)[0]
    a, b, c, d = xyz[:-1, :-1], xyz[:-1, 1:], xyz[1:, :-1], xyz[1:, 1:]
    n = retrace._unit(np.cross((c-a)+(d-b), (b-a)+(d-c)))
    area = np.minimum.reduce([(np.cross(x, y)*n).sum(-1) for x in (c-a, d-b) for y in (b-a, d-c)])
    bad = (area <= 0) | ~q
    keep = valid.copy()
    keep[1:, :-1] &= ~bad
    keep[1:, 1:] &= ~bad
    keep[0] = True
    components, _ = label(keep)
    return components == components[0, 0]


def combine(rows, confidence, local):
    """Combine two unmasked predictions from the same seven points and directions.

    Supply Villa's rows and confidence at trace threshold 0.10 and the 6-voxel
    local front, both including row zero. Inputs must be in native XYZ coordinates.
    A missing prediction is represented by stopping, never by a zero-filled row.
    """
    p, other = np.asarray(rows, float), np.asarray(local, float)
    conf = np.asarray(confidence, float)
    for grid, width in ((p, 37), (other, 61)):
        if (grid.ndim != 3 or grid.shape[1:] != (width, 3) or not 1 <= len(grid) <= 13
                or not np.isfinite(grid).all() or (grid < 0).any()):
            raise ValueError("Invalid native front")
    if conf.shape != p.shape[:2] or not ((conf >= 0) & (conf <= 1)).all():
        raise ValueError("Invalid confidence array")
    if np.max(np.linalg.norm(p[0, ::6] - other[0, ::10], axis=1)) > .01:
        raise ValueError("Different starting points")
    if min(len(p), len(other)) < 2:
        seed = p[:1]
        shape = seed.shape[:2]
        return Consensus(seed.copy(), np.ones(shape, bool), np.full(shape, np.inf), np.zeros(shape))
    hit, d, dot = _match(p, other)
    use = (d < 3.5) & (dot > .8) & (conf > .15)
    # Bound the adjustment and leave the original seed untouched.
    xyz = p + .6*(hit-p)*np.exp(-(d[..., None]/5)**2)*(dot[..., None] > .8)
    xyz[0] = p[0]
    return Consensus(xyz, _connected(xyz, use), d, dot)
