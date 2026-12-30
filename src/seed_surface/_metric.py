"""Metric regularization and intrinsic flattening on a rectangular grid.

In both solves, the free-boundary Laplacian is diagonal in a cosine basis.
The first solve balances sheet normals, surface support and metric in 3D.
The second moves only the UV coordinates. Rasterization uses barycentric
interpolation on valid, positively oriented triangles.
"""

import math

import cv2 as cv
import numpy as np
from numba import njit, prange
from scipy import ndimage as ndi
from scipy.fft import dctn, idctn

from ._field import center_mass, guide, storage


def magnitude(x):
    return np.sqrt((x * x).sum(-1, keepdims=True))


def normalize(x):
    return x / np.maximum(1e-7, magnitude(x))


def inner(x, n):
    return (x * n).sum(-1, keepdims=True)


def gauss(x, s):
    return cv.GaussianBlur(x, (0, 0), s, borderType=cv.BORDER_REPLICATE) if s > 0 else x


def gradients(pos):
    u = np.gradient(pos, axis=1)
    v = np.gradient(pos, axis=0)
    return u, v


def smooth_frame(pos, sigma, direction, alignment=0.7):
    # Average along approximate parallel transport. Lift the normal using the guide.
    x = gauss(pos, sigma)
    u, v = gradients(x)
    n = normalize(np.cross(u, v))
    sign = inner(n, direction)
    n = normalize(direction * alignment + n * (1 - alignment) * np.clip(sign / 0.5, 0, 1))
    uu = normalize(u + np.cross(v, n) - n * inner(u, n))
    vv = np.cross(n, uu)
    return uu, vv, n


def poisson(residual, lam, workers):
    h, w = residual.shape[:2]
    diag = (
        lam
        + 2
        - 2 * np.cos(np.pi * np.arange(h, dtype="f") / h)[:, None]
        + 2
        - 2 * np.cos(np.pi * np.arange(w, dtype="f") / w)[None, :]
    )
    f = dctn(residual, axes=(0, 1), norm="ortho", workers=workers)
    f /= np.maximum(diag[:, :, None], 0.00001)
    return idctn(f, axes=(0, 1), norm="ortho", workers=workers)


def project(pos, dx, dy, lam, workers):
    d = dx - (pos[:, 1:] - pos[:, :-1])
    e = dy - (pos[1:] - pos[:-1])
    r = np.zeros_like(pos)
    r[:, 1:] += d
    r[:, :-1] -= d
    r[1:] += e
    r[:-1] -= e
    return poisson(r, lam, workers)


@njit(cache=True, parallel=True)
def sample_guides(a, k, p, old):
    out = old.copy()
    co = np.empty((p.shape[0], p.shape[1], 1), np.float32)
    for i in prange(p.shape[0]):
        for j in range(p.shape[1]):
            b = old[i, j].astype(np.float64)
            u, val = guide(a, k, p[i, j], b)
            out[i, j, :] = u
            co[i, j, 0] = val
    return out, co


@njit(cache=True, parallel=True)
def center_field(buf, p, n, gate, r):
    nz, ny, nx = buf.shape
    data = storage(buf)
    d = np.empty((p.shape[0], p.shape[1], 1), np.float32)
    wt = np.empty_like(d)
    for i in prange(p.shape[0]):
        for j in range(p.shape[1]):
            pt = p[i, j]
            if min(pt) > 6 and pt[0] < nx - 6 and pt[1] < ny - 6 and pt[2] < nz - 6:
                dist, conf = center_mass(data, nx, pt, n[i, j], gate, r)
            else:
                dist = 0.0
                conf = 0.0
            d[i, j, 0] = dist
            wt[i, j, 0] = conf
    return d, wt


def relax(volume, field, state, step, workers, k=6):
    """Alternate local frame estimates with a regularized Poisson solve."""
    valid = state[:, :, 9] > 0
    distance, nearest = ndi.distance_transform_edt(~valid, return_indices=True)
    mask = ndi.binary_closing(np.pad(valid, 9), np.ones((11, 11), bool))[9:-9, 9:-9]
    mask &= distance <= 7
    pos = gauss(state[tuple(nearest)][:, :, :3].astype("f"), 1.0)
    normals = normalize(state[tuple(nearest)][:, :, 3:6].astype("f"))
    # Radius, screening term, guide weight and iterations for each pass.
    schedule = (
        (1.7, 0.008, 0.9, 5),
        (0.9, 0.025, 0.73, 6),
        (0.53, 0.015, 0.56, 6),
        (0.4, 0.05, 0.24, 5),
    )
    for stage, (radius, lam, align, iters) in enumerate(schedule):
        for i in range(iters):
            est, coherence = sample_guides(field, k, pos, normals)
            trust = np.clip((coherence - 0.43) / 0.22, 0.0, 1)
            normals = normalize(est * trust + normals * (1 - trust))
            u, v, n = smooth_frame(pos, radius, normals, align)
            dx = step * 0.5 * (u[:, 1:] + u[:, :-1])
            dy = step * 0.5 * (v[1:] + v[:-1])
            delta = project(pos, dx, dy, lam, workers)
            depth = inner(delta, n)
            tangent = delta - depth * n
            rate = np.minimum(1.0, (step * 1.2) / np.maximum(magnitude(tangent), 0.01))
            pos += 0.84 * (tangent * rate + n * np.clip(depth, -0.9, 0.9))
            if stage < 3 or i % 2 == 0:
                distance, weight = center_field(volume, pos, n, 3.25, 4)
                pos += n * np.clip(distance * 0.45 * np.minimum(1.0, weight * 2.0), -1.6, 1.6)
            pos += 0.23 * (gauss(pos, 0.75) - pos)
    return pos, normals, mask


def diff(g):
    dx = g[:, 1:] - g[:, :-1]
    dy = g[1:] - g[:-1]
    return dx, dy


def center(g):
    return 0.25 * (g[1:, 1:] + g[1:, :-1] + g[:-1, 1:] + g[:-1, :-1])


def jacob(g, scale=1.0):
    dx, dy = diff(g)
    return ((dx[1:] + dx[:-1]) * (0.5 / scale), (dy[:, 1:] + dy[:, :-1]) * (0.5 / scale))


def metrics(dx, dy):
    a = inner(dx, dx)
    b = inner(dx, dy)
    c = inner(dy, dy)
    area = np.sqrt(np.maximum(a * c - b * b, 0.0))
    top = np.sqrt(np.maximum(a + c + 2 * area, 1.0e-8))
    return (a + area) / top, b / top, (c + area) / top


def stats(g, pitch=10):
    u, v = jacob(g, pitch)
    a, b, c = metrics(u, v)
    d = np.sqrt((a - c) ** 2 + 4 * b * b)
    high = 0.5 * (a + c + d)
    low = 0.5 * (a + c - d)
    norm = np.cross(u, v)
    stretch = np.maximum(np.abs(high - 1), np.abs(low - 1))[..., 0]
    err = np.maximum(np.abs(magnitude(u) - 1), np.abs(magnitude(v) - 1))[..., 0]
    area = magnitude(norm)[..., 0]
    return norm, stretch, err, area, low[..., 0], high[..., 0]


def support(g):
    return center((g[:, :, 0] > 0).astype("f")) > 0.99


def incident_component(cells, anchor, *, allow_adjacent=False):
    """Prefer quads touching the vertex, optionally accepting a one-pixel inset."""
    row, col = anchor
    labels, _ = ndi.label(cells)
    touching = labels[max(0, row - 1) : row + 1, max(0, col - 1) : col + 1]
    if allow_adjacent and not touching.any():
        touching = labels[max(0, row - 2) : row + 2, max(0, col - 2) : col + 2]
    possible = np.unique(touching[touching > 0])
    if not possible.size:
        raise ValueError("No continuous patch through the seed")
    sizes = np.bincount(labels.ravel())
    return labels == possible[np.argmax(sizes[possible])]


def clean(
    g,
    pitch,
    nref=None,
    limit=(0.42, 1.77),
    anchor=None,
):
    # Exclude unreliable triangles before flattening, keep only the seed component
    normal, _, _, _, lo, hi = stats(g, pitch)
    v = support(g)
    q = (lo > limit[0]) & (hi < limit[1]) & v
    n = normalize(normal)
    if nref is None:
        nref = normalize(gauss(n * v[..., None], 2.2))
    elif nref.shape == g.shape:
        nref = normalize(center(nref))
    q &= inner(nref, n)[:, :, 0] > 0.68
    xx, yy = diff(g / pitch)
    for x, y in (
        (xx[1:], yy[:, 1:]),
        (xx[:-1], yy[:, :-1]),
        (xx[1:], yy[:, :-1]),
        (xx[:-1], yy[:, 1:]),
    ):
        q &= inner(np.cross(x, y), nref)[:, :, 0] > 0.19
    q = ndi.binary_opening(np.pad(q, 2, "edge"), iterations=2)[2:-2, 2:-2]
    if anchor is not None:
        return incident_component(q, anchor)
    lab, n = ndi.label(q)
    if not n:
        return np.zeros_like(q)
    h, w = q.shape
    row, col = h // 2, w // 2
    chosen = lab[row, col]
    if not chosen:
        rows, cols = np.where(q)
        key = np.argmin((rows - row) ** 2 + (cols - col) ** 2)
        chosen = lab[rows[key], cols[key]]
    q = lab == chosen
    return q


def rotation(u, v, a, b, c):
    ca = u[:, :, 0:1] * a + (u[:, :, 1:] + v[:, :, 0:1]) * b + v[:, :, 1:] * c
    sa = u[:, :, 1:] * a + (v[:, :, 1:] - u[:, :, 0:1]) * b - v[:, :, 0:1] * c
    d = np.maximum(np.sqrt(ca * ca + sa * sa), 1.0e-6)
    return ca / d, sa / d


def uv_fit(g, pitch, q, workers, iters=28, lam=0.001, th=0.26, anchor=None):
    # The metric specifies two local edge displacements. Drop the unknown rotation with a polar step.
    u0, v0 = jacob(g, pitch)
    a, b, c = [np.ascontiguousarray(x, np.float32) for x in metrics(u0, v0)]
    a = np.where(q[..., None], a, 1.0)
    b = np.where(q[..., None], b, 0.0)
    c = np.where(q[..., None], c, 1.0)
    err = np.sqrt((a - 1) ** 2 + 2 * b * b + (c - 1) ** 2)
    weight = q[..., None].astype("f") * np.minimum(1.0, th / np.maximum(err, 1.0e-4))
    wx = 0.5 * (np.pad(weight, ((1, 0), (0, 0), (0, 0))) + np.pad(weight, ((0, 1), (0, 0), (0, 0))))
    wy = 0.5 * (np.pad(weight, ((0, 0), (1, 0), (0, 0))) + np.pad(weight, ((0, 0), (0, 1), (0, 0))))
    grid = np.indices(g.shape[:2], dtype=np.float32)[::-1].transpose(1, 2, 0).copy()
    uv = grid.copy()
    for _ in range(iters):
        dx, dy = diff(uv)
        co, si = rotation((dx[1:] + dx[:-1]) * 0.5, (dy[:, 1:] + dy[:, :-1]) * 0.5, a, b, c)
        u = np.concatenate([co * a - si * b, si * a + co * b], 2) * weight * 0.5
        v = np.concatenate([co * b - si * c, si * b + co * c], 2) * weight * 0.5
        tx = dx * (1.0 - wx)
        tx[1:] += u
        tx[:-1] += u
        ty = dy * (1.0 - wy)
        ty[:, 1:] += v
        ty[:, :-1] += v
        uv += project(uv, tx, ty, lam, workers)
    k = (len(uv) // 2, uv.shape[1] // 2) if anchor is None else anchor
    uv += grid[k] - uv[k]
    if anchor is not None:
        # Cancellation can leave an edge click just outside ceil/floor bounds.
        uv[k] = grid[k]
    return uv


@njit(cache=True)
def remap(g, uv, valid):
    out = np.full_like(g, -1)
    ambiguous = np.zeros(g.shape[:2], np.bool_)
    h, w = valid.shape
    for i in range(h):
        for j in range(w):
            if not valid[i, j]:
                continue
            for corner in (0, 1):
                sx = 1 - corner
                p = uv[i + corner, j + corner]
                q = uv[i + corner, j + sx]
                r = uv[i + sx, j + corner]
                ax = q[0] - p[0]
                ay = q[1] - p[1]
                bx = r[0] - p[0]
                by = r[1] - p[1]
                jac = ax * by - ay * bx
                if jac < 0.1 or jac > 4:
                    continue
                y0 = max(0, math.ceil(min(p[1], q[1], r[1])))
                y1 = min(h, math.floor(max(p[1], q[1], r[1])))
                x0 = max(0, math.ceil(min(p[0], q[0], r[0])))
                x1 = min(w, math.floor(max(p[0], q[0], r[0])))
                for y in range(y0, y1 + 1):
                    for x in range(x0, x1 + 1):
                        u = ((x - p[0]) * by - (y - p[1]) * bx) / jac
                        v = ((y - p[1]) * ax - (x - p[0]) * ay) / jac
                        if min(u, v, 1.0 - u - v) < -1.0e-6:
                            continue
                        # Adjacent triangles may share an edge. A distant
                        # preimage of the same pixel indicates a UV overlap.
                        assigned = out[y, x, 0] >= 0
                        for d in range(3):
                            previous = out[y, x, d]
                            out[y, x, d] = (
                                (1.0 - u - v) * g[i + corner, j + corner, d]
                                + u * g[i + corner, j + sx, d]
                                + v * g[i + sx, j + corner, d]
                            )
                            if assigned and abs(out[y, x, d] - previous) > 0.05:
                                ambiguous[y, x] = True
    for i in range(h + 1):
        for j in range(w + 1):
            if ambiguous[i, j]:
                out[i, j, :] = -1
    return out


def flatten(g, pitch, normals, workers):
    cells = clean(g, pitch, normals)
    if not np.any(cells):
        raise ValueError("No connected surface with reliable geometry at this seed")
    uv = uv_fit(g, pitch, cells, workers)
    result = remap(g, uv, cells)
    return result
