"""Integrate a local sheet in the half-resolution voxel frame.

The six independent components of the structure tensor encode an unoriented
normal. Power iteration starting with the last normal preserves the sign.
Each step transports both grid directions together. The correction is a
local center of mass in a thin slab, so a close neighboring sheet should
not draw the grid through the gap.
"""

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit, prange
from scipy.ndimage import gaussian_filter


@njit(cache=True, inline="always")
def storage(vol):
    # Pass only arrays and scalars into prange. The parallel loop ABI cannot
    # pass a PackedMask with its nested logical shape to a worker.
    # A singleton final dimension distinguishes packed bytes at compile
    # time, so neither kernel needs a runtime branch for each voxel.
    if hasattr(vol, "bits"):
        return vol.bits[:, :, :, None]
    return vol


@njit(cache=True)
def _value(data, z, y, x):
    if data.ndim == 4:
        byte = data[z, y, x // 8, 0]
        return np.uint8(((byte >> (x % 8)) & 1) * 255)
    return data[z, y, x]


@njit(cache=True, inline="always")
def vec(x, y, z):
    a = np.empty(3, np.float64)
    a[0] = x
    a[1] = y
    a[2] = z
    return a


@njit(cache=True, inline="always")
def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@njit(cache=True, inline="always")
def unit(a):
    return a / math.sqrt(max(dot(a, a), 1e-12))


@njit(cache=True, inline="always")
def cross(a, b):
    return vec(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


@njit(cache=True)
def rotate(t, n, N):
    return t - (dot(t, N) / (1.0 + max(dot(n, N), 0.0))) * (n + N)


@njit(cache=True, parallel=True)
def block_tensor(vol, k=4):
    z, y, x = vol.shape
    data = storage(vol)
    nz = z // k
    ny = y // k
    nx = x // k
    out = np.zeros((nz, ny, nx, 6), np.float32)
    for i in prange(nz):
        for j in range(ny):
            for b in range(nx):
                xx = xy = xz = yy = yz = zz = 0.0
                for p in range(max(1, i * k), min(i * k + k, z - 1), 2):
                    for q in range(max(1, j * k), min(j * k + k, y - 1), 2):
                        for r in range(max(1, b * k), min(b * k + k, x - 1), 2):
                            u = float(_value(data, p, q, r + 1)) - float(_value(data, p, q, r - 1))
                            v = float(_value(data, p, q + 1, r)) - float(_value(data, p, q - 1, r))
                            w = float(_value(data, p + 1, q, r)) - float(_value(data, p - 1, q, r))
                            xx += u * u
                            xy += u * v
                            xz += u * w
                            yy += v * v
                            yz += v * w
                            zz += w * w
                out[i, j, b, 0] = xx
                out[i, j, b, 1] = xy
                out[i, j, b, 2] = xz
                out[i, j, b, 3] = yy
                out[i, j, b, 4] = yz
                out[i, j, b, 5] = zz
    return out


def tensor(buf, k=6, sigma=1.35, workers=4):
    field = block_tensor(buf, k)

    def smooth(i):
        layer = np.ascontiguousarray(field[..., i])
        gaussian_filter(layer, sigma, output=layer, truncate=2.5)
        field[..., i] = layer

    with ThreadPoolExecutor(min(workers, 6)) as pool:
        list(pool.map(smooth, range(6)))
    return field


@njit(cache=True)
def guide(a, k, p, n):
    z = (p[2] + 1.0) / k - 0.5
    y = (p[1] + 1.0) / k - 0.5
    x = (p[0] + 1.0) / k - 0.5
    i = int(z)
    j = int(y)
    ix = int(x)
    if (
        x < 0
        or y < 0
        or z < 0
        or i + 1 >= a.shape[0]
        or j + 1 >= a.shape[1]
        or ix + 1 >= a.shape[2]
    ):
        return n, 0.0
    x -= ix
    y -= j
    z -= i
    xx = xy = xz = yy = yz = zz = 0.0
    for dz in range(2):
        for dy in range(2):
            t = (z if dz else 1.0 - z) * (y if dy else 1.0 - y)
            s1 = a[i + dz, j + dy, ix]
            s2 = a[i + dz, j + dy, ix + 1]
            wt = t * x
            wt0 = t - wt
            xx += s1[0] * wt0 + s2[0] * wt
            xy += s1[1] * wt0 + s2[1] * wt
            xz += s1[2] * wt0 + s2[2] * wt
            yy += s1[3] * wt0 + s2[3] * wt
            yz += s1[4] * wt0 + s2[4] * wt
            zz += s1[5] * wt0 + s2[5] * wt
    s = xx + yy + zz
    if s < 0.001:
        return n, 0.0
    nx, ny, nz = n
    for _ in range(4):
        nu = xx * nx + xy * ny + xz * nz
        nv = xy * nx + yy * ny + yz * nz
        nw = xz * nx + yz * ny + zz * nz
        length = math.sqrt(nu * nu + nv * nv + nw * nw)
        if length < 0.0001:
            return n, 0.0
        nx = nu / length
        ny = nv / length
        nz = nw / length
    return vec(nx, ny, nz), length / s


@njit(cache=True)
def correction(vol, p, n, gate, r):
    return center_mass(storage(vol), vol.shape[2], p, n, gate, r)


@njit(cache=True)
def center_mass(vol, width, p, n, gate, r):
    if min(p) < r or p[0] >= width - r or p[1] >= vol.shape[1] - r or p[2] >= vol.shape[0] - r:
        return 0.0, 0.0
    # weighted center wrt normal of local layer using limited support
    ix = round(p[0])
    iy = round(p[1])
    iz = round(p[2])
    if (
        ix < r
        or iy < r
        or iz < r
        or ix + r >= width
        or iy + r >= vol.shape[1]
        or iz + r >= vol.shape[0]
    ):
        return 0.0, 0.0
    mass = 0.0
    d1 = 0.0
    d2 = 0.0
    rr = (r + 0.01) ** 2
    for z in range(iz - r, iz + r + 1):
        dz = z - p[2]
        for y in range(iy - r, iy + r + 1):
            dy = y - p[1]
            c = n[2] * dz + n[1] * dy
            f = rr - dz * dz - dy * dy
            if f <= 0:
                continue
            for x in range(ix - r, ix + r + 1):
                a = _value(vol, z, y, x)
                if a < 32:
                    continue
                dx = x - p[0]
                if f <= dx * dx:
                    continue
                t = c + n[0] * dx
                if abs(t) > gate:
                    continue
                m = a * (f - dx * dx + t * t) * min(1.0, gate - abs(t))
                mass += m
                d1 += m * t
                d2 += m * t * t
    if mass < 1:
        return 0.0, 0.0
    d = d1 / mass
    var = d2 / mass - d * d
    q = min(1.0, mass / (255 * rr**2 * 1.5)) * min(1.0, max(0.0, 1.9 - 1.15 * var))
    return d, q


@njit(cache=True)
def advance(vol, t, k, f, r, c, sy, sx, step, wx, wy, gate, blend):
    p = vec(0.0, 0.0, 0.0)
    n = vec(0.0, 0.0, 0.0)
    u = vec(0.0, 0.0, 0.0)
    w = 0.0
    conf = 0.0
    for a in range(2):
        dx = sx if a == 0 else 0
        dy = sy if a == 1 else 0
        if dx == 0 and dy == 0:
            continue
        old = f[r - dy, c - dx]
        if old[9] <= 0:
            continue
        base = old[:3]
        bn = old[3:6]
        bu = old[6:9]
        delta = bu * (step * dx) + cross(bn, bu) * (step * dy)
        wt = (0.25 + old[9] * 0.75) * (wx if a == 0 else wy)
        mid = base + 0.5 * delta
        nm, coh = guide(t, k, mid, bn)
        if coh > 0.49 and dot(nm, bn) > 0.6:
            delta = rotate(delta, bn, nm)
        p += (base + delta) * wt
        n += bn * wt
        u += bu * wt
        w += wt
        conf += old[9] * wt
    if w == 0:
        return
    n = unit(n)
    p /= w
    if min(p) < 5 or p[0] > vol.shape[2] - 6 or p[1] > vol.shape[1] - 6 or p[2] > vol.shape[0] - 6:
        return
    n2, coh = guide(t, k, p, n)
    strength = max(0.0, min(1.0, (coh - 0.38) * 7.0))
    if dot(n2, n) < 0.72:
        strength *= 0.1
    n2 = unit(n2 * strength + n * (1.0 - strength))
    corr, q = correction(vol, p, n2, gate, 4)
    if q > 0.03:
        p = p + n2 * min(1.55, max(-1.55, corr * blend * min(1.0, q * 3.0)))
        if abs(corr) > 0.55:
            corr, q = correction(vol, p, n2, gate, 4)
            p = p + n2 * corr * min(1.0, q * 2.0)
    conf = 0.8 * conf / w + 0.2 * max(q, strength * 0.45)
    if conf < 0.03:
        return
    nu = rotate(unit(u - n * dot(u, n)), n, n2)
    row = f[r, c]
    row[:3] = p
    row[3:6] = n2
    row[6:9] = nu
    row[9] = conf
    row[10] = q
    row[11] = coh


@njit(cache=True)
def march(vol, t, k, p, n, h, w, step, gate=2.7, blend=1.3, power=0.5):
    """Propagate from the center along axes, then fill each quadrant.

    Vertex state is position (0:3), normal (3:6), first tangent (6:9),
    propagated confidence, local peak quality and tensor coherence.
    """
    f = np.zeros((h * 2 + 1, w * 2 + 1, 12))
    n, _coh = guide(t, k, p, n)
    for j in range(4):
        if (
            min(p) < 5
            or p[0] > vol.shape[2] - 6
            or p[1] > vol.shape[1] - 6
            or p[2] > vol.shape[0] - 6
        ):
            return f
        d, _q = correction(vol, p, n, gate, 4)
        p = p + n * d
    n, _coh = guide(t, k, p, n)
    u = unit(vec(-n[1], n[0], 0.0))
    if dot(u, u) < 0.5:
        return f
    f[h, w, :3] = p
    f[h, w, 3:6] = n
    f[h, w, 6:9] = u
    f[h, w, 9:] = 1.0
    for j in range(1, h + 1):
        for sy in [1, -1]:
            advance(vol, t, k, f, h + sy * j, w, sy, 0, step, 1.0, 1.0, gate, blend)
    for i in range(1, w + 1):
        for sx in [1, -1]:
            advance(vol, t, k, f, h, w + sx * i, 0, sx, step, 1.0, 1.0, gate, blend)
    for sy in [1, -1]:
        for sx in [1, -1]:
            for j in range(1, h + 1):
                for i in range(1, w + 1):
                    advance(
                        vol,
                        t,
                        k,
                        f,
                        h + sy * j,
                        w + sx * i,
                        sy,
                        sx,
                        step,
                        i**power,
                        j**power,
                        gate,
                        blend,
                    )
    return f
