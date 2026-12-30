"""Local finite differences and zero-mean, preconditioned least squares.

Arrays follow ZYX order. The scalar depends only on differences. The
DCT diagonalizes the seven-point Laplacian with free (Neumann) edges.
Suppress its constant mode to fix the arbitrary offset of each block.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange
from scipy import fft
from scipy import ndimage as ndi


@njit(cache=True, parallel=True)
def gather(px, py, gm, y0, x0, cy, cx):
    st, step = 2, 8
    s, r, c = [v // st for v in px.shape]
    out = np.empty((4, s, r, c), np.float32)
    for iz in prange(s):
        for iy in range(r):
            dy = iy * step + y0 - cy[iz]
            for ix in range(c):
                dx = ix * step + x0 - cx[iz]
                uz = uy = ux = 0.0
                total = 0.0
                den = 0.0
                for k in range(iz * st, (iz + 1) * st):
                    for j in range(iy * st, (iy + 1) * st):
                        for i in range(ix * st, (ix + 1) * st):
                            if (px[k, j, i] == 0 and py[k, j, i] == 0) or gm[k, j, i] == 0:
                                continue
                            u = (float(px[k, j, i]) - 128.0) / 127
                            v = (float(py[k, j, i]) - 128.0) / 127
                            w = math.sqrt(max(0.0, 1 - u * u - v * v))
                            sign = (u * ux + v * uy + w * uz) if den > 0 else (u * dx + v * dy)
                            if sign < 0:
                                u = -u
                                v = -v
                                w = -w
                            ux += u
                            uy += v
                            uz += w
                            den += 1
                            total += float(gm[k, j, i])
                norm = math.sqrt(uz * uz + uy * uy + ux * ux)
                den = max(1, den)
                norm = max(1e-6, norm)
                sg = 1 if ux * dx + uy * dy >= 0 else -1
                out[0, iz, iy, ix] = sg * uz / norm
                out[1, iz, iy, ix] = sg * uy / norm
                out[2, iz, iy, ix] = sg * ux / norm
                out[3, iz, iy, ix] = total / den * 0.001 * step
    return out


def diffangle(theta):
    a = np.empty((3,) + theta.shape, "f")
    for j in range(3):
        q = np.roll(theta, -1, j) - theta
        q -= np.rint(q)
        lo = [slice(None)] * 3
        lo[j] = -1
        q[tuple(lo)] = 0
        a[j] = q
    return a


def orient(n, scales=(3, 2, 1)):
    f = n[:3]
    for s in scales:
        local = np.zeros(n.shape[1:], "f")
        for a in f:
            local += a * ndi.gaussian_filter(a * np.minimum(n[3], 1.0), s)
        rev = local < 0
        f[:, rev] *= -1


def invlap(shape):
    def diff(n):
        return 2 - 2 * np.cos(np.pi * np.arange(n, dtype="d") / n)

    d = (
        diff(shape[0])[:, None, None]
        + diff(shape[1])[None, :, None]
        + diff(shape[2])[None, None, :]
    )
    d[0, 0, 0] = 1
    a = (1 / d).astype("f")
    a[0, 0, 0] = 0
    return a


@njit(cache=True)
def grad(v, n, ang, lam, rhs):
    # Both endpoints contribute to each edge. Keep this loop serial.
    # M=I-(1-lambda)*nn^T. Include both forward and reverse stencils.
    s, r, c = v.shape
    out = np.zeros_like(n[:3])
    for iz in range(s):
        for iy in range(r):
            for ix in range(c):
                for sign in (1, -1):
                    z = iz + sign
                    y = iy + sign
                    x = ix + sign
                    nz = n[0, iz, iy, ix]
                    ny = n[1, iz, iy, ix]
                    nx = n[2, iz, iy, ix]
                    center = v[iz, iy, ix]
                    gz = gy = gx = 0.0
                    z0 = iz if sign > 0 else z
                    y0 = iy if sign > 0 else y
                    x0 = ix if sign > 0 else x
                    if z >= 0 and z < s:
                        gz = (v[z, iy, ix] - center) * sign
                    if y >= 0 and y < r:
                        gy = (v[iz, y, ix] - center) * sign
                    if x >= 0 and x < c:
                        gx = (v[iz, iy, x] - center) * sign
                    den = n[3, iz, iy, ix]
                    if rhs:
                        if z >= 0 and z < s:
                            gz = ang[0, z0, iy, ix] + den * nz
                        if y >= 0 and y < r:
                            gy = ang[1, iz, y0, ix] + den * ny
                        if x >= 0 and x < c:
                            gx = ang[2, iz, iy, x0] + den * nx
                    q = (gz * nz + gy * ny + gx * nx) * (1 - lam)
                    w = 0.5 if den > 0 else 0.025
                    if z >= 0 and z < s:
                        out[0, z0, iy, ix] += (gz - q * nz) * w
                    if y >= 0 and y < r:
                        out[1, iz, y0, ix] += (gy - q * ny) * w
                    if x >= 0 and x < c:
                        out[2, iz, iy, x0] += (gx - q * nx) * w
    return out


def div(g):
    out = -(g[0] + g[1] + g[2])
    out[1:] += g[0, :-1]
    out[:, 1:] += g[1, :, :-1]
    out[:, :, 1:] += g[2, :, :, :-1]
    return out


@njit(cache=True, parallel=True)
def filt(data, x, cx, cy, sense):
    z0, y0, x0 = 2, 2, 2
    stride, step, scale = 4, 8, 2
    s, r, c = x.shape
    out = np.zeros((2, s, r, c), "f4")
    for j in prange(s):
        for k in range(r):
            for i in range(c):
                wre = wim = 0.0
                for h in range(j * stride, (j + 1) * stride):
                    z = (h * scale - z0) / step
                    az = min(max(0, int(z)), s - 2)
                    fz = z - az
                    for b in range(k * stride, (k + 1) * stride):
                        y = (b * scale - y0) / step
                        ay = min(max(0, int(y)), r - 2)
                        fy = y - ay
                        dy = b * scale - cy[h]
                        for a in range(i * stride, (i + 1) * stride):
                            u = (a * scale - x0) / step
                            ax = min(max(0, int(u)), c - 2)
                            fx = u - ax
                            t0 = (1 - fx) * x[az, ay, ax] + fx * x[az, ay, ax + 1]
                            t1 = (1 - fx) * x[az, ay + 1, ax] + fx * x[az, ay + 1, ax + 1]
                            t2 = (1 - fx) * x[az + 1, ay, ax] + fx * x[az + 1, ay, ax + 1]
                            t3 = (1 - fx) * x[az + 1, ay + 1, ax] + fx * x[az + 1, ay + 1, ax + 1]
                            f = (1 - fz) * ((1 - fy) * t0 + fy * t1) + fz * (
                                (1 - fy) * t2 + fy * t3
                            )
                            angle = sense * math.atan2(dy, a * scale - cx[h])
                            phi = math.pi * 2 * f - angle
                            v = (float(data[h, b, a]) - 128) / 127
                            wre += math.cos(phi) * v
                            wim += math.sin(phi) * v
                out[0, j, k, i] = wre / (stride**3)
                out[1, j, k, i] = wim / (stride**3)
    return out


@njit(cache=True, parallel=True)
def dotgrad(x, w):
    s, r, c = x.shape
    y = np.zeros_like(x)
    for k in prange(s):
        for j in range(r):
            for i in range(c):
                a = 0.0
                u = x[k, j, i]
                if k + 1 < s:
                    a += (u - x[k + 1, j, i]) * w[0, k, j, i]
                if k > 0:
                    a += (u - x[k - 1, j, i]) * w[0, k - 1, j, i]
                if j + 1 < r:
                    a += (u - x[k, j + 1, i]) * w[1, k, j, i]
                if j > 0:
                    a += (u - x[k, j - 1, i]) * w[1, k, j - 1, i]
                if i + 1 < c:
                    a += (u - x[k, j, i + 1]) * w[2, k, j, i]
                if i > 0:
                    a += (u - x[k, j, i - 1]) * w[2, k, j, i - 1]
                y[k, j, i] = a
    return y


@njit(cache=True, parallel=True)
def within(raw, groups, w):
    y = np.empty_like(raw)
    for i in prange(len(groups) - 1):
        a = groups[i]
        b = groups[i + 1]
        total = val = 0.0
        for j in range(a, b):
            total += w[j]
            val += w[j] * raw[j]
        target = val / max(1.0e-9, total)
        for j in range(a, b):
            y[j] = (raw[j] - target) * w[j]
    return y


@njit(cache=True, parallel=True)
def laplacian(x):
    s, r, c = x.shape
    y = np.empty_like(x)
    for k in prange(s):
        for j in range(r):
            for i in range(c):
                u = x[k, j, i]
                v = 0.0
                if k > 0:
                    v += u - x[k - 1, j, i]
                if k + 1 < s:
                    v += u - x[k + 1, j, i]
                if j > 0:
                    v += u - x[k, j - 1, i]
                if j + 1 < r:
                    v += u - x[k, j + 1, i]
                if i > 0:
                    v += u - x[k, j, i - 1]
                if i + 1 < c:
                    v += u - x[k, j, i + 1]
                y[k, j, i] = v
    return y


def pcg(matvec, rhs, workers, steps, tolerance, penalty=0.0, start=None):
    """Solve in the subspace orthogonal to the constant vector."""
    inv = invlap(rhs.shape)
    if penalty:
        # Along-track centering weakens the penalty at long wavelengths.
        inv /= 1.0 + np.float32(penalty) * np.minimum(30.0, inv)

    def pre(r):
        t = fft.dctn(r, norm="ortho", workers=workers)
        t *= inv
        return fft.idctn(t, norm="ortho", workers=workers, overwrite_x=True)

    def dot(a, b):
        return np.sum(a * b, dtype=np.float64)

    x = np.zeros_like(rhs) if start is None else start.copy()
    r = rhs.copy() if start is None else rhs - matvec(x)
    p = pre(r)
    initial = norm = dot(r, p)
    if initial <= 1.0e-20:
        return x
    for _ in range(steps):
        a = matvec(p)
        curvature = dot(p, a)
        if not np.isfinite(curvature) or curvature <= 0:
            raise ValueError("Degenerate field solver iteration")
        alpha = np.float32(norm / curvature)
        x += alpha * p
        r -= alpha * a
        z = pre(r)
        new = dot(r, z)
        if new <= initial * tolerance:
            break
        p = z + np.float32(new / norm) * p
        norm = new
    return x


def integrate(n, theta, workers):
    """Project normals and spacing onto a scalar with stronger tangential fidelity."""
    orient(n)
    d = diffangle(theta)

    def mat(v):
        return div(grad(v, n, d, 0.04, False))

    rhs = div(grad(theta, n, d, 0.04, True))
    return pcg(mat, rhs, workers, 55, 1.0e-11)


def correct(cosine, x, cx, cy, sense, workers):
    """Demodulate Lasagna cosine and unwrap only the residual phase gradient."""
    obs = filt(cosine, x, cx, cy, sense)
    v = ndi.gaussian_filter(obs, (0, 1.25, 1.25, 1.25), mode="nearest")
    q = np.arctan2(v[1], v[0]) / (2 * np.pi)
    wt = np.minimum(1, (v[0] * v[0] + v[1] * v[1]) / 0.015)
    d = diffangle(q)
    w = np.empty_like(d)
    for i in range(3):
        w[i] = np.minimum(wt, np.roll(wt, -1, axis=i)) * np.maximum(
            0.04, 1 - (abs(d[i]) / 0.41) ** 2
        )
    rhs = div(d * w)
    w += 0.035
    return x - pcg(lambda a: dotgrad(a, w), rhs, workers, 15, 1.0e-9)


def align(x, interpolation, groups, theta, workers):
    """Fit one unknown turn value per curve, eliminated by weighted centering."""
    A = interpolation
    AT = A.T
    base_residual = A @ x.ravel() - theta

    def iterate(delta0, strength, cut):
        prediction = base_residual if delta0 is None else base_residual + A @ delta0.ravel()
        misfit = within(prediction, groups, np.ones_like(theta))
        weights = 1 / (1 + (misfit / cut) ** 2)

        def project(y):
            return (AT @ within(y, groups, weights)).reshape(x.shape) * np.float32(strength)

        def apply(v):
            return laplacian(v) + project(A @ v.ravel())

        return pcg(
            apply,
            -project(base_residual),
            workers,
            25,
            1.0e-7,
            strength * len(theta) / x.size,
            delta0,
        )

    delta = None
    for strength, cut in ((0.5, 0.5), (4.0, 0.26), (8.0, 0.15)):
        delta = iterate(delta, strength, cut)
    return x + delta
