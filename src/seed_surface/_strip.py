"""Geodesic continuation of a calibrated periodic level set in XYZ.

A sheet has constant radius minus *unwrapped* signed azimuth. The horizontal
crossing picks one integer per column. Continue that same integer on both
sides, even across the atan2 cut. There is no nearest-peak choice per row.
The coordinates are ordered XYZ. Arrays and axis control points are ZYX.
"""

import math

import numpy as np
from numba import njit, prange
from scipy.ndimage import gaussian_filter as blur
from scipy.ndimage import gaussian_filter1d

from ._winding import pcg
from .contour import plane, resample
from .render import _normals


@njit(cache=True)
def jet(r, z, y, x):
    """Trilinear value in turns, derivatives in turns per fit voxel."""
    a = max(0, min(r.shape[0] - 2, int(z)))
    b = max(0, min(r.shape[1] - 2, int(y)))
    c = max(0, min(r.shape[2] - 2, int(x)))
    fz = min(1.0, max(0.0, z - a))
    fy = min(1.0, max(0.0, y - b))
    fx = min(1.0, max(0.0, x - c))
    v = dx = dy = dz = 0.0
    for k in range(2):
        s = fz if k else 1.0 - fz
        u = (1 - fx) * r[a + k, b, c] + fx * r[a + k, b, c + 1]
        t = (1 - fx) * r[a + k, b + 1, c] + fx * r[a + k, b + 1, c + 1]
        p = (1 - fy) * u + fy * t
        v += s * p
        dz += p if k else -p
        dy += s * (t - u)
        dx += s * (
            (1 - fy) * (r[a + k, b, c + 1] - r[a + k, b, c])
            + fy * (r[a + k, b + 1, c + 1] - r[a + k, b + 1, c])
        )
    return v, dx / 8.0, dy / 8.0, dz / 8.0


@njit(cache=True)
def plane3(row, phi, level, axis, sign, r, origin, step):
    """Project each vertex along the phase gradient, with a capped Newton step."""
    z0, y0, x0 = origin
    errors = np.empty(len(row))
    normal = np.empty_like(row)
    for i in range(len(row)):
        x, y, z = row[i]
        i0 = np.searchsorted(axis[:, 0], z)
        lo = max(0, i0 - 1)
        hi = min(len(axis) - 1, i0)
        s = axis[lo]
        a = axis[hi] - s
        dyc = dxc = 0.0
        if lo != hi:
            dyc = a[1] / a[0]
            dxc = a[2] / a[0]
        cx = s[2] + (z - s[0]) * dxc
        cy = s[1] + (z - s[0]) * dyc
        theta = sign * math.atan2(y - cy, x - cx) / (math.pi * 2)
        theta -= round(theta - phi[i])
        estimate, gx, gy, gz = jet(r, (z - z0) / 8.0, (y - y0) / 8.0, (x - x0) / 8.0)
        den = max(1.0, (x - cx) ** 2 + (y - cy) ** 2)
        qx = sign * (y - cy) / (2 * math.pi * den)
        qy = -sign * (x - cx) / (2 * math.pi * den)
        dx = gx + qx
        dy = gy + qy
        dz = gz - qx * dxc - qy * dyc
        error = estimate - theta - level[i]
        errors[i] = error
        n2 = dx * dx + dy * dy + dz * dz
        norm = max(1.0e-6, math.sqrt(n2))
        factor = error / max(n2, 0.0001)
        factor *= min(1.0, step / max(abs(factor) * norm, 1e-6))
        row[i, 0] -= dx * factor
        row[i, 1] -= dy * factor
        row[i, 2] -= dz * factor
        normal[i, 0] = dx / norm
        normal[i, 1] = dy / norm
        normal[i, 2] = dz / norm
    return errors, normal


@njit(cache=True)
def redistribute(row, amt, full):
    a = row.copy()
    for i in range(1, len(a) - 1):
        tx = a[i + 1, 0] - a[i - 1, 0]
        ty = a[i + 1, 1] - a[i - 1, 1]
        tz = a[i + 1, 2] - a[i - 1, 2]
        dist = max(1e-3, tx * tx + ty * ty + tz * tz)
        qx = a[i + 1, 0] + a[i - 1, 0] - 2 * a[i, 0]
        qy = a[i + 1, 1] + a[i - 1, 1] - 2 * a[i, 1]
        qz = a[i + 1, 2] + a[i - 1, 2] - 2 * a[i, 2]
        change = (tx * qx + ty * qy + tz * qz) * (amt - full) / dist
        row[i, 0] += tx * change + full * qx
        row[i, 1] += ty * change + full * qy
        row[i, 2] += tz * change + full * qz


def norm(v):
    return np.linalg.norm(v, axis=-1, keepdims=True)


def unit(v):
    return v / np.maximum(norm(v), 1.0e-8)


def continue_sheet(f, seed, side, halfheight, pitch):
    # The median fixes a consistent vertical direction when the sheet folds back.
    damping = 0.6
    tau = 0.0
    z = float(seed[2])
    grid = plane(f, z, tau)
    line = grid.nearest(seed[:2])
    q = resample(line, seed[:2], step=pitch, extent=side)
    idx = int(np.linalg.norm(q - seed[:2], axis=1).argmin())
    if len(q) < 6 or np.linalg.norm(q[idx] - seed[:2]) > 12:
        raise ValueError("No sufficiently long crossing near the seed")
    xyz = np.column_stack([q, np.full(len(q), z)])
    theta = f.axis.phase(xyz)
    level = np.round(f.sample(xyz) - theta - tau) + tau
    n = int(halfheight / pitch)
    data = np.zeros((2 * n + 1, len(q), 3), "d")
    error = np.zeros(data.shape[:2])
    data[n] = xyz
    args = (theta, level, f.axis.zyx, f.axis.sign, f.turns, f.origin)
    error[n], normal = plane3(data[n], *args, 0.0)

    def lateral(prev, normal):
        tx = unit(np.gradient(gaussian_filter1d(prev, 1.0, axis=0), axis=0))
        return unit(np.cross(gaussian_filter1d(normal, 1.0, axis=0), tx))

    direction = np.sign(np.median(lateral(data[n], normal)[:, 2]))
    if not direction:
        raise ValueError("Undefined growth direction")
    for t in (-1, 1):
        velocity = np.zeros_like(xyz)
        velocity[:, 2] = t
        _, normal = plane3(data[n], *args, 0.0)
        for j in range(n):
            row = n + t * (j + 1)
            prev = data[row - t]
            shift = lateral(prev, normal) * direction * t
            # preserve geodesic direction and encourage a small component along vertical.
            v = unit(gaussian_filter1d(velocity, 0.86, axis=0))
            v[:, 2] += 0.05 * t
            v -= normal * np.sum(normal * v, axis=1, keepdims=True)
            shift = unit(damping * shift + (1 - damping) * unit(v))
            now = prev + shift * pitch
            for _pass in range(5):
                redistribute(now, 0.34, 0.045)
                plane3(now, *args, pitch * 0.45)
            velocity = now - prev
            velocity *= np.minimum(1.0, pitch * 1.45 / np.maximum(norm(velocity), 1e-4))
            now = prev + velocity
            error[row], normal = plane3(now, *args, 0.0)
            data[row] = now
    # The contour walk may start at either end. Keep row growth toward +Z
    # and orient column cross row along the increasing-radius normal.
    if direction < 0:
        return data[:, ::-1].copy(), len(q) - 1 - idx, error[:, ::-1].copy()
    return data, idx, error


@njit(cache=True, inline="always")
def bit(m, z, y, x):
    return (m[z, y, x // 8] >> (7 - x % 8)) & 1


@njit(cache=True, inline="always")
def value(m, sx, sy, sz):
    i, j, k = math.floor(sx), math.floor(sy), math.floor(sz)
    if (
        i < 0
        or j < 0
        or k < 0
        or i + 1 >= m.shape[2] * 8
        or j + 1 >= m.shape[1]
        or k + 1 >= m.shape[0]
    ):
        return 0.0
    a, b, c = sx - i, sy - j, sz - k
    z = 0.0
    for u in range(2):
        h = 0.0
        for v in range(2):
            w = (1 - v) * (1 - b) + v * b
            h += w * ((1 - a) * bit(m, k + u, j + v, i) + a * bit(m, k + u, j + v, i + 1))
        z += h * (c if u else 1 - c)
    return z


@njit(cache=True, parallel=True)
def signals(m, pts, directions, origin, v):
    a = np.empty((len(pts), len(v)), "f4")
    for i in prange(len(pts)):
        x = pts[i, 0] - origin[0]
        y = pts[i, 1] - origin[1]
        z = pts[i, 2] - origin[2]
        dx, dy, dz = directions[i]
        for j in range(len(v)):
            w = v[j]
            a[i, j] = value(m, x + dx * w, y + dy * w, z + dz * w)
    return a


def phase2d(s, freq, sd=13.0, scale=0.58, bias=-0.05):
    a = b = den = 0.0
    for i in range(s.shape[-1]):
        x = i - s.shape[-1] // 2
        angle = x * freq
        wt = s[..., i] * np.exp(-0.5 * (angle / scale) ** 2)
        den = den + wt
        a = a + wt * np.cos(2 * np.pi * angle)
        b = b + wt * np.sin(2 * np.pi * angle)
    t = blur(a, sd) + bias * blur(den, sd)
    u = blur(b, sd)
    q = np.arctan2(u, t) / (2 * np.pi)
    mag = np.clip(np.hypot(u, t) / (blur(den, sd) + 1.0), 0.0, 1.0)
    return q, mag


def solve(q, mag, workers, penalty=0.0001):
    # Use reliable gradients of the measured phase and screen high-frequency phase slips.
    r = np.zeros_like(q)
    weights = []
    for j in (0, 1):
        d = np.diff(q, axis=j)
        d -= np.rint(d)
        start = [slice(None), slice(None)]
        start[j] = slice(0, -1)
        stop = [slice(None), slice(None)]
        stop[j] = slice(1, None)
        x = tuple(start)
        y = tuple(stop)
        w = np.minimum(mag[x], mag[y]) ** 2
        w = np.minimum(1.0, w / 0.12) * np.maximum(0.0, 1 - (abs(d) / 0.44) ** 2)
        r[x] -= w * d
        r[y] += w * d
        weights.append((x, y, w + 0.034))
    d0 = (1.0 + np.cos(q * 2 * np.pi)) * 0.5 * mag
    r += np.float32(penalty) * q * d0

    def mult(a):
        t = (penalty * (d0 + 0.035)) * a[0]
        for x, y, w in weights:
            diff = (a[0][x] - a[0][y]) * w
            t[x] += diff
            t[y] -= diff
        return t[None]

    return pcg(mult, r[None], workers, 20, 1.0e-6, penalty)[0]


def correct(field, packed, data, workers, column):
    """Unwrap the residual phase of recto peaks on the surface itself.

    Measure spacing in the original field. A local Fourier coefficient gives
    the phase modulo a turn. Fit a smooth displacement to reliable wrapped
    differences, then recover the fractional shift with a circular mean.
    Only a final narrow adjustment follows the individual ridges.
    """
    n = _normals(data, np.ones(data.shape[:2], bool), 1.35)
    v = np.arange(-15, 16, dtype="f")
    samples = signals(packed, data.reshape(-1, 3), n.reshape(-1, 3), np.array(field.box[:3]), v)
    s = samples.reshape((*data.shape[:2], len(v)))
    lo, hi = field.box[:3], np.array(field.box[3:]) - 0.5
    p0 = field.sample(np.clip(data - 4 * n, lo, hi))
    p1 = field.sample(np.clip(data + 4 * n, lo, hi))
    freq = np.clip(blur(abs(p1 - p0) / 8.0, 1.8), 0.03, 0.133).astype("f")
    q, mag = phase2d(s, freq)
    a = solve(q, mag, workers)
    shift = np.angle((mag * np.exp(2j * np.pi * (q - a))).sum()) / (2 * np.pi)
    # A circular mean cannot determine the integer branch. Keep the one
    # nearest the clicked crossing, even when the rest of the strip drifts.
    shift -= round(float(a[len(data) // 2, column] + shift))
    d = 0.92 * np.clip((a + shift) / freq, -10.0, 10.0)
    sd = np.minimum(2.5, 0.2 / freq)
    blurred = blur(s, (0.75, 0.75, 1.0))
    weight = np.exp(-0.5 * ((v - d[..., None]) / sd[..., None]) ** 2) * blurred
    delta = (weight * v).sum(-1) - weight.sum(-1) * d
    delta = blur(delta / (0.34 + weight.sum(-1)), (0.92, 0.88))
    return data + n * (d + 0.8 * delta)[..., None]
